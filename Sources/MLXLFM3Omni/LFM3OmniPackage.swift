import Foundation
import MLX
import MLXToolKit
import MLXConstrainedDecoding
import MLXLMCommon
import MLXVLM
import MLXHuggingFace
import HuggingFace
import Tokenizers

/// LiquidAI LFM3-Omni-2B as one `ModelPackage` with two surfaces on ONE residency (AB-A-0320):
///
/// - **`.llm`**: canonical `LLMRequest` → text. Omni is not a reasoner, so there is no thinking
///   to switch off; `seed` is forwarded; `responseFormat` is grammar-constrained through
///   `MLXConstrainedDecoding`; `usage` is what mlx-swift-lm measured.
/// - **`.stt`**: one-shot `STTRequest` → text, by prompting the same model with the clip, the
///   way LiquidAI's card and the companion spike do it (system "Perform ASR in English.", the
///   user turn is the audio alone).
///
/// **No live transcription.** Omni encodes a whole clip before it writes a word: the audio
/// encoder runs over the full feature sequence and the transcript is generated after it. A
/// `LiveTranscribing` conformance would re-run the clip on every update. A host that wants
/// partials keeps a streaming recognizer (Nemotron) for them and asks this package for the final.
///
/// **What is resident.** `load()` loads the language model and the audio encoder and projector.
/// The vision tower and the speech stack (depth decoder, codebook embedding, LiquidCodec) are
/// excluded and never read: neither surface needs them. The audio encoder is an on-demand
/// component in mlx-swift-lm, so `load()` runs one second of silence through it once, which
/// makes the post-load floor include it rather than the first transcription's activation.
///
/// Lifecycle methods are isolated to `InferenceActor` (C13).
@InferenceActor
public final class LFM3OmniPackage: ModelPackage {
    public typealias Configuration = LFM3OmniConfiguration

    public nonisolated static var manifest: PackageManifest {
        let target = LFM3OmniModel.default
        return PackageManifest(
            // Weights: LFM Open License v1.0 (allowlisted, US$10 M revenue gate). This package's
            // code is MIT; the runtime it wraps (mlx-swift-lm, #782) is MIT.
            license: LicenseDeclaration(weightLicense: .lfmOpen1, portCodeLicense: .mit),
            provenance: Provenance(sourceRepo: target.weightsRepo,
                                   revision: target.pinnedRevision, tier: 1),
            requirements: target.requirements,
            specialties: [
                SpecialtyWeight(.general, strength: 0.6),
            ],
            surfaces: [
                LLMContract.descriptor(
                    name: "lfm3-omni-llm",
                    summary: "LFM3-Omni-2B text generation, no thinking (MLX).",
                    modes: [.direct, .companion],
                    supportsStructuredOutput: true),
                STTContract.descriptor(
                    name: "lfm3-omni-stt",
                    summary: "LFM3-Omni-2B one-shot transcription, English (MLX).",
                    modes: [],
                    controls: STTControls()),
            ])
    }

    private let configuration: Configuration
    private var container: ModelContainer?
    private var constrainedVocabulary: TokenVocabulary?

    /// Masking telemetry of the most recent structured run, for the gate's latency report.
    public private(set) var lastStructuredStats: JSONConstraintEngine.Stats?

    public nonisolated init(configuration: Configuration) {
        self.configuration = configuration
    }

    // MARK: - Lifecycle

    public func load() async throws {
        guard container == nil else { return }
        var modelConfiguration: ModelConfiguration
        let downloader: any Downloader
        if let dir = configuration.resolvedModelDirectory(storeRoot: configuration.modelsRootDirectory) {
            modelConfiguration = ModelConfiguration(directory: dir)
            downloader = #hubDownloader()
        } else {
            modelConfiguration = ModelConfiguration(id: configuration.weightsRepo,
                                                    revision: configuration.effectiveRevision)
            if let root = configuration.modelsRootDirectory {
                downloader = #hubDownloader(HubClient(cache: HubCache(cacheDirectory: root)))
            } else {
                downloader = #hubDownloader()
            }
        }
        modelConfiguration.excludedComponents = Self.excludedComponents
        let loaded = try await VLMModelFactory.shared.loadContainer(
            from: downloader, using: #huggingFaceTokenizerLoader(),
            configuration: modelConfiguration)

        // Registry shadowing guard: the resolved type must be the Omni model, whatever else the
        // host process linked into the factory registry.
        let resolved = await loaded.perform { String(describing: type(of: $0.model)) }
        guard resolved == Self.expectedModelType else {
            throw PackageError.configurationMismatch(expected: Self.expectedModelType, got: resolved)
        }
        try await Self.loadAudioComponent(loaded)
        container = loaded
    }

    public func unload() async {
        constrainedVocabulary = nil
        container = nil
        MLX.Memory.clearCache()
    }

    nonisolated static let excludedComponents: Set<ModelComponent> = [.vision, .speech]
    nonisolated static let expectedModelType = "LFM3Omni"

    /// Page the on-demand audio encoder in with one second of silence, then drop the
    /// intermediates, so residency after `load()` is the whole working set.
    private nonisolated static func loadAudioComponent(_ container: ModelContainer) async throws {
        let silence = MLXArray.zeros([16_000], dtype: .float32).materialized()
        var input = UserInput(chat: [.system(sttSystemPrompt(language: nil)),
                                     .user("", audios: [.array(silence)])])
        // A sample array is taken as it is; the processor wants it declared 16 kHz mono.
        input.processing.audio.sampleRate = 16_000
        input.processing.audio.channels = 1
        let prepared = try await container.prepare(input: input)
        let stream = try await container.generate(
            input: prepared, parameters: GenerateParameters(maxTokens: 1, temperature: 0))
        for await _ in stream {}
        MLX.Memory.clearCache()
    }

    // MARK: - Run

    public func run(_ request: any CapabilityRequest) async throws -> any CapabilityResponse {
        // CAN-1: the entry checkpoint is the first act.
        try Task.checkCancellation()
        guard let container else { throw PackageError.notLoaded }
        switch request.capability {
        case .llm:
            guard let llm = request as? LLMRequest else {
                throw PackageError.unsupportedCapability(request.capability)
            }
            return try await runLLM(container: container, request: llm)
        case .stt:
            guard let stt = request as? STTRequest else {
                throw PackageError.unsupportedCapability(request.capability)
            }
            return try await runSTT(container: container, request: stt)
        default:
            throw PackageError.unsupportedCapability(request.capability)
        }
    }

    // MARK: .llm

    private func runLLM(container: ModelContainer, request llm: LLMRequest) async throws
        -> LLMResponse {
        guard llm.images.isEmpty else {
            throw PackageError.unsupportedRequestFeature(
                "images: this package loads LFM3-Omni without its vision tower")
        }
        let parameters = Self.generateParameters(for: llm.parameters)
        if llm.responseFormat != nil {
            return try await runStructured(container: container, request: llm,
                                           parameters: parameters)
        }
        let transcript = SessionTranscript(messages: llm.messages)
        let generated = try await Self.generate(
            container: container,
            input: UserInput(chat: Self.chat(transcript)),
            parameters: parameters)
        return LLMResponse(text: generated.text, finishReason: generated.finishReason,
                           usage: generated.usage)
    }

    /// Canonical sampling controls on mlx-swift-lm's `GenerateParameters`. The seed is assigned
    /// only when set (contract 1.33.0; inert at temperature 0).
    nonisolated static func generateParameters(for p: LLMParameters) -> GenerateParameters {
        var parameters = GenerateParameters()
        if let temperature = p.temperature { parameters.temperature = Float(temperature) }
        if let topP = p.topP { parameters.topP = Float(topP) }
        parameters.maxTokens = p.maxTokens
        if let seed = p.seed { parameters.seed = seed }
        return parameters
    }

    /// The transcript as chat messages: system content first, then the turns in order.
    nonisolated static func chat(_ transcript: SessionTranscript) -> [Chat.Message] {
        var history: [Chat.Message] = []
        if !transcript.systemPrompt.isEmpty { history.append(.system(transcript.systemPrompt)) }
        for turn in transcript.turns {
            switch turn.role {
            case .assistant: history.append(.assistant(turn.content))
            case .user, .system: history.append(.user(turn.content))
            }
        }
        return history
    }

    struct Generated: Sendable {
        let text: String
        let finishReason: FinishReason
        let usage: LLMUsage?
    }

    /// One generation through the container: the `.chunk` plane is the text, the `.info` event
    /// carries mlx-swift-lm's own counts, clocks and stop reason.
    private nonisolated static func generate(container: ModelContainer, input: UserInput,
                                             parameters: GenerateParameters) async throws
        -> Generated {
        let prepared = try await container.prepare(input: input)
        let stream = try await container.generate(input: prepared, parameters: parameters)
        var text = ""
        var completion: GenerateCompletionInfo?
        for await event in stream {
            switch event {
            case .chunk(let chunk): text += chunk
            case .info(let info): completion = info
            default: break
            }
        }
        // CAN-2: mlx-swift-lm stops per token on cancellation and ends the stream; surface it.
        try Task.checkCancellation()
        return Generated(text: text,
                         finishReason: finishReason(completion?.stopReason),
                         usage: completion.map(usage(from:)))
    }

    /// mlx-swift-lm's stop reason as the contract's: a `maxTokens` cut reads `.length`
    /// (AB-T-0704's lesson, taken from the start here). No `.info` means an early end: `.stop`.
    nonisolated static func finishReason(_ reason: GenerateStopReason?) -> FinishReason {
        guard let reason else { return .stop }
        switch reason {
        case .length: return .length
        default: return .stop
        }
    }

    nonisolated static func usage(from info: GenerateCompletionInfo) -> LLMUsage {
        LLMUsage(promptTokens: info.promptTokenCount,
                 generationTokens: info.generationTokenCount,
                 promptSeconds: info.promptTime,
                 generateSeconds: info.generateTime)
    }

    nonisolated static func structuredUsage(promptTokens: Int, generationTokens: Int,
                                            prefillStart: Date, firstToken: Date?,
                                            ended: Date) -> LLMUsage {
        LLMUsage(promptTokens: promptTokens,
                 generationTokens: generationTokens,
                 promptSeconds: (firstToken ?? ended).timeIntervalSince(prefillStart),
                 generateSeconds: firstToken.map { ended.timeIntervalSince($0) } ?? 0)
    }

    // MARK: .llm structured (contract 1.16.0)

    /// Grammar-constrained generation: the conversation is templated and driven through
    /// `TokenIterator` with the JSON-masking `LogitProcessor`, as in the qwen package.
    private func runStructured(container: ModelContainer, request llm: LLMRequest,
                               parameters: GenerateParameters) async throws -> LLMResponse {
        guard let format = llm.responseFormat else {
            throw PackageError.configurationMismatch(expected: "responseFormat", got: "nil")
        }
        let grammarContainer: JSONStateMachine.Container
        switch format {
        case .json(let container):
            switch container {
            case .object: grammarContainer = .object
            case .array:  grammarContainer = .array
            case .any:    grammarContainer = .any
            @unknown default: grammarContainer = .any
            }
        case .jsonSchema(let schema):
            grammarContainer = JSONSchemaHint.container(fromSchema: schema)
        @unknown default:
            throw PackageError.unsupportedRequestFeature(
                "responseFormat: unrecognized case (package built against an older contract)")
        }

        if constrainedVocabulary == nil {
            constrainedVocabulary = await container.perform { context in
                var eosIDs = context.configuration.eosTokenIds
                if let id = context.tokenizer.eosTokenId { eosIDs.insert(id) }
                for token in context.configuration.extraEOSTokens {
                    if let id = context.tokenizer.convertTokenToId(token) { eosIDs.insert(id) }
                }
                return TokenVocabulary(
                    pieceForID: { context.tokenizer.convertIdToToken($0) },
                    eosTokenIDs: eosIDs)
            }
        }
        guard let vocabulary = constrainedVocabulary else { throw PackageError.notLoaded }

        let transcript = SessionTranscript(messages: llm.messages)
        let maxTokens = parameters.maxTokens ?? 2048

        let (text, complete, stats, usage):
            (String, Bool, JSONConstraintEngine.Stats, LLMUsage) =
            try await container.perform { context in
                let input = UserInput(chat: Self.chat(transcript))
                let lmInput = try await context.processor.prepare(input: input)
                let prefillStart = Date()
                let promptTokens = lmInput.text.tokens.size
                let engine = JSONConstraintEngine(vocabulary: vocabulary,
                                                  container: grammarContainer)
                let processor = JSONConstrainedLogitProcessor(engine: engine)
                var iterator = try TokenIterator(
                    input: lmInput, model: context.model, cache: nil,
                    processor: processor, sampler: parameters.sampler(),
                    maxTokens: maxTokens)
                var tokens: [Int] = []
                var firstToken: Date?
                while let token = iterator.next() {
                    if firstToken == nil { firstToken = Date() }
                    if vocabulary.eosTokenIDs.contains(token) { break }
                    tokens.append(token)
                    try Task.checkCancellation()
                }
                let measured = Self.structuredUsage(
                    promptTokens: promptTokens, generationTokens: tokens.count,
                    prefillStart: prefillStart, firstToken: firstToken, ended: Date())
                return (context.tokenizer.decode(tokenIds: tokens),
                        engine.isComplete, engine.stats, measured)
            }
        lastStructuredStats = stats
        return LLMResponse(text: text, finishReason: complete ? .stop : .length, usage: usage)
    }

    // MARK: .stt

    /// Transcription is a generation: the system turn asks for ASR, the user turn is the clip.
    /// Greedy, capped at `sttMaxTokens`. mlx-swift-lm decodes the WAV and resamples it to the
    /// 16 kHz mono the audio front end takes.
    private func runSTT(container: ModelContainer, request stt: STTRequest) async throws
        -> STTResponse {
        let file = FileManager.default.temporaryDirectory
            .appendingPathComponent("lfm3-omni-stt-\(UUID().uuidString).wav")
        try stt.audio.data.write(to: file)
        defer { try? FileManager.default.removeItem(at: file) }
        let input = UserInput(chat: [.system(Self.sttSystemPrompt(language: stt.language)),
                                     .user("", audios: [.url(file)])])
        let generated = try await Self.generate(
            container: container, input: input,
            parameters: GenerateParameters(maxTokens: Self.sttMaxTokens, temperature: 0))
        // `STTResponse` has no finish reason, so a cut transcript would read as complete. Say so
        // instead: the clip is longer than this surface's envelope (or the model looped).
        guard generated.finishReason != .length else {
            throw PackageError.unsupportedRequestFeature(
                "audio: the transcript reached \(Self.sttMaxTokens) tokens and was cut; "
                    + "send clips of \(Int(LFM3OmniModel.sttEnvelopeSeconds)) s or less")
        }
        return STTResponse(text: generated.text.trimmingCharacters(in: .whitespacesAndNewlines),
                           detectedLanguage: nil)
    }

    /// Room for a 30 s clip of fast speech (about 100 words) several times over.
    nonisolated static let sttMaxTokens = 512

    /// LiquidAI's ASR instruction. A BCP-47 hint names the language in English
    /// ("fr-CA" → "French"); none, or one Foundation cannot name, asks for English. Only English
    /// is measured (AB-R-1017).
    nonisolated static func sttSystemPrompt(language: String?) -> String {
        let english = Locale(identifier: "en")
        let name = language
            .flatMap { Locale.Language(identifier: $0).languageCode?.identifier }
            .flatMap { english.localizedString(forLanguageCode: $0) }
        return "Perform ASR in \(name ?? "English")."
    }
}

extension LFM3OmniPackage {
    public nonisolated static var registration: PackageRegistration {
        .of(LFM3OmniPackage.self)
    }
}
