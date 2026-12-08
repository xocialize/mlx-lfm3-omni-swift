import Foundation
import MLXLMCommon
import MLXServeConformance
import MLXServeCore
import MLXToolKit
import Testing
@testable import MLXLFM3Omni

@Test func oneManifestTwoSurfaces() {
    let m = LFM3OmniPackage.manifest
    #expect(m.surfaces.map(\.capability) == [.llm, .stt])
    #expect(m.license.weightLicense == .lfmOpen1)
    #expect(m.provenance.sourceRepo == "LiquidAI/LFM3-Omni-2B-MLX-4bit")
    #expect(m.provenance.revision == LFM3OmniModel.int4.pinnedRevision)
}

@Test func llmSurfaceAdvertisesStructuredOutputAndNoImages() {
    let llm = LFM3OmniPackage.manifest.surfaces.first { $0.capability == .llm }
    #expect(llm?.parameters.contains { $0.name == "responseFormat" } == true)
    // No context biasing declared on stt, so no `context` parameter is offered.
    let stt = LFM3OmniPackage.manifest.surfaces.first { $0.capability == .stt }
    #expect(stt?.parameters.contains { $0.name == "context" } == false)
}

@Test func weightSourceIsThePinnedSnapshot() {
    let c = LFM3OmniConfiguration(model: .int8)
    #expect(c.weightSources == [WeightSource(role: "checkpoint",
                                             repo: "LiquidAI/LFM3-Omni-2B-MLX-8bit",
                                             revision: LFM3OmniModel.int8.pinnedRevision)])
    #expect(LFM3OmniConfiguration(model: .int8, revision: "main").effectiveRevision == "main")
}

@Test func flatStoreLayoutResolves() throws {
    let root = FileManager.default.temporaryDirectory
        .appendingPathComponent("lfm3-omni-store-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: root) }
    let c = LFM3OmniConfiguration(modelsRootDirectory: root)
    #expect(c.resolvedModelDirectory(storeRoot: root) == nil)
    let flat = root.appendingPathComponent("models--LiquidAI--LFM3-Omni-2B-MLX-4bit")
    try FileManager.default.createDirectory(at: flat, withIntermediateDirectories: true)
    for name in ["config.json", "model.safetensors", "tokenizer.json"] {
        try Data("{}".utf8).write(to: flat.appendingPathComponent(name))
    }
    #expect(c.resolvedModelDirectory(storeRoot: root)?.standardizedFileURL
            == flat.standardizedFileURL)
}

@Test func configurationHintsMatchTheVariant() {
    for model in LFM3OmniModel.allCases {
        let c = LFM3OmniConfiguration(model: model)
        #expect(c.residentBytesHint == model.residentBytes)
        #expect(c.peakActivationBytesHint == model.peakActivationBytes)
    }
}

@Test func bothVariantsFitASixteenGigabyteMac() async {
    let device = DeviceProfile(chipTier: .base, macOS: SemanticVersion(major: 26, minor: 0, patch: 0),
                               backends: [.metalGPU], totalMemoryBytes: 16_000_000_000)
    let engine = MLXServeEngine(device: device, governor: MemoryGovernor(budgetBytes: 8_000_000_000))
    for model in LFM3OmniModel.allCases {
        #expect(await engine.admissibility(for: model.requirements).admissible, "\(model)")
    }
}

@Test func excludesVisionAndSpeechOnly() {
    #expect(LFM3OmniPackage.excludedComponents == [.vision, .speech])
}

@Test func finishReasonMapsLengthCuts() {
    #expect(LFM3OmniPackage.finishReason(.length) == .length)
    #expect(LFM3OmniPackage.finishReason(.stop) == .stop)
    #expect(LFM3OmniPackage.finishReason(nil) == .stop)
}

@Test func seedAndSamplingAreForwarded() {
    let p = LFM3OmniPackage.generateParameters(
        for: LLMParameters(temperature: 0.7, topP: 0.9, maxTokens: 33, seed: 42))
    #expect(p.temperature == 0.7)
    #expect(p.topP == 0.9)
    #expect(p.maxTokens == 33)
    #expect(p.seed == 42)
    #expect(LFM3OmniPackage.generateParameters(for: LLMParameters()).seed == nil)
}

@Test func sttPromptNamesTheLanguage() {
    #expect(LFM3OmniPackage.sttSystemPrompt(language: nil) == "Perform ASR in English.")
    #expect(LFM3OmniPackage.sttSystemPrompt(language: "en-US") == "Perform ASR in English.")
    #expect(LFM3OmniPackage.sttSystemPrompt(language: "fr-CA") == "Perform ASR in French.")
    #expect(LFM3OmniPackage.sttSystemPrompt(language: "") == "Perform ASR in English.")
}

@Test func chatHoistsSystemContent() {
    let transcript = SessionTranscript(messages: [
        ChatMessage(role: .user, content: "hi"),
        ChatMessage(role: .system, content: "be brief"),
        ChatMessage(role: .assistant, content: "hello"),
    ])
    let chat = LFM3OmniPackage.chat(transcript)
    #expect(chat.map(\.role) == [.system, .user, .assistant])
    #expect(chat.first?.content == "be brief")
}

@Test func usageIsMeasuredNotEstimated() {
    let u = LFM3OmniPackage.structuredUsage(
        promptTokens: 10, generationTokens: 4, prefillStart: Date(timeIntervalSince1970: 0),
        firstToken: Date(timeIntervalSince1970: 1), ended: Date(timeIntervalSince1970: 3))
    #expect(u.promptSeconds == 1 && u.generateSeconds == 2)
    let none = LFM3OmniPackage.structuredUsage(
        promptTokens: 10, generationTokens: 0, prefillStart: Date(timeIntervalSince1970: 0),
        firstToken: nil, ended: Date(timeIntervalSince1970: 3))
    #expect(none.generateSeconds == 0)
}

// MARK: - CAN gate

@Test func canGatePreCancelledLLM() async {
    let report = await CancellationConformance.checkRun(
        package: LFM3OmniPackage(configuration: LFM3OmniConfiguration()),
        request: LLMRequest(prompt: "probe"))
    #expect(report.passed, "\(report.summary)")
}

@Test func canGatePreCancelledSTT() async {
    let report = await CancellationConformance.checkRun(
        package: LFM3OmniPackage(configuration: LFM3OmniConfiguration()),
        request: STTRequest(audio: Audio(data: Data())))
    #expect(report.passed, "\(report.summary)")
}

@Test func canCadenceDeclaration() {
    // Both surfaces are generations: mlx-swift-lm checks Task.isCancelled per token and the
    // wrapper's post-stream checkpoint converts the partial stream into CancellationError; the
    // structured drive checks per token itself.
    let report = CancellationConformance.checkCadence(
        manifest: LFM3OmniPackage.manifest,
        posture: .cadence([.init(phase: .generate, unit: .token)]))
    #expect(report.passed, "\(report.summary)")
}
