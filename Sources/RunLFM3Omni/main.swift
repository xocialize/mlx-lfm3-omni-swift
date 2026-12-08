// RunLFM3Omni — the package's live gates. GPU work runs here, never in the SPM test product.
//
//   swift run -c release RunLFM3Omni --smoke   [--quant 4bit|8bit] [--models-root <dir>] [--wav <file>]
//       load, one .llm turn, one structured turn, one .stt clip; prints text, usage and stops.
//   swift run -c release RunLFM3Omni --asr <manifest.json> [--quant ...] [--models-root <dir>]
//       word error rate over a clip manifest ([{id, wav, text, voice}]), normalized the way
//       vrmxa-companion/spikes/think-model/asr.py does it, so the number compares with AB-R-1017.
//   swift run -c release RunLFM3Omni --mem-bench llm|stt [--quant ...] [--models-root <dir>]
//       one process per declarable number: the resident floor read right after load(), then the
//       phys_footprint peak over it while one envelope run executes (a ~2k-token conversation,
//       or a 30 s clip built from --wav).
//
// Run each under the fleet GPU lock: `bridge gpu run --who mlx-think:<what> -- <command>`.

import AVFoundation
import Darwin
import Foundation
import MLX
import MLXLFM3Omni
import MLXToolKit

// MARK: - Arguments

setvbuf(stdout, nil, _IONBF, 0)   // a crash must not swallow the log
let args = CommandLine.arguments
func value(_ flag: String) -> String? {
    guard let i = args.firstIndex(of: flag), i + 1 < args.count else { return nil }
    return args[i + 1]
}
let model = value("--quant").flatMap(LFM3OmniModel.init(rawValue:)) ?? .default
let modelsRoot = value("--models-root").map { URL(fileURLWithPath: $0) }
let configuration = LFM3OmniConfiguration(model: model, modelsRootDirectory: modelsRoot)
let defaultWav = "/Volumes/Satechi/Development/vrmxa-companion/spikes/think-model/clips/greet-known.wav"

// MARK: - Memory

func physFootprintBytes() -> UInt64 {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(
        MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
    let kr = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
        }
    }
    return kr == KERN_SUCCESS ? UInt64(info.phys_footprint) : 0
}

/// Background phys high-water sampler (the peak is a transient inside prefill or decode).
final class PhysSampler: @unchecked Sendable {
    private let lock = NSLock()
    private var high: UInt64 = 0
    private var on = false
    func start() {
        lock.lock(); on = true; high = physFootprintBytes(); lock.unlock()
        let thread = Thread { [weak self] in
            while self?.running == true {
                self?.observe(physFootprintBytes())
                Thread.sleep(forTimeInterval: 0.01)
            }
        }
        thread.stackSize = 1 << 20
        thread.start()
    }
    var running: Bool { lock.lock(); defer { lock.unlock() }; return on }
    func observe(_ value: UInt64) { lock.lock(); if value > high { high = value }; lock.unlock() }
    func maxBytes() -> UInt64 { lock.lock(); defer { lock.unlock() }; return high }
    func stop() { lock.lock(); on = false; lock.unlock() }
}

func gb(_ bytes: UInt64) -> String { String(format: "%.3f GB", Double(bytes) / 1e9) }

// MARK: - Audio

func wavAudio(_ path: String) throws -> Audio {
    Audio(format: .wav, data: try Data(contentsOf: URL(fileURLWithPath: path)))
}

/// A WAV of `seconds`, made by repeating `path`'s samples at its own rate and channel count: the
/// STT envelope clip. mlx-swift-lm resamples it to 16 kHz mono like any request's audio.
func envelopeClip(from path: String, seconds: Double) throws -> Audio {
    let source = try AVAudioFile(forReading: URL(fileURLWithPath: path))
    let format = source.processingFormat
    let one = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(source.length))!
    try source.read(into: one)
    let total = AVAudioFrameCount(seconds * format.sampleRate)
    let out = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: total)!
    var written: AVAudioFrameCount = 0
    while written < total {
        let n = min(one.frameLength, total - written)
        for c in 0..<Int(format.channelCount) {
            (out.floatChannelData![c] + Int(written)).update(from: one.floatChannelData![c], count: Int(n))
        }
        written += n
    }
    out.frameLength = total
    let url = FileManager.default.temporaryDirectory.appendingPathComponent("lfm3-envelope.wav")
    try? FileManager.default.removeItem(at: url)
    let file = try AVAudioFile(forWriting: url, settings: source.fileFormat.settings,
                               commonFormat: .pcmFormatFloat32, interleaved: false)
    try file.write(from: out)
    file.close()   // the WAV header's sizes are written on close; read the bytes after it
    return Audio(format: .wav, data: try Data(contentsOf: url))
}

// MARK: - WER (asr.py's normalization)

func normalize(_ text: String) -> [String] {
    var s = text.lowercased().replacingOccurrences(of: "\u{2019}", with: "'")
    s = s.replacingOccurrences(of: #"[^\w\s']"#, with: " ", options: .regularExpression)
    return s.split(whereSeparator: \.isWhitespace).map(String.init)
}

func editDistance(_ a: [String], _ b: [String]) -> Int {
    if a.isEmpty { return b.count }
    if b.isEmpty { return a.count }
    var previous = Array(0...b.count)
    for i in 1...a.count {
        var current = [i] + Array(repeating: 0, count: b.count)
        for j in 1...b.count {
            current[j] = min(previous[j] + 1, current[j - 1] + 1,
                             previous[j - 1] + (a[i - 1] == b[j - 1] ? 0 : 1))
        }
        previous = current
    }
    return previous[b.count]
}

// MARK: - Modes

let envelopeSystem = String(
    repeating: "You are Mira, a warm, concise companion who lives on this Mac. You answer in one "
        + "or two short sentences, remember what the user tells you, and never invent facts. ",
    count: 64)

func smoke() async throws {
    let package = LFM3OmniPackage(configuration: configuration)
    let t0 = Date()
    try await package.load()
    print(String(format: "[smoke] %@ loaded in %.2f s · phys %@", model.displayName,
                 Date().timeIntervalSince(t0), gb(physFootprintBytes())))

    let llm = try await package.run(LLMRequest(
        prompt: "What is two plus two? Answer with one digit.",
        parameters: LLMParameters(temperature: 0, maxTokens: 16))) as! LLMResponse
    print("[smoke] llm: \(llm.text.debugDescription) finish=\(String(describing: llm.finishReason)) "
          + "usage=\(String(describing: llm.usage))")

    let cut = try await package.run(LLMRequest(
        prompt: "Count from one to fifty in words.",
        parameters: LLMParameters(temperature: 0, maxTokens: 5))) as! LLMResponse
    print("[smoke] llm cut at 5: finish=\(String(describing: cut.finishReason)) "
          + "tokens=\(cut.usage?.generationTokens ?? -1)")

    let json = try await package.run(LLMRequest(
        messages: [ChatMessage(role: .system, content: "Reply with a JSON object only."),
                   ChatMessage(role: .user, content: "The user said: 'My name is Sam and I like tea.' "
                               + "Give {\"name\": string, \"likes\": string}.")],
        parameters: LLMParameters(temperature: 0, maxTokens: 64),
        responseFormat: .json(container: .object))) as! LLMResponse
    let parses = (try? JSONSerialization.jsonObject(with: Data(json.text.utf8))) != nil
    print("[smoke] structured: \(json.text) parses=\(parses) finish=\(String(describing: json.finishReason))")

    let seeded = LLMRequest(prompt: "Say a random short greeting.",
                            parameters: LLMParameters(temperature: 0.9, maxTokens: 24, seed: 7))
    let a = try await package.run(seeded) as! LLMResponse
    let b = try await package.run(seeded) as! LLMResponse
    print("[smoke] seed 7 twice: same=\(a.text == b.text) \(a.text.debugDescription)")

    let wav = value("--wav") ?? defaultWav
    let s0 = Date()
    let stt = try await package.run(STTRequest(audio: try wavAudio(wav))) as! STTResponse
    print(String(format: "[smoke] stt %@: %@ (%.2f s)", URL(fileURLWithPath: wav).lastPathComponent,
                 stt.text.debugDescription, Date().timeIntervalSince(s0)))
    await package.unload()
}

struct Clip: Decodable { let id: String; let wav: String; let text: String; let voice: String }

func asr(manifest: String) async throws {
    let clips = try JSONDecoder().decode([Clip].self,
                                         from: Data(contentsOf: URL(fileURLWithPath: manifest)))
    let package = LFM3OmniPackage(configuration: configuration)
    try await package.load()
    _ = try await package.run(STTRequest(audio: try wavAudio(clips[0].wav)))   // warm-up, as asr.py
    var errors = 0, words = 0, exact = 0
    var seconds: [Double] = []
    var byVoice: [String: (Int, Int)] = [:]
    for clip in clips {
        let t = Date()
        let hyp = (try await package.run(STTRequest(audio: try wavAudio(clip.wav))) as! STTResponse).text
        let dt = Date().timeIntervalSince(t)
        seconds.append(dt)
        let ref = normalize(clip.text)
        let got = normalize(hyp)
        let e = editDistance(ref, got.isEmpty ? ["<empty>"] : got)
        errors += e; words += ref.count
        if e == 0 { exact += 1 }
        let v = byVoice[clip.voice] ?? (0, 0)
        byVoice[clip.voice] = (v.0 + e, v.1 + ref.count)
        print(String(format: "%5.2f %5.0f ms %-16@ %@", Double(e) / Double(max(ref.count, 1)),
                     dt * 1000, clip.id, hyp.debugDescription))
    }
    seconds.sort()
    print(String(format: "[asr] %@ clips=%d corpus_wer=%.4f exact=%d median_s=%.3f",
                 model.displayName, clips.count, Double(errors) / Double(words), exact,
                 seconds[seconds.count / 2]))
    for (voice, v) in byVoice.sorted(by: { $0.key < $1.key }) {
        print(String(format: "[asr]   %@ %.3f", voice, Double(v.0) / Double(max(v.1, 1))))
    }
}

/// The floor as a host sees it: phys_footprint right after `load()` returns, nothing else.
func floorRead() async throws {
    let package = LFM3OmniPackage(configuration: configuration)
    try await package.load()
    let floor = physFootprintBytes()
    print("[floor] \(model.displayName) bytes=\(floor) (\(gb(floor))) declared=\(model.residentBytes)")
}

func memBench(_ scenario: String) async throws {
    let sampler = PhysSampler()
    let before = physFootprintBytes()
    let package = LFM3OmniPackage(configuration: configuration)
    let t0 = Date()
    try await package.load()
    let floor = physFootprintBytes()   // as a host sees it: no extra clearCache after load()
    print(String(format: "[mem-bench] %@ · %@ · load %.2f s", model.displayName, scenario,
                 Date().timeIntervalSince(t0)))
    print("[mem-bench] phys before load \(gb(before)) · resident floor (post-load) \(gb(floor)) "
          + "· declared \(gb(model.residentBytes))")

    sampler.start()
    let r0 = Date()
    switch scenario {
    case "llm":
        let response = try await package.run(LLMRequest(
            messages: [ChatMessage(role: .system, content: envelopeSystem),
                       ChatMessage(role: .user, content: "Hi Mira, I'm back. What did we talk about?")],
            parameters: LLMParameters(temperature: 0, maxTokens: 64))) as! LLMResponse
        print("[mem-bench] llm: prompt \(response.usage?.promptTokens ?? -1) tokens, "
              + "generated \(response.usage?.generationTokens ?? -1)")
    case "stt":
        let clip = try envelopeClip(from: value("--wav") ?? defaultWav,
                                    seconds: LFM3OmniModel.sttEnvelopeSeconds)
        let response = try await package.run(STTRequest(audio: clip)) as! STTResponse
        print("[mem-bench] stt: \(Int(LFM3OmniModel.sttEnvelopeSeconds)) s clip, "
              + "\(response.text.split(separator: " ").count) words")
    default:
        print("unknown scenario \(scenario): llm | stt"); exit(2)
    }
    sampler.stop()
    let peak = sampler.maxBytes()
    let activation = peak > floor ? peak - floor : 0
    print(String(format: "[mem-bench] run %.2f s", Date().timeIntervalSince(r0)))
    print("[mem-bench] SPLIT floor=\(gb(floor)) peak=\(gb(peak)) activation=\(gb(activation)) "
          + "(declared activation \(gb(model.peakActivationBytes)))")
    print("[mem-bench] bytes floor=\(floor) peak=\(peak) activation=\(activation)")
    await package.unload()
}

// MARK: - Main

if args.contains("--smoke") {
    try await smoke()
} else if let manifest = value("--asr") {
    try await asr(manifest: manifest)
} else if args.contains("--floor") {
    try await floorRead()
} else if let scenario = value("--mem-bench") {
    try await memBench(scenario)
} else {
    print("usage: RunLFM3Omni --smoke | --floor | --asr <manifest.json> | --mem-bench llm|stt "
          + "[--quant 4bit|8bit] [--models-root <dir>] [--wav <file>]")
}
