import Foundation
import MLXToolKit

/// A published LFM3-Omni-2B build. LiquidAI ships the MLX builds itself
/// (`LiquidAI/LFM3-Omni-2B-MLX-<quant>`): the language model is quantized, the audio encoder,
/// projectors and codec stay in their float dtype.
public enum LFM3OmniModel: String, Sendable, Codable, CaseIterable {
    case int4 = "4bit"
    case int8 = "8bit"

    /// The default: 4-bit, VRMXG's director model (AB-D-0265; 4.5 % WER in AB-R-1017).
    public static let `default` = LFM3OmniModel.int4

    public var quant: Quant {
        switch self {
        case .int4: return .int4
        case .int8: return .int8
        }
    }

    public var displayName: String { "LFM3-Omni-2B (\(rawValue))" }

    public var weightsRepo: String { "LiquidAI/LFM3-Omni-2B-MLX-\(rawValue)" }

    /// The commit the package was measured on (the repo's `main` on 2026-12-07).
    public var pinnedRevision: String {
        switch self {
        case .int4: return "8f44df46721a4bb3e082193ba8d3e78ec4f026dd"
        case .int8: return "5901d16cbc5f1774243db907cd407f825591f743"
        }
    }

    /// The input envelope the declared activation is sized for: an LLM conversation of this many
    /// tokens (prompt plus generated), or a clip of `sttEnvelopeSeconds`. The director's turns are
    /// short; the window is the companion's working one.
    public static let contextEnvelopeTokens = 2048
    public static let sttEnvelopeSeconds = 30.0

    /// Resident floor after `load()`: language model, audio encoder and projector (vision and the
    /// speech stack are never loaded). Measured 2026-12-08, Release, M5 Max: phys_footprint right
    /// after `load()` returns, one process per read (`RunLFM3Omni --floor`). 4-bit 1,584,072,600 to
    /// 1,592,575,896 bytes over five reads; 8-bit 2,337,049,072 to 2,345,929,152. Reads in other
    /// processes vary by about 40 MB (one smoke run read 1.625 GB), so the declaration leaves more
    /// than 50 MB over every reading so far.
    public var residentBytes: UInt64 {
        switch self {
        case .int4: return 1_650_000_000
        case .int8: return 2_400_000_000
        }
    }

    /// Transient over the floor at the envelope: the larger of the two surfaces' peaks, which is
    /// the 30 s clip on both builds. Measured the same way: `.stt` 30 s 1,154,940,952 to
    /// 1,158,889,496 bytes (4-bit) and 1,091,387,416 to 1,091,715,096 (8-bit); `.llm` 2,333-token
    /// conversation 745,373,696 to 745,504,768 (4-bit) and 646,594,560 to 646,807,576 (8-bit).
    public var peakActivationBytes: UInt64 {
        switch self {
        case .int4: return 1_200_000_000
        case .int8: return 1_150_000_000
        }
    }

    public var footprint: QuantFootprint {
        QuantFootprint(quant: quant, residentBytes: residentBytes,
                       peakActivationBytes: peakActivationBytes)
    }

    public var requirements: RequirementsManifest {
        RequirementsManifest(
            footprints: [footprint],
            requiredBackends: [.metalGPU],
            os: OSRequirement(minMacOS: SemanticVersion(major: 26, minor: 0, patch: 0)),
            chipFloor: nil)
    }
}
