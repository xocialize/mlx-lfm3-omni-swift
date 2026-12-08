// swift-tools-version: 6.2
import PackageDescription

// mlx-lfm3-omni-swift — LiquidAI LFM3-Omni-2B as one MLXEngine package with two surfaces on one
// residency: `.llm` (text in, text out, no thinking) and `.stt` (one-shot transcription). Path A:
// mlx-swift-lm loads the architecture, so there is no Swift core here (AB-A-0320).
//
// The runtime is the fleet fork of mlx-swift-lm, tag 3.33.100 (branch `fleet/lfm3-omni`): ml-explore/
// mlx-swift-lm#782 (LFM3-Omni, open at the time of writing) at 5c3eb02, plus two fleet commits:
// mlx-swift from the fleet fork (AB-D-0264, AB-A-0392) and loading LiquidAI's MLX builds, whose
// audio encoder is named `audio_tower`. Back to an ml-explore release once #782 ships in one and
// loads the MLX builds.
let package = Package(
    name: "mlx-lfm3-omni-swift",
    platforms: [
        .macOS(.v26)
    ],
    products: [
        .library(name: "MLXLFM3Omni", targets: ["MLXLFM3Omni"]),
    ],
    dependencies: [
        // ≥0.82.1: contract 1.33.0 `LLMParameters.seed`, `lfmOpen1`, mlx-swift from the fleet fork.
        .package(url: "https://github.com/xocialize/mlx-engine-swift", from: "0.82.1"),
        // JSON grammar-constrained decoding (the responseFormat runtime shared with qwen/gemma).
        .package(url: "https://github.com/xocialize/mlx-constrained-decoding-swift", from: "0.1.0"),
        // LFM3-Omni lives only on the fleet fork until #782 ships upstream: 3.33.100 = #782 at
        // 5c3eb02 + the two fleet commits (8b214ff). Numbered far above any upstream 3.33 patch so
        // an upstream tag can't collide with it (AB-A-0392's lesson). Consumers name this URL at
        // their root, or an ml-explore root resolves upstream's tags, which have no LFM3-Omni.
        .package(url: "https://github.com/xocialize/mlx-swift-lm", .upToNextMinor(from: "3.33.100")),
        // The fleet's mlx-swift. 0.33.2, not 0.33.1: upstream tagged its own 0.33.1 on
        // 2026-12-07 (AB-A-0392). The fork's 0.33.2 is above it, so a root that names ml-explore's
        // URL can't settle on upstream's unpatched 0.33.1 while this floor holds.
        .package(url: "https://github.com/xocialize/mlx-swift", .upToNextMinor(from: "0.33.2")),
        .package(url: "https://github.com/huggingface/swift-huggingface", from: "0.9.0"),
        .package(url: "https://github.com/huggingface/swift-transformers", from: "1.2.1"),
    ],
    targets: [
        .target(
            name: "MLXLFM3Omni",
            dependencies: [
                .product(name: "MLXToolKit", package: "mlx-engine-swift"),
                .product(name: "MLXConstrainedDecoding", package: "mlx-constrained-decoding-swift"),
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "MLXVLM", package: "mlx-swift-lm"),
                .product(name: "MLXHuggingFace", package: "mlx-swift-lm"),
                .product(name: "HuggingFace", package: "swift-huggingface"),
                .product(name: "Tokenizers", package: "swift-transformers"),
            ]
        ),
        // Live gates (GPU work runs here, never in the SPM test product): --smoke, --asr, --mem-bench.
        .executableTarget(
            name: "RunLFM3Omni",
            dependencies: [
                "MLXLFM3Omni",
                .product(name: "MLXToolKit", package: "mlx-engine-swift"),
                .product(name: "MLX", package: "mlx-swift"),
            ]
        ),
        .testTarget(
            name: "MLXLFM3OmniTests",
            dependencies: [
                "MLXLFM3Omni",
                .product(name: "MLXServeCore", package: "mlx-engine-swift"),
                .product(name: "MLXServeConformance", package: "mlx-engine-swift"),
            ]
        ),
    ]
)
