# mlx-lfm3-omni-swift

LiquidAI **LFM3-Omni-2B** as one MLXEngine package with two surfaces on one residency
(AB-A-0320):

- **`.llm`**: canonical `LLMRequest` → text. Omni does not reason, so there is no thinking to turn
  off. `seed` is forwarded, `responseFormat` is grammar-constrained (`supportsStructuredOutput:
  true`), `usage` is what mlx-swift-lm measured, and a `maxTokens` cut reads `.length`.
- **`.stt`**: one-shot `STTRequest` → text. The model is prompted with the clip, the way LiquidAI's card
  and the companion spike do it: system "Perform ASR in English.", then a user turn that is the audio alone.

Module `MLXLFM3Omni`, registration `LFM3OmniPackage.registration`. Path A: mlx-swift-lm loads the
architecture, so there is no Swift core here.

## No live transcription

Omni encodes the whole clip before it writes a word. A `LiveTranscribing` conformance would have
to run the clip again on every update, so the package does not declare one. A host that wants
partials keeps a streaming recognizer (Nemotron) for them and asks Omni for the final.

## The runtime: a fork branch, for now

LFM3-Omni is in ml-explore/mlx-swift-lm#782, which was still open on 2026-12-07. The package takes
mlx-swift-lm from the fleet fork, tag **`3.33.100`** (xocialize/mlx-swift-lm, branch
`fleet/lfm3-omni`). The number sits far above any upstream 3.33 patch so an upstream tag can't
collide with it:

| Commit | What |
|---|---|
| `5c3eb02` | #782's head: main past 3.33.0, plus LFM3, the vision and Omni models, `UserInput+Audio` |
| `596e09f` | mlx-swift from `xocialize/mlx-swift` 0.33.2 (AB-D-0264), in place of ml-explore's URL. Upstream tagged its own 0.33.1 on 2026-12-07. A local `.package(path:)` checkout of the PR, which counts as a root, then gave ml-explore's tag list and resolved a commit the fork doesn't have (AB-A-0392). Remote dependencies resolve the fork either way |
| `8b214ff` | Loads LiquidAI's MLX builds. `LFM3-Omni-2B-MLX-4bit`/`-8bit` (written by mlx-vlm) name the audio encoder `audio_tower`, and #782 knew only the original checkpoint's `audio_encoder`. The name is mapped and added to the audio component's namespaces. The encoder's sanitize checks shapes, so the MLX layouts pass through as they are |

The package moves to an ml-explore release once #782 ships in one and loads the MLX builds.
That needs the `audio_tower` mapping upstream too.

**Consumers declare the forks at their root**, as for every fleet package:
`xocialize/mlx-swift` (0.33.2 or later in 0.33) and `xocialize/mlx-swift-lm` (`from: "3.33.100"`). SwiftPM gives an identity to the first root declaration it meets,
and a root naming ml-explore's URL resolves upstream's tags.

## Registering beside a live recognizer

Omni declares `.llm` **and** `.stt`, and the engine makes each registration the default for every
capability it declares (last registration wins). A host that keeps Nemotron for live partials
registers Omni **before** Nemotron (or calls `setDefault(_, for: .stt)` afterwards). `listen` /
`transcribeLive` then stays on Nemotron, and the final goes to Omni per request with
`engine.run(STTRequest(...), package: "lfm3-omni-llm")`. The package id is the first surface's name.

**Acceptance (AB-A-0320), 2026-12-07:** in a scratch copy of mlx-engine-swift's
`Examples/app-voice-client`, Omni replaced Qwen in `AppVoiceClient.prepare`, registered first, and
no call changed. On one `MLXServeEngine` with Kokoro and Nemotron, in Release:
- routes came out as `llm=lfm3-omni-llm`, `stt=nemotron-3.5-asr`;
- `respond` gave a line, and replayed it exactly with the same seed;
- `verdict` gave JSON that parses;
- `speak` worked, and `listen` gave 15 partials on Nemotron;
- the final through Omni read "I came in from the north path. The bridge is half gone. Have you
  seen my brother?" in 0.67 s, on the residency `.llm` had loaded;
- `.llm` worked again after it.

Three models resident came to 3.23 GB after `prepare`, with a sampled peak of 5.75 GB. Evidence:
`acceptance.txt` in the evidence folder.

## What's resident

`load()` reads the language model and the audio encoder and projector. The vision tower and the
speech stack (depth decoder, codebook embedding, LiquidCodec) are excluded and never read. The
audio encoder is an on-demand component in mlx-swift-lm, so `load()` runs one second of silence
through it once. That puts the encoder in the post-load floor, not in the first transcription's
activation. Requests with images are refused (`unsupportedRequestFeature`). A transcript that
reaches the `.stt` cap (512 tokens, far past a 30 s clip) throws instead of returning cut text:
`STTResponse` has no finish reason to say so.

## Measured (2026-12-07, M5 Max 128 GB, macOS 27.3, Release, under `bridge gpu run`, GPU quiet)

Development runs: `/Volumes/DEV_VOL1/Evidence/mlx-lfm3-omni-swift/`.

**Footprint** (`RunLFM3Omni --mem-bench llm|stt`, phys_footprint, one process per run, two runs
each):

| Build | Floor after `load()` | `.llm` activation, 2,333-token conversation | `.stt` activation, 30 s clip | Declared floor / activation |
|---|---|---|---|---|
| 4-bit | 1.584–1.593 GB (one read 1.625) | 0.745 GB | 1.155–1.159 GB | 1.65 / 1.20 GB |
| 8-bit | 2.337–2.346 GB | 0.647 GB | 1.091–1.093 GB | 2.40 / 1.15 GB |

The floor is phys right after `load()` returns, the way a host reads it (`--floor`, five
processes per build). Reads vary by about 40 MB from process to process, so the declaration
leaves more than 50 MB over every reading. v0.1.0 declared 1.60 / 2.36 GB, which was too tight:
it sat below the 1.625 GB read.

**ASR** (`RunLFM3Omni --asr`, the companion spike's 51 clips and normalization, AB-R-1017):

| Build | Corpus WER | Exact | Median per clip | mlx-vlm 0.8.0 on the same clips |
|---|---|---|---|---|
| 4-bit | 0.0455 | 40/51 | 48 ms | 0.0455, 40/51, 143 ms; **all 51 transcripts identical** |
| 8-bit | 0.0545 | 41/51 | 58 ms | 0.0576 |

**Smoke** (`--smoke`, 4-bit): "2+2" → `4`; a 5-token cut finishes `.length`; structured JSON
parses (`{"name": "Sam", "likes": "tea"}`); seed 7 at temperature 0.9 reproduces; a clip
transcribes in 0.27 s.

The STT activation is the audio encoder working over 30 s, not decoding. Two clips agree to
0.1 %: 17 distinct companion lines (79 words, `companion-30s.wav` in the evidence folder) read
1,156,022,296 bytes (4-bit) and 1,091,698,736 (8-bit). One line repeated to 30 s read 1,154,940,952
to 1,158,889,496, with a 512-token transcript. At 4-bit that repeated clip now ends in the
truncation error, because the model loops on it. Measure with a real clip: `--mem-bench stt --wav
<30 s of speech>`.

The ASR and activation figures come from the fresh-clone gate of 4f5297b (runtime tag 3.33.100), run
from the clone's binary under the GPU lock (7 of 7 runs quiet). Evidence:
`/Volumes/DEV_VOL1/Evidence/mlx-lfm3-omni-swift-0.1.0/`.

## Gates

```bash
swift test                                       # 15 offline tests: manifest, store, mapping, CAN
bridge gpu run --who mlx-think:lfm3-omni -- .build/release/RunLFM3Omni --floor [--quant 8bit] --models-root <dir>
swift build -c release --product RunLFM3Omni
bridge gpu run --who mlx-think:lfm3-omni -- .build/release/RunLFM3Omni --smoke --models-root <dir>
bridge gpu run --who mlx-think:lfm3-omni -- .build/release/RunLFM3Omni --asr <manifest.json> --models-root <dir>
bridge gpu run --who mlx-think:lfm3-omni -- .build/release/RunLFM3Omni --mem-bench llm|stt [--quant 8bit] --models-root <dir>
```

On this Mac the weights are flat under `/Volumes/DEV_VOL1/Models/Models/` (the
`/Volumes/DEV_VOL1/Models/models--LiquidAI--LFM3-Omni-2B-MLX-*` folders are empty `refs` stubs).

## Licence

Code MIT. Weights: LFM Open License v1.0 (`lfmOpen1`, allowlisted, US$10 M revenue gate). The
runtime (mlx-swift-lm and #782) is MIT.
