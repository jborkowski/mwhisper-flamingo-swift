# mwhisper-flamingo-swift

Native Swift + MLX Apple Silicon inference engine and live macOS app (`MWhisperLive.app`) for `mWhisper-Flamingo` audio-visual speech recognition (AVSR) and ASR.

- Auto-detects checkpoint dimensions (`Small`, `Medium`, and `Large-V2`) from tensor shapes — no `--size` flag required.
- Integrates Intel RealSense D435i RGB-D 3D mouth tracking via [`d435-avsr-spike`](https://github.com/jborkowski/d435-avsr-spike) (`AvsrMouthPipeline`), with automatic fallback to AVFoundation cameras (built-in, external, or Continuity Camera).

## Requirements

- macOS 14+ on Apple Silicon (`arm64`)
- Xcode 27 and [uv](https://docs.astral.sh/uv/) for the build
- D435i tracking requires macOS 27+ and Apple Neural Engine
- [`just`](https://github.com/casey/just)
- Optional: Intel RealSense D435i (`sudo` is used only for the D435i USB capture helper)

## Build, Permissions & Tests

```bash
just build      # Build Release binary, compile ANE models, sign MWhisperLive.app
just register   # Register MWhisperLive.app and prompt for Camera & Microphone access
just test       # Build and run the XCTest suite
```

## Model Paths & Conversion

The app looks for `.safetensors` weights in this order.

1. `--models-dir <dir>` (CLI flag; supports `~`)
2. `MWHISPER_MODELS_DIR` environment variable (supports `~` and `:`-separated directories)
3. Folder chosen via **Model → Choose Models Folder…** in `MWhisperLive.app` (persisted in `UserDefaults`)
4. `./models/` (and up to 4 parent directories from `MWhisperLive.app`)
5. `~/mwhisper-models/`

If `face_landmarker.task` is not found in `MWHISPER_MODELS_DIR`, `./models/`, or `~/mwhisper-models/`, `just build` downloads it from Google MediaPipe into `models/face_landmarker.task` and uses it as the source for `scripts/compile_ane.py`. The script requires the official float16 v1 task and runs in an isolated Python 3.14 environment. It bundles `face_landmarker_ane.task` for NPU detection and tracking, plus `face_blendshapes.aimodel` for the 52 expression scores through Core AI. Run `just build` after changing either model.

### Downloading Models

Download official MIT CSAIL checkpoints (resumable via `.dl_parts/`) with automatic FP16 `.safetensors` conversion:

```bash
just download                                    # List available models and install status
just download small                              # Download & convert small (651M multilingual)
just download medium ~/mwhisper-models           # Download & convert medium into ~/mwhisper-models
just download large-v2 --remove-pt               # Download & convert large-v2 (English), drop source .pt
just download all                                # Download small, medium, large-v2, and face-landmarker
```

You can also download directly from the live app via **Model → Download Model** (downloads into the active models folder and converts to FP16 in the background).

### Converting PyTorch Checkpoints

Convert every complete `*.pt` checkpoint in a directory to FP16 `.safetensors` (skips already-converted files and incomplete downloads):

```bash
just convert-all                                 # Uses ./models (or ~/mwhisper-models if ./models has no .pt)
just convert-all ~/mwhisper-models               # Convert a specific directory
MWHISPER_MODELS_DIR=~/mwhisper-models just convert-all
```

Convert a single checkpoint:

```bash
just convert ~/mwhisper-models/whisper-flamingo_multi-all_small.pt ~/mwhisper-models/mwhisper-flamingo-small-fp16.safetensors
```

## Running Live

Run `just live` **without** `sudo` (macOS blocks Microphone access for `root`; `just live` authenticates `sudo` only for the D435i USB capture helper):

```bash
just live                                        # Auto-picks model and D435i (or system camera fallback)
MWHISPER_MODELS_DIR=~/mwhisper-models just live  # Point at a custom models directory
just live pl avsr                                # Start in Polish (pl) with AVSR
just live en asr                                 # Start in English (en) with ASR
just live en avsr "" --models-dir ~/mwhisper-models
just live en avsr "" --camera "FaceTime"         # Skip D435i and pick an AVFoundation camera
just live en avsr "" --headless                  # Terminal-only mode (Space/Enter to record, q to quit)
```

### Live UI Controls

- **Model selector** — lists all discovered `.safetensors` models across configured search paths, plus **Choose Models Folder…** and **Refresh Models…**.
- **Language / Mode** — switch language (`en`, `pl`, `de`, `es`, `fr`, `it`, `pt`, `ru`, `ar`, `el`) and mode (`avsr` / `asr`) live.
- **Cam:** — switch live between Intel RealSense D435i (RGB-D 3D) and any AVFoundation camera (with **Refresh Cameras…**). When switching away from a D435i FIFO stream and back, the stream stays paused/warm for instant switching.
- **Mic:** — select any CoreAudio input device live (with **Refresh Mics…**); inactive default inputs (such as Corsair `Capture Inactive`) are skipped automatically.
- **Push-to-talk & streaming** — press `Space` or `Enter` (or click **Start Recording**) to record and stop; partial `LIVE:` captions stream every ~0.8 s alongside video FPS, pose/depth, mic dB, decode timing, RTF, and peak Metal memory metrics.

## Offline Decoding & 4-Condition WER Evaluation

```bash
just run                                         # Decode demo clip (checks ./models, MWHISPER_MODELS_DIR, ~/mwhisper-models)
./build/Release/mwhisper decode \
  --weights ~/mwhisper-models/mwhisper-flamingo-small-fp16.safetensors \
  --audio models/demo/muavic_en_aoGJP02CtPA_00002.wav \
  --video models/demo/muavic_en_aoGJP02CtPA_00002.mp4 \
  --lang en \
  --mode avsr \
  --beam 5 \
  --verify-visual
just eval manifest.json ~/mwhisper-models/mwhisper-flamingo-small-fp16.safetensors en 5
```

- **No `.vsr` mode on Whisper-Flamingo:** `mWhisper-Flamingo` supports `.asr` and `.avsr` only. Pure `0 dB` VSR hits an 11-viseme homophene ceiling (`17.6%–24.7%` LRS3, `47.0%–73.7%` WildVSR); for soft `30–50 dB SPL` whispered speech, live sessions stratify `voiced` vs `whispered` (HNR dB) and guard against PTT click dynamic-range compression.
- **D435i macOS Signal Graph:** `mwhisper d435-stream --ctrl-sock <path>` runs minimal `UID 0` capture + `rs2::align` over an unlinked `0600` SHM SPSC ring (`AF_UNIX` `SCM_RIGHTS`), keeping MediaPipe, 3D pose (`/vision/face_pose_3d`), metric 3D lip landmarks (`/vision/landmarks_3d`), semantic depth/lip masks (`/vision/lip_mask`), and `25 fps` `/avsr/mouth_roi_88` unprivileged inside `MWhisperLive.app` with `CLOCK_UPTIME_RAW` alignment (`mHostTime` domain) and lazy mount pause (`0%` capture burn when paused).
