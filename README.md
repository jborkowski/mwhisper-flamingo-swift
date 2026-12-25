# mwhisper-flamingo-swift

Native Swift + MLX Apple Silicon inference engine and live macOS app (`MWhisperLive.app`) for `mWhisper-Flamingo` audio-visual speech recognition (AVSR), ASR, and USR 2.0 visual-only speech recognition (VSR).

- Auto-detects checkpoint dimensions (`Small`, `Medium`, and `Large-V2`) from tensor shapes — no `--size` flag required.
- Integrates Intel RealSense D435i RGB-D 3D mouth tracking via [`d435-avsr-spike`](https://github.com/jborkowski/d435-avsr-spike) (`AvsrMouthPipeline`), with automatic fallback to AVFoundation cameras (built-in, external, or Continuity Camera).

## Requirements

- macOS 14+ on Apple Silicon (`arm64`)
- Xcode 27 and [uv](https://docs.astral.sh/uv/) for the build and checkpoint conversion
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

If `face_landmarker.task` is not found in `MWHISPER_MODELS_DIR`, `./models/`, or `~/mwhisper-models/`, `just build` downloads it from Google MediaPipe into `models/face_landmarker.task` and uses it as the source for `scripts/compile_ane.py`. The script requires the official float16 v1 task and runs in an isolated Python 3.14 environment. It bundles `face_landmarker_ane.task` for NPU detection and tracking. Run `just build` after changing the model.

### Downloading Models

Downloads resume from `.dl_parts/` and convert automatically to FP16 `.safetensors`. The bundled `convert.py` uses `uv` to install NumPy and safetensors on its first run. Loading converted weights uses MLX.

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

## Silent English lipreading with USR 2.0

```bash
just download usr2 models
just live en vsr
```

Choose **vsr** from the mode dropdown. The app loads **USR 2.0 Base+** first and turns the microphone off. Press Space to start and stop. Switching to **avsr** or **asr** restores Flamingo and its previous language. The app remembers the last model used for each family while the window is open. Live transcription starts on MLX and uses each Neural Engine encoder as soon as it finishes loading in the background.

Choose **USR 2.0 Huge** from the model picker to try the larger model. Both models are available under **Model → Download Model**. To launch Huge directly, run

```bash
just download usr2-huge models
just live en vsr models/usr2-huge-fp16.safetensors
```

Both sizes use the [fine-tuned high-resource checkpoints](https://github.com/ahaliassos/usr2#pretrained-models) and the same English vocabulary. The bundled Python converter keeps the visual encoder and attention decoder. MLX runs greedy decoding (beam 1, CTC weight 0). The D435i uses the existing ANE tracker. A recording can be up to 30 seconds.

If Google Drive limits downloads, put the original [Base+](https://drive.google.com/file/d/18vmJjdem5XPOA8bmizybIW5sLJuHMdRR/view) or [Huge](https://drive.google.com/file/d/1LzFOTYu45zCLOHGVLQt7pMGjw6jmmo9Y/view) file in `models/` with its original filename. Rerun the corresponding download command to convert it locally.

For offline VSR, provide a 25 fps mouth crop (96×96 or 88×88). No audio track is needed.

```bash
./build/Release/mwhisper decode --mode vsr --video mouth.mp4 --models-dir models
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
- **Language / Mode** — switch language (`en`, `pl`, `de`, `es`, `fr`, `it`, `pt`, `ru`, `ar`, `el`) and mode (`avsr` / `asr` / `vsr`) while idle. VSR fixes the language to English.
- **Resources** — the live row updates once a second. App CPU uses 100% per core. RAM is the app’s physical footprint and excludes the camera helper. Mac GPU covers the whole machine. MLX shows active allocations in shared memory. ANE tracker reports average D435i detection time including framework processing. A dash means no sample is available.
- **Cam:** — switch live between Intel RealSense D435i (RGB-D 3D) and any AVFoundation camera (with **Refresh Cameras…**). When switching away from a D435i stream and back, the stream stays paused/warm for instant switching.
- **Mic:** — select an AVFoundation microphone live (with **Refresh Mics…**). The app skips inactive default inputs such as Corsair `Capture Inactive`.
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

- **Recognition modes** — Flamingo handles ASR and AVSR. USR 2.0 handles English VSR. A 0 dB SNR test still includes speech audio.
- **D435i capture** — The privileged helper aligns RGB and depth and publishes the latest frame through a private, memory-mapped ring file. The app unlinks the file after opening it and runs depth gating, face tracking and 25 fps mouth cropping through `AvsrMouthPipeline`. The existing `d435-stream --ctrl-sock` and `live --d435-sock` options now take the ring file path.
