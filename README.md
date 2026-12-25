# mwhisper-flamingo-swift

Native Swift + MLX Apple Silicon inference engine and live macOS app (`MWhisperLive.app`) for `mWhisper-Flamingo` audio-visual speech recognition (AVSR), ASR, and USR 2.0 visual-only speech recognition (VSR).

- Auto-detects checkpoint dimensions (`Small`, `Medium`, and `Large-V2`) from tensor shapes — no `--size` flag required.
- Integrates Intel RealSense D435i RGB-D 3D mouth tracking via [`d435-avsr-spike`](https://github.com/jborkowski/d435-avsr-spike) (`AvsrMouthPipeline`), with automatic fallback to AVFoundation cameras (built-in, external, or Continuity Camera).

![Silent lipreading demo showing the tracked mouth, the 88×88 grayscale crop, and USR 2.0 Huge predictions alongside reference transcripts](docs/silent-lipreading.webp)

**Offline lipreading demo.** Two speakers each read the same two sentences. With the audio removed, USR 2.0 Huge matched three of the four transcripts exactly. In the last clip, it read “sitting” as “taken.”

*Demo adapted from [RAVDESS](https://doi.org/10.5281/zenodo.1188976) by Steven R. Livingstone and Frank A. Russo via [Hugging Face](https://huggingface.co/datasets/mteb/RAVDESS_AV), with mouth tracking and captions added. Demo license [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).*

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
just record-depth                                # Open the D435i fine-tuning wizard in VSR (mic off)
just record-depth avsr                           # Open the wizard with Flamingo and microphone
just live --d435 --lip-depth                     # Standalone depth measurements without speech recognition
```

### Live UI Controls

- **Lip Depth** — select the D435i, enable the toggle, then hold your lips relaxed for **Calibrate Neutral** (50 valid frames). Choose a rotatable 478-point face, lip mask, depth and contour segmentation, blendshapes or optical flow. **Capture only** means the recognizer uses its standard inputs. **Adapter ready** means the selected model has trained adapter weights and calibration has finished.
- **Save Sample** — after decoding, review the transcript and save before starting the next take. The local `.safetensors` file pairs normalized 88×88 frames at 25 Hz with `lipDepth` columns for neutral-relative displacement in millimeters and validity. Held frames have invalid depth. AVSR includes 16 kHz mono audio. New recordings include calibration mean and noise (`neutralMM`, `baselineSDMM`) and aligned `headPose` columns for cheek depth in millimeters, yaw, pitch, roll in degrees, and validity. The model prediction and reviewed transcript are stored separately.
- **Model selector** — lists all discovered `.safetensors` models across configured search paths, plus **Choose Models Folder…** and **Refresh Models…**.
- **Language / Mode** — switch language (`en`, `pl`, `de`, `es`, `fr`, `it`, `pt`, `ru`, `ar`, `el`) and mode (`avsr` / `asr` / `vsr`) while idle. VSR fixes the language to English.
- **Resources** — the live row updates once a second. App CPU uses 100% per core. RAM is the app’s physical footprint and excludes the camera helper. Mac GPU covers the whole machine. MLX shows active allocations in shared memory. ANE tracker reports average D435i detection time including framework processing. A dash means no sample is available.
- **Cam:** — switch live between Intel RealSense D435i (RGB-D 3D) and any AVFoundation camera (with **Refresh Cameras…**). When switching away from a D435i stream and back, the stream stays paused/warm for instant switching.
- **Mic:** — select an AVFoundation microphone live (with **Refresh Mics…**). The app skips inactive default inputs such as Corsair `Capture Inactive`.
- **Push-to-talk & streaming** — press `Space` or `Enter` (or click **Start Recording**) to record and stop; partial `LIVE:` captions stream every ~0.8 s alongside video FPS, pose/depth, mic dB, decode timing, RTF, and peak Metal memory metrics.

### Fine-tune the lip depth adapter locally

Run `just record-depth` or `just record-depth avsr`. You can also choose **Fine-tune…** in the English D435i recognition window.

1. Face the camera with relaxed lips. Hold steady for 0.8 seconds and remain still for 50 consecutive neutral frames. The wizard restarts setup if it loses tracking or sees excessive motion or noise.
2. Press Space to start, read the line and press Space again. Correct the spoken words independently of the model prediction. Select **Save & Continue** and choose a folder on the first take. Use **Retake** if needed.
3. Review the five recordings or select **Use Saved Clips…**. Choose English recordings from one mode. Remove flagged clips and correct the labels. Edits on this screen apply to this run only. Include at least three distinct lines. The wizard groups repeats by normalized wording and reserves the final quarter of alphabetically sorted lines, rounded up, for evaluation.
4. Choose **Train & Evaluate Locally**. The app pauses the camera, caches frozen encoder features and runs three passes of Adam on a fresh depth adapter. It scores free-running transcripts on the same held-out recordings with and without the adapter. A lower training loss alone does not establish a lower word error rate.
5. Inspect each comparison before choosing **Install Adapter…**. Confirming writes the sidecar beside the selected model. Reload the model and calibrate Lip Depth to use it. **Done** leaves an unsaved trial uninstalled.

The wizard checks for at least one second of changing video, 80% valid depth and 80% valid pose when recorded, plus audible input for AVSR. Initial setup allows up to 15 mm cheek-depth variation, 5° of variation per rotation axis and 2 mm neutral standard deviation. These are experimental limits. A small prompt set is a pipeline check. Use independently reviewed recordings from other sessions to measure accuracy.

### Replay D435i recordings

```bash
./build/Release/mwhisper replay --inspect ~/mwhisper-models/lip-depth-*.safetensors
./build/Release/mwhisper replay path/to/recording.safetensors
./build/Release/mwhisper replay --compare-depth path/to/recording.safetensors
```

Replay reads older recordings without rewriting them. It treats missing samples and displacements beyond ±60 mm as invalid. Live measurement also requires cheek probes on both sides within 60 mm of median lip depth. This is a geometric filter. It cannot establish immunity to head motion.

No trained depth adapter is bundled. The optional file next to `<model>.safetensors` is `<model>.lip-depth.safetensors`. Its metadata must include `architecture=lip-depth-mlp-v1`, `baseModel=<model>.safetensors`, `trained=true` and `fps=25`. The adapter uses two MLX linear layers (`input` 3→32, SiLU, `output` 32→512) and a one-element `gate`. It adds a tanh-gated residual after the ResEncoder for valid frames only. Inputs are displacement in millimeters, change since the preceding frame (zero across gaps), and validity. The original model and ANE weights stay unchanged.

Comparison requires a trained adapter. It scores both passes against the saved transcript. Check the reference words independently before interpreting WER.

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
- **D435i capture** — The privileged helper aligns RGB and depth and publishes the latest frame through a private, memory-mapped ring file. Pass the same path to `d435-stream --ring` and `live --d435-ring`. The app unlinks the file after opening it and runs depth gating, face tracking and 25 fps mouth cropping through `AvsrMouthPipeline`.
