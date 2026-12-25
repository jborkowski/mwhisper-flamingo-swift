# visual-speech-swift

**Visual speech recognition for Apple Silicon Macs, built with Swift and MLX.** Transcribe silent video by reading lip movements, combine video with audio, or use audio alone. The live app and command-line tool run locally.

![Silent lipreading demo showing the tracked mouth, the 88×88 grayscale crop, and USR 2.0 Huge predictions alongside reference transcripts](docs/silent-lipreading.webp)

**Offline lipreading demo.** Two speakers each read the same two sentences. With the audio removed, USR 2.0 Huge matched three of the four transcripts exactly. In the last clip, it read “sitting” as “taken.”

*Demo adapted from [RAVDESS](https://doi.org/10.5281/zenodo.1188976) by Steven R. Livingstone and Frank A. Russo via [Hugging Face](https://huggingface.co/datasets/mteb/RAVDESS_AV), with mouth tracking and captions added. Demo license [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).*

## Recognition modes

| Mode | Input | Model | Live command |
| --- | --- | --- | --- |
| Visual speech recognition (VSR) | Video only, microphone off | USR 2.0 Base+ or Huge, English | `just live en vsr` |
| Audio-visual speech recognition (AVSR) | Video and audio | mWhisper-Flamingo | `just live en avsr` |
| Automatic speech recognition (ASR) | Audio only | mWhisper-Flamingo | `just live en asr` |

For live lipreading, use a built-in webcam, an external camera or an iPhone via Continuity Camera. An Intel RealSense D435i adds stereo depth through [AvsrMouthPipeline](https://github.com/jborkowski/d435-avsr-spike). The [depth wizard](#fine-tune-the-lip-depth-adapter-locally) compares measured lip motion with relative depth estimated from video.

## Requirements

- macOS 14+ on Apple Silicon (`arm64`)
- Xcode 27 and [uv](https://docs.astral.sh/uv/) for the build and checkpoint conversion
- D435i tracking, MediaPipe Z and full-face video import require macOS 27+ and Apple Neural Engine
- [`just`](https://github.com/casey/just)
- Optional: Intel RealSense D435i (`sudo` is used only for the D435i USB capture helper)

## Start with silent lipreading

```bash
just build
just download usr2 models
just live en vsr
```

The app opens with **USR 2.0 Base+** and the microphone off. Face the camera and check the mouth preview. Press **Space** to start, say a short sentence, then press **Space** again to see the transcript.

For audio-visual or audio-only recognition, download a compatible checkpoint with `just download small models` and choose a mode from the table. Running `just live` without arguments defaults to AVSR.

Use `just register` to request camera and microphone permissions and `just test` to run the test suite.

**Existing integrations.** The Swift package is now `visual-speech-swift`. You can keep using `import MWhisperFlamingo`, the `mwhisper` executable and the same model directories.

### USR 2.0 models and offline video

Choose **USR 2.0 Huge** from the model picker to try the larger model. Both models are available under **Model → Download Model**. To launch Huge directly, run

```bash
just download usr2-huge models
just live en vsr models/usr2-huge-fp16.safetensors
```

Both sizes use the [fine-tuned high-resource checkpoints](https://github.com/ahaliassos/usr2#pretrained-models) and the same English vocabulary. The bundled Python converter keeps the visual encoder and attention decoder. MLX runs greedy decoding (beam 1, CTC weight 0). A recording can be up to 30 seconds.

If Google Drive limits downloads, put the original [Base+](https://drive.google.com/file/d/18vmJjdem5XPOA8bmizybIW5sLJuHMdRR/view) or [Huge](https://drive.google.com/file/d/1LzFOTYu45zCLOHGVLQt7pMGjw6jmmo9Y/view) file in `models/` with its original filename. Rerun the corresponding download command to convert it locally.

For a full-face video up to 30 seconds, use `replay` to track and crop the mouth. For an existing 25 fps mouth crop (96×96 or 88×88), use `decode`. Neither command needs an audio track.

```bash
./build/Release/mwhisper replay face.mov --mode vsr
./build/Release/mwhisper decode --mode vsr --video mouth.mp4 --models-dir models
```

## Model Paths & Conversion

The app detects mWhisper-Flamingo checkpoint dimensions from tensor shapes. It looks for `.safetensors` weights in this order.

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
just download usr2 models                        # USR 2.0 Base+ for silent English lipreading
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

Run `just live` as your normal user. Only the D435i USB helper uses `sudo`. You can switch models and modes while idle. The app remembers the last model used for each family and starts on MLX while Neural Engine encoders load.

```bash
just live                                        # Auto-picks model and D435i (or system camera fallback)
MWHISPER_MODELS_DIR=~/mwhisper-models just live  # Point at a custom models directory
just live pl avsr                                # Start in Polish (pl) with AVSR
just live en asr                                 # Start in English (en) with ASR
just live en avsr "" --models-dir ~/mwhisper-models
just live en avsr "" --camera "FaceTime"         # Skip D435i and pick an AVFoundation camera
just live en avsr "" --headless                  # Terminal-only mode (Space/Enter to record, q to quit)
just record-depth                                # Record D435i + MediaPipe Z and train locally (mic off)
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

Run **`just record-depth`**. The wizard enables D435i stereo depth and MediaPipe Z together. It defaults to English VSR with the microphone off. For Flamingo with audio, append `avsr`.

1. Face the camera with relaxed lips. Hold steady for 0.8 seconds and remain still for 50 consecutive neutral frames. The wizard restarts setup if it loses tracking or sees excessive motion or noise.
2. Press Space to start, read the line and press Space again. Correct the spoken words independently of the model prediction. Select **Save & Continue** and choose a folder on the first take. Use **Retake** if needed.
3. Review the five recordings. For fusion, each clip needs both signals valid together on at least 80% of frames. Older stereo-only clips cannot supply MediaPipe Z. Use at least three distinct lines. The wizard keeps repeated lines together and holds out the last quarter of sorted prompts, rounded up.
4. Choose **Train & Evaluate Locally**. The wizard trains three fresh adapters and compares **No adapter**, **MediaPipe Z**, **D435 mm** and **Fusion** on the same held-out clips. It also scores any installed fusion adapter separately.
5. Review the transcripts and word error rates. **Install Fusion…** asks before saving beside the selected model. **Done** leaves an unsaved trial uninstalled. Reload the model with both depth toggles enabled to use the saved adapter.

The wizard checks for at least one second of changing video, 80% valid depth and 80% valid pose when recorded, plus audible input for AVSR. Initial setup allows up to 15 mm cheek-depth variation, 5° of variation per rotation axis and 2 mm neutral standard deviation. These are experimental limits. A small prompt set is a pipeline check. Use independently reviewed recordings from other sessions to measure accuracy.

### Next steps for lip depth and mobile use

The [BIWI 3D Audiovisual Corpus of Affective Communication](https://tsapps.nist.gov/BDbC/Search/Details/492) from ETH Zurich inspired our MediaPipe Z experiment. BIWI recorded speech alongside 3D face scans at 25 fps. Can a single RGB camera capture enough of that lip motion to improve recognition? We estimate protrusion from the difference between cheek and lip [landmark Z values](https://developers.google.com/edge/api/mediapipe/swift/vision/Classes/NormalizedLandmark), scaled by the distance between iris centers. This signal is relative. We use BIWI as a research reference and train on reviewed local recordings.

1. **Establish the Intel D435i baseline.** Use `just record-depth`. Check that rounding the lips changes both signals more than moving the head with relaxed lips. The five default prompts leave only eight words for scoring. Collect varied phrases and reserve a second session with unseen sentences. Compare word errors for all four conditions on identical clips before choosing an adapter.
2. **Try the iPhone as a webcam today.** In the Mac app, select the iPhone under **Cam**, enable **MediaPipe Z**, then choose **Fine-tune…**. [Continuity Camera](https://support.apple.com/en-us/102546) uses the rear cameras. This tests RGB video and estimated Z. Compare against the same crops with the adapter off.
3. **Test front TrueDepth on iOS next.** Build a small [synchronized video and depth recorder](https://developer.apple.com/documentation/avfoundation/streaming-depth-data-from-the-truedepth-camera). Measure noise, missing depth and head-motion sensitivity on the actual phone. Keep iPhone recordings and adapters separate from D435i data. Train on the Mac first.
4. **Test pocket placement.** Compare an eye-level mount with the phone clipped above a chest pocket, camera angled toward the face. Keep the eyes, cheeks and lips visible. Measure tracking coverage, word errors, latency and heat while standing and walking. A covered camera cannot support lipreading. On-device recognition is a future step.

### Replay D435i recordings

```bash
./build/Release/mwhisper replay --inspect ~/mwhisper-models/lip-depth-*.safetensors
./build/Release/mwhisper replay path/to/recording.safetensors
./build/Release/mwhisper replay --compare-depth path/to/recording.safetensors
```

Replay reads older recordings without rewriting them. It treats missing samples and displacements beyond ±60 mm as invalid. Live measurement also requires cheek probes on both sides within 60 mm of median lip depth. This is a geometric filter. It cannot establish immunity to head motion.

Fusion weights live in `<model>.fusion.lip-depth.safetensors` beside the base model. Each signal supplies its value, change since the previous frame and validity. D435i uses millimeters and MediaPipe Z uses relative landmark depth. The 6→32→512 adapter adds a gated residual after the ResEncoder. The original model, ANE weights and single-source adapters stay unchanged.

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

- **Noise evaluation** — A 0 dB SNR test still includes speech audio.
- **D435i capture** — The privileged helper aligns RGB and depth and publishes the latest frame through a private, memory-mapped ring file. Pass the same path to `d435-stream --ring` and `live --d435-ring`. The app unlinks the file after opening it and runs depth gating, face tracking and 25 fps mouth cropping through `AvsrMouthPipeline`.
