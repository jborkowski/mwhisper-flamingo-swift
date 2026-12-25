set dotenv-load := true

# Build Release binary, stage bundles/frameworks, and package signed MWhisperLive.app
build:
    #!/usr/bin/env bash
    set -euo pipefail
    xcodebuild \
      -scheme mwhisper \
      -destination 'platform=OS X' \
      -derivedDataPath .build/xcode \
      -configuration Release \
      ENABLE_CODE_COVERAGE=NO \
      CLANG_COVERAGE_MAPPING=NO \
      build
    products=".build/xcode/Build/Products/Release"
    out="build/Release"
    app="$out/MWhisperLive.app"
    shopt -s nullglob
    bundles=("$products"/*.bundle)
    mkdir -p "$out/Frameworks"
    rm -rf "$out/mwhisper" "$out/Frameworks"/* "$out"/*.bundle "$app"
    mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources" "$app/Contents/Frameworks"
    cp "$products/mwhisper" "$out/mwhisper"
    install_name_tool -add_rpath "@executable_path/Frameworks" "$out/mwhisper"
    codesign --force --sign - "$out/mwhisper"
    cp "$products/mwhisper" "$app/Contents/MacOS/mwhisper"
    install_name_tool -add_rpath "@executable_path/../Frameworks" "$app/Contents/MacOS/mwhisper"
    for b in "${bundles[@]}"; do
      b_name="$(basename "$b")"
      cp -R "$b" "$out/$b_name"
      cp -R "$b" "$app/Contents/Resources/$b_name"
    done

    # Stage the dynamic SwiftPM binary xcframework slices the binary links (MediaPipeTasks*).
    stage_frameworks() {
      local dst="$1"
      local fw_name
      for fw_dir in "$products/PackageFrameworks" "$products"; do
        [[ -d "$fw_dir" ]] || continue
        for fw in "$fw_dir"/*.framework; do
          [[ -d "$fw" ]] || continue
          fw_name="$(basename "$fw")"
          otool -L "$products/mwhisper" | grep -q "@rpath/$fw_name/" || continue
          rm -rf "$dst/$fw_name"
          cp -R "$fw" "$dst/$fw_name"
          chmod -R u+w "$dst/$fw_name"
          codesign --force --sign - "$dst/$fw_name"
        done
      done
      chmod -R u+w "$dst"
    }
    stage_frameworks "$out/Frameworks"
    stage_frameworks "$app/Contents/Frameworks"

    mkdir -p models
    candidates=("models/face_landmarker.task" "$HOME/mwhisper-models/face_landmarker.task")
    if [[ -n "${MWHISPER_MODELS_DIR:-}" ]]; then
      m_dir="${MWHISPER_MODELS_DIR%%:*}"; m_dir="${m_dir/#\~\//$HOME/}"
      candidates=("${m_dir/#\~/$HOME}/face_landmarker.task" "${candidates[@]}")
    fi
    face_task=""
    for c in "${candidates[@]}"; do
      if [[ -f "$c" ]]; then face_task="$c"; break; fi
    done
    if [[ -z "$face_task" ]]; then
      if "$out/mwhisper" download face-landmarker --dir models; then
        face_task="models/face_landmarker.task"
      else
        echo "Warning: could not download models/face_landmarker.task" >&2
      fi
    fi
    if [[ -n "$face_task" ]]; then
      uv run --script scripts/compile_ane.py "$face_task" models
      cp -R models/face_landmarker_ane.task models/face_blendshapes.aimodel "$app/Contents/Resources/"
    fi
    cp scripts/compile_ane.py "$app/Contents/Resources/compile_ane.py"

    cat > "$app/Contents/Info.plist" <<'PLIST'
    <?xml version="1.0" encoding="UTF-8"?>
    <!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
    <plist version="1.0">
    <dict>
        <key>CFBundleIdentifier</key>
        <string>com.mwhisper.live</string>
        <key>CFBundleName</key>
        <string>MWhisperLive</string>
        <key>CFBundleDisplayName</key>
        <string>MWhisper Live</string>
        <key>CFBundleExecutable</key>
        <string>mwhisper</string>
        <key>CFBundlePackageType</key>
        <string>APPL</string>
        <key>CFBundleShortVersionString</key>
        <string>1.0</string>
        <key>CFBundleVersion</key>
        <string>1</string>
        <key>LSMinimumSystemVersion</key>
        <string>14.0</string>
        <key>NSHighResolutionCapable</key>
        <true/>
        <key>NSCameraUsageDescription</key>
        <string>MWhisper Live uses the camera to track mouth movements for audio-visual speech recognition.</string>
        <key>NSMicrophoneUsageDescription</key>
        <string>MWhisper Live uses the microphone to capture speech for live transcription.</string>
    </dict>
    </plist>
    PLIST
    codesign --force --sign - --identifier com.mwhisper.live "$app"
    /System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister -f "$app"

# Convert PyTorch checkpoint to FP16 safetensors and compile CoreAI ANE encoder sidecars
convert input="models/whisper-flamingo_multi-all_small.pt" output="models/mwhisper-flamingo-small-fp16.safetensors":
    ./build/Release/mwhisper convert --input "{{input}}" --output "{{output}}" --fp16
    @if command -v uv >/dev/null 2>&1 && [[ -f scripts/compile_ane.py ]]; then uv run --script scripts/compile_ane.py "{{output}}"; fi

# List or download and convert mWhisper-Flamingo models (e.g. just download small [~/mwhisper-models])
[positional-arguments]
download model="list" dir="" *args:
    #!/usr/bin/env bash
    set -euo pipefail
    if [[ ! -x ./build/Release/mwhisper ]]; then
      just build
    fi
    if [[ "$1" == --* || "$2" == --* ]]; then
      ./build/Release/mwhisper download "$@"
    elif [[ -n "$2" ]]; then
      ./build/Release/mwhisper download "$1" --dir "$2" "${@:3}"
    else
      ./build/Release/mwhisper download "$1" "${@:3}"
    fi

# Convert every complete top-level *.pt checkpoint in a models directory into FP16 safetensors
convert-all dir="":
    #!/usr/bin/env bash
    set -euo pipefail
    if [[ ! -x ./build/Release/mwhisper ]]; then
      just build
    fi
    shopt -s nullglob
    if [[ -n "{{dir}}" ]]; then
      raw_dir="{{dir}}"; raw_dir="${raw_dir/#\~\//$HOME/}"; target_dir="${raw_dir/#\~/$HOME}"
    elif [[ -n "${MWHISPER_MODELS_DIR:-}" ]]; then
      raw_dir="${MWHISPER_MODELS_DIR%%:*}"; raw_dir="${raw_dir/#\~\//$HOME/}"; target_dir="${raw_dir/#\~/$HOME}"
    else
      target_dir="models"
      local_pts=(models/*.pt)
      home_pts=("$HOME/mwhisper-models"/*.pt)
      if [[ "${#local_pts[@]}" -eq 0 && "${#home_pts[@]}" -gt 0 ]]; then
        target_dir="$HOME/mwhisper-models"
      fi
    fi
    found=0
    for pt in "$target_dir"/*.pt; do
      [[ -f "$pt" ]] || continue
      found=1
      base="$(basename "$pt" .pt)"
      if [[ "$base" == whisper-flamingo_multi-all_* ]]; then
        size="${base#whisper-flamingo_multi-all_}"
        out="$target_dir/mwhisper-flamingo-${size}-fp16.safetensors"
      else
        out="$target_dir/${base}-fp16.safetensors"
      fi
      if [[ -s "$out" ]]; then
        echo "Skipping already converted: $pt -> $out"
        continue
      fi
      echo "Converting $pt -> $out"
      err_log="$(mktemp)"
      if ! ./build/Release/mwhisper convert --input "$pt" --output "$out" --fp16 2>"$err_log"; then
        if grep -qiE "Invalid ZIP archive|BadZipFile|Truncated|UnpicklingError" "$err_log"; then
          echo "Skipping incomplete checkpoint: $pt ($(head -n1 "$err_log"))"
          rm -f "$err_log"
          continue
        fi
        cat "$err_log" >&2
        rm -f "$err_log"
        exit 1
      fi
      rm -f "$err_log"
      if command -v uv >/dev/null 2>&1 && [[ -f scripts/compile_ane.py ]]; then
        uv run --script scripts/compile_ane.py "$out" || echo "Warning: ANE compilation skipped for $out" >&2
      fi
    done
    if [[ "$found" -eq 0 ]]; then
      echo "No top-level *.pt files found in $target_dir."
    fi

# Run 4-condition C1-C4 WER ablation and G1-G6 readiness gate evaluation
eval manifest weights="" lang="en" beam="1" *args:
    #!/usr/bin/env bash
    set -euo pipefail
    w="{{weights}}"; w="${w/#\~\//$HOME/}"; w="${w/#\~/$HOME}"
    w_args=()
    if [[ -n "$w" ]]; then w_args=(--weights "$w"); fi
    m="{{manifest}}"; m="${m/#\~\//$HOME/}"; m="${m/#\~/$HOME}"
    extra=({{args}})
    ./build/Release/mwhisper eval --manifest "$m" "${w_args[@]+"${w_args[@]}"}" --lang "{{lang}}" --beam "{{beam}}" "${extra[@]+"${extra[@]}"}"

# Run audio+video decode on a demo clip
run audio="models/demo/muavic_en_aoGJP02CtPA_00002.wav" video="models/demo/muavic_en_aoGJP02CtPA_00002.mp4" lang="en" weights="models/mwhisper-flamingo-small-fp16.safetensors":
    #!/usr/bin/env bash
    set -euo pipefail
    w="{{weights}}"; w="${w/#\~\//$HOME/}"; w="${w/#\~/$HOME}"
    default_name="mwhisper-flamingo-small-fp16.safetensors"
    if [[ "$w" == "models/$default_name" && ! -f "$w" ]]; then
      dirs=("$HOME/mwhisper-models")
      if [[ -n "${MWHISPER_MODELS_DIR:-}" ]]; then
        m_dir="${MWHISPER_MODELS_DIR%%:*}"; m_dir="${m_dir/#\~\//$HOME/}"
        dirs=("${m_dir/#\~/$HOME}" "${dirs[@]}")
      fi
      for d in "${dirs[@]}"; do
        if [[ -f "$d/$default_name" ]]; then w="$d/$default_name"; break; fi
      done
    fi
    ./build/Release/mwhisper decode --weights "$w" --audio "{{audio}}" --video "{{video}}" --lang "{{lang}}" --mode avsr

# Register MWhisperLive.app, request Camera/Mic access, and open Privacy settings if needed
register:
    #!/usr/bin/env bash
    set -euo pipefail
    app="$(pwd)/build/Release/MWhisperLive.app"
    if [[ ! -d "$app" ]]; then
      just build
    fi
    /System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister -f "$app"
    tmp_out="$(mktemp)"
    tmp_err="$(mktemp)"
    trap 'rm -f "$tmp_out" "$tmp_err"' EXIT
    open -n -W --stdout "$tmp_out" --stderr "$tmp_err" "$app" --args permissions --open-settings
    cat "$tmp_out"
    cat "$tmp_err" >&2

# Open System Settings > Privacy & Security > Camera
open-settings:
    open "x-apple.systempreferences:com.apple.preference.security?Privacy_Camera"

# Record D435i depth and MediaPipe Z together, then train and evaluate the fusion adapter
record-depth mode="vsr": (live "en" mode "--d435" "--fusion" "--fine-tune")

# Run live D435i (or webcam fallback) + microphone push-to-talk transcription
[positional-arguments]
live *args:
    #!/usr/bin/env bash
    set -euo pipefail
    if [[ "${EUID:-$(id -u)}" -eq 0 ]]; then
      echo "Run 'just live' without sudo — macOS blocks Microphone access for root. 'just live' elevates only the D435i USB capture helper." >&2
      exit 1
    fi
    has_realsense() { ioreg -p IOUSB -l -w 0 2>/dev/null | grep -qi "RealSense"; }
    authenticate_sudo_for_realsense() {
      if ! sudo -n true 2>/dev/null && [[ -t 0 ]]; then
        echo "Intel RealSense D435i detected — authenticating sudo for USB capture helper (MWhisper Live runs as $(whoami))..."
        sudo -v || true
      fi
    }
    lang="en"
    mode="avsr"
    weights=""
    if [[ $# -gt 0 && "$1" != -* ]]; then
      lang="$1"; shift
      if [[ $# -gt 0 && "$1" != -* ]]; then
        mode="$1"; shift
        if [[ $# -gt 0 && "$1" != -* ]]; then
          weights="$1"; shift
        fi
      fi
    fi
    extra=("$@")
    headless=0
    help_only=0
    skip_d435=0
    expect_camera=0
    expect_mode=0
    has_models_dir_flag=0
    has_lang_flag=0
    has_mode_flag=0
    for a in "${extra[@]+"${extra[@]}"}"; do
      if [[ "$expect_camera" -eq 1 ]]; then
        lc="$(printf '%s' "$a" | tr '[:upper:]' '[:lower:]')"
        if [[ "$lc" != *d435* && "$lc" != *realsense* ]]; then
          skip_d435=1
        fi
        expect_camera=0
        continue
      fi
      if [[ "$expect_mode" -eq 1 ]]; then
        mode="$a"
        expect_mode=0
        continue
      fi
      if [[ "$a" == "-h" || "$a" == "--help" ]]; then
        help_only=1
      elif [[ "$a" == "--headless" ]]; then
        headless=1
      elif [[ "$a" == "--camera" ]]; then
        expect_camera=1
      elif [[ "$a" == --camera=* ]]; then
        lc="$(printf '%s' "${a#--camera=}" | tr '[:upper:]' '[:lower:]')"
        if [[ "$lc" != *d435* && "$lc" != *realsense* ]]; then
          skip_d435=1
        fi
      elif [[ "$a" == "--models-dir" || "$a" == --models-dir=* ]]; then
        has_models_dir_flag=1
      elif [[ "$a" == "--lang" || "$a" == --lang=* ]]; then
        has_lang_flag=1
      elif [[ "$a" == "--mode" ]]; then
        has_mode_flag=1
        expect_mode=1
      elif [[ "$a" == --mode=* ]]; then
        has_mode_flag=1
        mode="${a#--mode=}"
      fi
    done

    app="$(pwd)/build/Release/MWhisperLive.app"
    if [[ ! -f "$app/Contents/Resources/face_landmarker_ane.task" ]]; then
      just build
    fi

    if [[ "$help_only" -eq 1 ]]; then
      exec ./build/Release/mwhisper live --help
    fi

    model_args=()
    if [[ -n "$weights" ]]; then
      weights="${weights/#\~\//$HOME/}"; weights="${weights/#\~/$HOME}"
      if [[ "$weights" != /* ]]; then
        weights="$(pwd)/$weights"
      fi
      model_args+=(--weights "$weights")
    fi
    if [[ "$has_models_dir_flag" -eq 0 && -n "${MWHISPER_MODELS_DIR:-}" ]]; then
      models_dir="${MWHISPER_MODELS_DIR%%:*}"; models_dir="${models_dir/#\~\//$HOME/}"; models_dir="${models_dir/#\~/$HOME}"
      if [[ -n "$models_dir" ]]; then
        if [[ "$models_dir" != /* ]]; then
          models_dir="$(pwd)/$models_dir"
        fi
        model_args+=(--models-dir "$models_dir")
      fi
    fi
    if [[ "$has_lang_flag" -eq 0 ]]; then
      model_args+=(--lang "$lang")
    fi
    if [[ "$has_mode_flag" -eq 0 ]]; then
      model_args+=(--mode "$mode")
    fi

    if [[ "$headless" -eq 1 ]]; then
      if [[ "$mode" != "asr" && "$skip_d435" -eq 0 ]] && has_realsense; then
        authenticate_sudo_for_realsense
      fi
      exec ./build/Release/mwhisper live "${model_args[@]+"${model_args[@]}"}" "${extra[@]+"${extra[@]}"}"
    fi

    tmp_dir="$(mktemp -d /tmp/mw435.XXXXXX)"
    chmod 700 "$tmp_dir"
    tmp_log="$tmp_dir/live.log"
    touch "$tmp_log"
    d435_pid=""
    tail_pid=""
    cleanup() {
      pkill -TERM -f "$app/Contents/MacOS/mwhisper live" 2>/dev/null || true
      if [[ -n "$tail_pid" ]]; then
        kill "$tail_pid" 2>/dev/null || true
        wait "$tail_pid" 2>/dev/null || true
      fi
      if [[ -n "$d435_pid" ]] && kill -0 "$d435_pid" 2>/dev/null; then
        sudo -n kill -TERM "$d435_pid" 2>/dev/null || true
        wait "$d435_pid" 2>/dev/null || true
      fi
      rm -rf "$tmp_dir"
    }
    trap cleanup EXIT INT TERM

    d435_args=()
    if [[ "$skip_d435" -eq 0 ]] && has_realsense; then
      authenticate_sudo_for_realsense
      if sudo -n true 2>/dev/null; then
        ring="$tmp_dir/capture.ring"
        ready="$tmp_dir/d435.ready"
        d435_err="$tmp_dir/d435.err"
        sudo -n "$app/Contents/MacOS/mwhisper" d435-stream --ring "$ring" --ready "$ready" </dev/null 2>"$d435_err" &
        d435_pid=$!
        for _ in $(seq 1 150); do
          [[ -f "$ready" ]] && break
          kill -0 "$d435_pid" 2>/dev/null || break
          sleep 0.1
        done
        if [[ -f "$ready" ]]; then
          d435_args=(--d435-ring "$ring")
        else
          echo "D435i helper failed to start: $(tr '\n' ' ' < "$d435_err" 2>/dev/null); falling back to system camera." >&2
          d435_pid=""
        fi
      else
        echo "D435i USB capture needs sudo credentials — falling back to system camera." >&2
      fi
    fi

    tail -n +1 -f "$tmp_log" &
    tail_pid=$!
    open -n -W --stdout "$tmp_log" --stderr "$tmp_log" "$app" --args live "${model_args[@]+"${model_args[@]}"}" "${d435_args[@]+"${d435_args[@]}"}" "${extra[@]+"${extra[@]}"}"
    sleep 0.2

# Run unit and preflight verification tests with Metal support
test:
    #!/usr/bin/env bash
    set -euo pipefail
    xcodebuild -scheme mwhisper-flamingo-swift-Package -destination 'platform=OS X' -derivedDataPath .build/xcode build-for-testing
    DYLD_FRAMEWORK_PATH="$(pwd)/.build/xcode/Build/Products/Debug:$(pwd)/.build/xcode/Build/Products/Debug/PackageFrameworks" \
      xcrun xctest .build/xcode/Build/Products/Debug/MWhisperFlamingoTests.xctest
