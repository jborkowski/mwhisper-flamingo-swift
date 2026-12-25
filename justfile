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
    mkdir -p "$out/Frameworks"
    rm -rf "$out/mwhisper" "$out/mlx-swift_Cmlx.bundle" "$out/mwhisper-flamingo-swift_MWhisperFlamingo.bundle"
    rm -rf "$out/Frameworks"/*
    cp "$products/mwhisper" "$out/mwhisper"
    install_name_tool -add_rpath "@executable_path/Frameworks" "$out/mwhisper"
    codesign --force --sign - "$out/mwhisper"
    cp -R "$products/mlx-swift_Cmlx.bundle" "$out/mlx-swift_Cmlx.bundle"
    cp -R "$products/mwhisper-flamingo-swift_MWhisperFlamingo.bundle" "$out/mwhisper-flamingo-swift_MWhisperFlamingo.bundle"

    rm -rf "$app"
    mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources" "$app/Contents/Frameworks"
    cp "$products/mwhisper" "$app/Contents/MacOS/mwhisper"
    install_name_tool -add_rpath "@executable_path/../Frameworks" "$app/Contents/MacOS/mwhisper"
    cp -R "$products/mlx-swift_Cmlx.bundle" "$app/Contents/Resources/mlx-swift_Cmlx.bundle"
    cp -R "$products/mwhisper-flamingo-swift_MWhisperFlamingo.bundle" "$app/Contents/Resources/mwhisper-flamingo-swift_MWhisperFlamingo.bundle"

    # Stage all SwiftPM binary xcframework slices (MediaPipeTasks*, LibUSB, librealsense2, opencv2, OpenCVImgProc).
    stage_frameworks() {
      local dst="$1"
      local fw_name
      for fw_dir in "$products/PackageFrameworks" "$products"; do
        [[ -d "$fw_dir" ]] || continue
        for fw in "$fw_dir"/*.framework; do
          [[ -d "$fw" ]] || continue
          fw_name="$(basename "$fw")"
          rm -rf "$dst/$fw_name"
          cp -R "$fw" "$dst/$fw_name"
        done
      done
      chmod -R u+w "$dst"
    }
    stage_frameworks "$out/Frameworks"
    stage_frameworks "$app/Contents/Frameworks"

    mkdir -p models
    expand_tilde() {
      local p="$1"
      if [[ "$p" == "~" ]]; then
        printf '%s\n' "$HOME"
      elif [[ "$p" == "~/"* ]]; then
        printf '%s\n' "$HOME/${p#~/}"
      else
        printf '%s\n' "$p"
      fi
    }
    face_task=""
    if [[ -n "${MWHISPER_MODELS_DIR:-}" ]]; then
      env_dir="$(expand_tilde "${MWHISPER_MODELS_DIR%%:*}")"
      [[ -f "$env_dir/face_landmarker.task" ]] && face_task="$env_dir/face_landmarker.task"
    fi
    if [[ -z "$face_task" && -f "models/face_landmarker.task" ]]; then
      face_task="models/face_landmarker.task"
    fi
    if [[ -z "$face_task" && -f "$HOME/mwhisper-models/face_landmarker.task" ]]; then
      face_task="$HOME/mwhisper-models/face_landmarker.task"
    fi
    if [[ -z "$face_task" ]]; then
      tmp_task="$(mktemp models/face_landmarker.task.tmp.XXXXXX)"
      if curl -fsSL "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task" -o "$tmp_task"; then
        mv "$tmp_task" "models/face_landmarker.task"
        face_task="models/face_landmarker.task"
      else
        rm -f "$tmp_task"
        echo "Warning: could not download models/face_landmarker.task" >&2
      fi
    fi
    if [[ -n "$face_task" && -f "$face_task" ]]; then
      cp "$face_task" "$app/Contents/Resources/face_landmarker.task"
    fi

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
    codesign --force --deep --sign - --identifier com.mwhisper.live "$app"
    /System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister -f "$app"

# Convert PyTorch checkpoint to FP16 safetensors
convert input="models/whisper-flamingo_multi-all_small.pt" output="models/mwhisper-flamingo-small-fp16.safetensors":
    ./build/Release/mwhisper convert --input "{{input}}" --output "{{output}}" --fp16

# List or download and convert mWhisper-Flamingo models (e.g. just download small [~/mwhisper-models])
download model="list" dir="" *args:
    #!/usr/bin/env bash
    set -euo pipefail
    if [[ ! -x ./build/Release/mwhisper ]]; then
      just build
    fi
    expand_tilde() {
      local p="$1"
      if [[ "$p" == "~" ]]; then
        printf '%s\n' "$HOME"
      elif [[ "$p" == "~/"* ]]; then
        printf '%s\n' "$HOME/${p#~/}"
      else
        printf '%s\n' "$p"
      fi
    }
    dir_args=()
    if [[ -n "{{dir}}" ]]; then
      dir_args=(--dir "$(expand_tilde "{{dir}}")")
    elif [[ -n "${MWHISPER_MODELS_DIR:-}" ]]; then
      dir_args=(--dir "$(expand_tilde "${MWHISPER_MODELS_DIR%%:*}")")
    fi
    extra=({{args}})
    ./build/Release/mwhisper download "{{model}}" "${dir_args[@]+"${dir_args[@]}"}" "${extra[@]+"${extra[@]}"}"

# Convert every complete top-level *.pt checkpoint in a models directory into FP16 safetensors
convert-all dir="":
    #!/usr/bin/env bash
    set -euo pipefail
    if [[ ! -x ./build/Release/mwhisper ]]; then
      just build
    fi
    expand_tilde() {
      local p="$1"
      if [[ "$p" == "~" ]]; then
        printf '%s\n' "$HOME"
      elif [[ "$p" == "~/"* ]]; then
        printf '%s\n' "$HOME/${p#~/}"
      else
        printf '%s\n' "$p"
      fi
    }
    shopt -s nullglob
    target_dir=""
    if [[ -n "{{dir}}" ]]; then
      target_dir="$(expand_tilde "{{dir}}")"
    elif [[ -n "${MWHISPER_MODELS_DIR:-}" ]]; then
      target_dir="$(expand_tilde "${MWHISPER_MODELS_DIR%%:*}")"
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
        if grep -qiE "Invalid ZIP archive|EOCD signature not found|File smaller than EOCD|Truncated" "$err_log"; then
          echo "Skipping incomplete checkpoint: $pt ($(head -n1 "$err_log"))"
          rm -f "$err_log"
          continue
        fi
        cat "$err_log" >&2
        rm -f "$err_log"
        exit 1
      fi
      rm -f "$err_log"
    done
    if [[ "$found" -eq 0 ]]; then
      echo "No top-level *.pt files found in $target_dir."
    fi

# Run audio+video decode on a demo clip
run audio="models/demo/muavic_en_aoGJP02CtPA_00002.wav" video="models/demo/muavic_en_aoGJP02CtPA_00002.mp4" lang="en" weights="models/mwhisper-flamingo-small-fp16.safetensors":
    #!/usr/bin/env bash
    set -euo pipefail
    expand_tilde() {
      local p="$1"
      if [[ "$p" == "~" ]]; then
        printf '%s\n' "$HOME"
      elif [[ "$p" == "~/"* ]]; then
        printf '%s\n' "$HOME/${p#~/}"
      else
        printf '%s\n' "$p"
      fi
    }
    w="$(expand_tilde "{{weights}}")"
    if [[ "$w" == "models/mwhisper-flamingo-small-fp16.safetensors" && ! -f "$w" ]]; then
      if [[ -n "${MWHISPER_MODELS_DIR:-}" ]]; then
        env_dir="$(expand_tilde "${MWHISPER_MODELS_DIR%%:*}")"
        if [[ -f "$env_dir/mwhisper-flamingo-small-fp16.safetensors" ]]; then
          w="$env_dir/mwhisper-flamingo-small-fp16.safetensors"
        fi
      fi
      if [[ ! -f "$w" && -f "$HOME/mwhisper-models/mwhisper-flamingo-small-fp16.safetensors" ]]; then
        w="$HOME/mwhisper-models/mwhisper-flamingo-small-fp16.safetensors"
      fi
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
    if [[ -s "$tmp_err" ]]; then
      cat "$tmp_err" >&2
    fi

# Open System Settings > Privacy & Security > Camera
open-settings:
    open "x-apple.systempreferences:com.apple.preference.security?Privacy_Camera"

# Run live D435i (or webcam fallback) + microphone push-to-talk transcription
live lang="en" mode="avsr" weights="" *args:
    #!/usr/bin/env bash
    set -euo pipefail
    if [[ "${EUID:-$(id -u)}" -eq 0 ]]; then
      echo "Run 'just live' without sudo — macOS blocks Microphone access for root. 'just live' elevates only the D435i USB capture helper." >&2
      exit 1
    fi
    expand_tilde() {
      local p="$1"
      if [[ "$p" == "~" ]]; then
        printf '%s\n' "$HOME"
      elif [[ "$p" == "~/"* ]]; then
        printf '%s\n' "$HOME/${p#~/}"
      else
        printf '%s\n' "$p"
      fi
    }
    extra=({{args}})
    headless=0
    skip_d435=0
    expect_camera=0
    has_models_dir_flag=0
    for a in "${extra[@]+"${extra[@]}"}"; do
      if [[ "$expect_camera" -eq 1 ]]; then
        lc="$(printf '%s' "$a" | tr '[:upper:]' '[:lower:]')"
        if [[ "$lc" != *d435* && "$lc" != *realsense* ]]; then
          skip_d435=1
        fi
        expect_camera=0
        continue
      fi
      if [[ "$a" == "--headless" ]]; then
        headless=1
      elif [[ "$a" == "--camera" ]]; then
        expect_camera=1
      elif [[ "$a" == "--models-dir" ]]; then
        has_models_dir_flag=1
      fi
    done

    app="$(pwd)/build/Release/MWhisperLive.app"
    if [[ ! -d "$app" ]]; then
      just build
    fi

    model_args=()
    weights="{{weights}}"
    if [[ -n "$weights" ]]; then
      weights="$(expand_tilde "$weights")"
      if [[ "$weights" != /* ]]; then
        weights="$(pwd)/$weights"
      fi
      model_args+=(--weights "$weights")
    fi
    if [[ "$has_models_dir_flag" -eq 0 && -n "${MWHISPER_MODELS_DIR:-}" ]]; then
      models_dir="$(expand_tilde "${MWHISPER_MODELS_DIR%%:*}")"
      if [[ -n "$models_dir" ]]; then
        if [[ "$models_dir" != /* ]]; then
          models_dir="$(pwd)/$models_dir"
        fi
        model_args+=(--models-dir "$models_dir")
      fi
    fi

    if [[ "$headless" -eq 1 ]]; then
      if [[ "{{mode}}" == "avsr" && "$skip_d435" -eq 0 ]]; then
        if ioreg -p IOUSB -l -w 0 2>/dev/null | grep -qi "RealSense"; then
          if ! sudo -n true 2>/dev/null && [[ -t 0 ]]; then
            echo "Intel RealSense D435i detected — authenticating sudo for USB capture helper (MWhisper Live runs as $(whoami))..."
            sudo -v || true
          fi
        fi
      fi
      exec ./build/Release/mwhisper live "${model_args[@]+"${model_args[@]}"}" --lang "{{lang}}" --mode "{{mode}}" "${extra[@]+"${extra[@]}"}"
    fi

    tmp_dir="$(mktemp -d)"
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
    if [[ "$skip_d435" -eq 0 ]]; then
      if ioreg -p IOUSB -l -w 0 2>/dev/null | grep -qi "RealSense"; then
        if ! sudo -n true 2>/dev/null && [[ -t 0 ]]; then
          echo "Intel RealSense D435i detected — authenticating sudo for USB capture helper (MWhisper Live runs as $(whoami))..."
          sudo -v || true
        fi
        if sudo -n true 2>/dev/null; then
          fifo="$tmp_dir/d435.fifo"
          ready="$tmp_dir/d435.ready"
          d435_err="$tmp_dir/d435.err"
          mkfifo "$fifo"
          sudo -n "$app/Contents/MacOS/mwhisper" d435-stream --preview --out "$fifo" --ready "$ready" </dev/null 2>"$d435_err" &
          d435_pid=$!
          for _ in $(seq 1 150); do
            if [[ -f "$ready" ]]; then
              break
            fi
            if ! kill -0 "$d435_pid" 2>/dev/null; then
              break
            fi
            sleep 0.1
          done
          if [[ -f "$ready" ]]; then
            d435_args=(--d435-pipe "$fifo")
          else
            echo "D435i helper failed to start: $(tr '\n' ' ' < "$d435_err" 2>/dev/null); falling back to system camera." >&2
            d435_pid=""
          fi
        else
          echo "D435i USB capture needs sudo credentials — falling back to system camera." >&2
        fi
      fi
    fi

    tail -n +1 -f "$tmp_log" &
    tail_pid=$!
    open -n -W --stdout "$tmp_log" --stderr "$tmp_log" "$app" --args live "${model_args[@]+"${model_args[@]}"}" --lang "{{lang}}" --mode "{{mode}}" "${d435_args[@]+"${d435_args[@]}"}" "${extra[@]+"${extra[@]}"}"
    sleep 0.2

# Run unit and preflight verification tests with Metal support
test:
    #!/usr/bin/env bash
    set -euo pipefail
    xcodebuild -scheme mwhisper-flamingo-swift-Package -destination 'platform=OS X' -derivedDataPath .build/xcode build-for-testing
    DYLD_FRAMEWORK_PATH="$(pwd)/.build/xcode/Build/Products/Debug:$(pwd)/.build/xcode/Build/Products/Debug/PackageFrameworks" \
      xcrun xctest .build/xcode/Build/Products/Debug/MWhisperFlamingoTests.xctest
