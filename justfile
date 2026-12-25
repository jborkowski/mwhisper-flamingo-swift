# Build Release binary, stage bundles, and package signed MWhisperLive.app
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
    mkdir -p "$out"
    rm -rf "$out/mwhisper" "$out/mlx-swift_Cmlx.bundle" "$out/mwhisper-flamingo-swift_MWhisperFlamingo.bundle"
    cp "$products/mwhisper" "$out/mwhisper"
    cp -R "$products/mlx-swift_Cmlx.bundle" "$out/mlx-swift_Cmlx.bundle"
    cp -R "$products/mwhisper-flamingo-swift_MWhisperFlamingo.bundle" "$out/mwhisper-flamingo-swift_MWhisperFlamingo.bundle"

    app="$out/MWhisperLive.app"
    rm -rf "$app"
    mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
    cp "$products/mwhisper" "$app/Contents/MacOS/mwhisper"
    cp -R "$products/mlx-swift_Cmlx.bundle" "$app/Contents/Resources/mlx-swift_Cmlx.bundle"
    cp -R "$products/mwhisper-flamingo-swift_MWhisperFlamingo.bundle" "$app/Contents/Resources/mwhisper-flamingo-swift_MWhisperFlamingo.bundle"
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

# Run audio+video decode on a demo clip
run audio="models/demo/muavic_en_aoGJP02CtPA_00002.wav" video="models/demo/muavic_en_aoGJP02CtPA_00002.mp4" lang="en" weights="models/mwhisper-flamingo-small-fp16.safetensors":
    ./build/Release/mwhisper decode --weights "{{weights}}" --audio "{{audio}}" --video "{{video}}" --lang "{{lang}}" --mode avsr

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

# Run live Mac camera + microphone push-to-talk transcription
live lang="en" mode="avsr" weights="models/mwhisper-flamingo-small-fp16.safetensors" *args:
    #!/usr/bin/env bash
    set -euo pipefail
    extra=({{args}})
    for a in "${extra[@]+"${extra[@]}"}"; do
      if [[ "$a" == "--headless" ]]; then
        exec ./build/Release/mwhisper live --weights "{{weights}}" --lang "{{lang}}" --mode "{{mode}}" "${extra[@]+"${extra[@]}"}"
      fi
    done
    weights="{{weights}}"
    if [[ "$weights" != /* ]]; then
      weights="$(pwd)/$weights"
    fi
    app="$(pwd)/build/Release/MWhisperLive.app"
    if [[ ! -d "$app" ]]; then
      just build
    fi
    tmp_log="$(mktemp)"
    tail -n +1 -f "$tmp_log" &
    tail_pid=$!
    trap 'kill "$tail_pid" 2>/dev/null || true; wait "$tail_pid" 2>/dev/null || true; rm -f "$tmp_log"' EXIT
    open -n -W --stdout "$tmp_log" --stderr "$tmp_log" "$app" --args live --weights "$weights" --lang "{{lang}}" --mode "{{mode}}" "${extra[@]+"${extra[@]}"}"

# Run unit and preflight verification tests with Metal support
test:
    xcodebuild -scheme mwhisper-flamingo-swift-Package -destination 'platform=OS X' -derivedDataPath .build/xcode build-for-testing
    xcrun xctest .build/xcode/Build/Products/Debug/MWhisperFlamingoTests.xctest
