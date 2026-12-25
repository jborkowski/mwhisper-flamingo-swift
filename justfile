# Build Release binary and stage Metal and tokenizer resource bundles
build:
    #!/usr/bin/env bash
    set -euo pipefail
    xcodebuild \
      -scheme mwhisper \
      -destination 'platform=OS X' \
      -derivedDataPath .build/xcode \
      -configuration Release \
      build
    products=".build/xcode/Build/Products/Release"
    out="build/Release"
    mkdir -p "$out"
    rm -rf "$out/mwhisper" "$out/mlx-swift_Cmlx.bundle" "$out/mwhisper-flamingo-swift_MWhisperFlamingo.bundle"
    cp "$products/mwhisper" "$out/mwhisper"
    cp -R "$products/mlx-swift_Cmlx.bundle" "$out/mlx-swift_Cmlx.bundle"
    cp -R "$products/mwhisper-flamingo-swift_MWhisperFlamingo.bundle" "$out/mwhisper-flamingo-swift_MWhisperFlamingo.bundle"

# Convert PyTorch checkpoint to FP16 safetensors
convert input="models/whisper-flamingo_multi-all_small.pt" output="models/mwhisper-flamingo-small-fp16.safetensors":
    ./build/Release/mwhisper convert --input "{{input}}" --output "{{output}}" --fp16

# Run audio+video decode on a demo clip
run audio="models/demo/muavic_en_aoGJP02CtPA_00002.wav" video="models/demo/muavic_en_aoGJP02CtPA_00002.mp4" lang="en" weights="models/mwhisper-flamingo-small-fp16.safetensors":
    ./build/Release/mwhisper decode --weights "{{weights}}" --audio "{{audio}}" --video "{{video}}" --lang "{{lang}}" --mode avsr
