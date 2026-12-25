# AGENTS.md

<important if="you are writing or editing code">
- Never invent helpers, parsers, layers, or wrappers that already exist in this repo, its linked packages (`MLX`, `MLXNN`, `MLXFast`, `Tokenizers`, `Hub`, `ArgumentParser`, `AvsrMouthPipeline`), or Apple/stdlib frameworks (`AVFoundation`, `Accelerate`/`vDSP`/`vImage`, `Vision`, `Foundation`). Check existing APIs first and reuse them.
</important>

<important if="you are verifying changes or running commands">
- Do not run the full test suite (`just test` / `xctest`) or heavy GPU/ANE workloads unless explicitly asked, or when a behaviour change requires a single targeted test (`-only-testing:MWhisperFlamingoTests/<TestClass>/<testMethod>`). Prefer a fast incremental compile check (`xcodebuild -scheme mwhisper -destination 'platform=OS X' -derivedDataPath .build/xcode build -quiet`).
- Never emit empty progress or waiting turns; batch work and wait synchronously (`WaitMsBeforeAsync: 10000`) whenever possible.
</important>
