// swift-tools-version: 6.0

import PackageDescription

let package = Package(
    name: "mwhisper-flamingo-swift",
    platforms: [
        .macOS(.v14)
    ],
    products: [
        .library(
            name: "MWhisperFlamingo",
            targets: ["MWhisperFlamingo"]
        ),
        .executable(
            name: "mwhisper",
            targets: ["mwhisper"]
        )
    ],
    dependencies: [
        .package(url: "https://github.com/apple/swift-argument-parser.git", from: "1.5.0"),
        .package(
            url: "https://github.com/ml-explore/mlx-swift.git",
            exact: "0.33.1"
        ),
        .package(
            url: "https://github.com/jborkowski/d435-avsr-spike.git",
            branch: "main"
        ),
        .package(
            url: "https://github.com/huggingface/swift-transformers.git",
            from: "1.4.0"
        )
    ],
    targets: [
        .target(
            name: "CD435SignalBus",
            path: "Sources/CD435SignalBus",
            publicHeadersPath: "include"
        ),
        .target(
            name: "MWhisperFlamingo",
            dependencies: [
                "CD435SignalBus",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXOptimizers", package: "mlx-swift"),
                .product(name: "AvsrMouthPipeline", package: "d435-avsr-spike"),
                .product(name: "Hub", package: "swift-transformers"),
                .product(name: "Tokenizers", package: "swift-transformers")
            ],
            resources: [
                .copy("Resources/whisper"),
                .copy("Resources/convert.py"),
                .copy("Resources/usr2-units.txt"),
                .copy("Resources/usr2-LICENSE.txt")
            ]
        ),
        .executableTarget(
            name: "mwhisper",
            dependencies: [
                "MWhisperFlamingo",
                .product(name: "ArgumentParser", package: "swift-argument-parser"),
                .product(name: "MLX", package: "mlx-swift")
            ]
        ),
        .testTarget(
            name: "MWhisperFlamingoTests",
            dependencies: [
                "mwhisper",
                "MWhisperFlamingo",
                "CD435SignalBus",
                .product(name: "AvsrMouthPipeline", package: "d435-avsr-spike"),
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift")
            ]
        )
    ],
    cxxLanguageStandard: .cxx20
)
