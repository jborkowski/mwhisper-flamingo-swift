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
        ),
    ],
    dependencies: [
        .package(
            url: "https://github.com/ml-explore/mlx-swift.git",
            exact: "0.33.1"
        ),
        .package(
            url: "https://github.com/jborkowski/d435-avsr-spike.git",
            branch: "main"
        ),
    ],
    targets: [
        .target(
            name: "MWhisperFlamingo",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "AvsrMouthPipeline", package: "d435-avsr-spike"),
            ],
            resources: [
                .copy("Resources/multilingual.tiktoken")
            ],
            swiftSettings: [
                .swiftLanguageMode(.v5)
            ]
        ),
        .executableTarget(
            name: "mwhisper",
            dependencies: [
                "MWhisperFlamingo",
                .product(name: "MLX", package: "mlx-swift"),
            ],
            swiftSettings: [
                .swiftLanguageMode(.v5)
            ]
        ),
        .testTarget(
            name: "MWhisperFlamingoTests",
            dependencies: [
                "MWhisperFlamingo",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
            ],
            swiftSettings: [
                .swiftLanguageMode(.v5)
            ]
        ),
    ]
)
