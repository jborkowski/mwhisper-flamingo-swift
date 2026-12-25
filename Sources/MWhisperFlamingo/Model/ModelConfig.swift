public struct WhisperFlamingoConfig: Sendable {
    public static let small = WhisperFlamingoConfig()

    public let nMels: Int
    public let nAudioCtx: Int
    public let nAudioState: Int
    public let nAudioHead: Int
    public let nAudioLayer: Int
    public let nVocab: Int
    public let nTextCtx: Int
    public let nTextState: Int
    public let nTextHead: Int
    public let nTextLayer: Int
    public let nVideoState: Int
    public let nVideoHead: Int
    public let nVideoLayer: Int
    public let layerNormFirst: Bool

    public init(
        nMels: Int = 80,
        nAudioCtx: Int = 1500,
        nAudioState: Int = 768,
        nAudioHead: Int = 12,
        nAudioLayer: Int = 12,
        nVocab: Int = 51865,
        nTextCtx: Int = 448,
        nTextState: Int = 768,
        nTextHead: Int = 12,
        nTextLayer: Int = 12,
        nVideoState: Int = 1024,
        nVideoHead: Int = 16,
        nVideoLayer: Int = 24,
        layerNormFirst: Bool = true
    ) {
        precondition(nAudioHead > 0 && nAudioState % nAudioHead == 0)
        precondition(nTextHead > 0 && nTextState % nTextHead == 0)
        precondition(nVideoHead > 0 && nVideoState % nVideoHead == 0)
        precondition(nVideoState % 16 == 0)
        self.nMels = nMels
        self.nAudioCtx = nAudioCtx
        self.nAudioState = nAudioState
        self.nAudioHead = nAudioHead
        self.nAudioLayer = nAudioLayer
        self.nVocab = nVocab
        self.nTextCtx = nTextCtx
        self.nTextState = nTextState
        self.nTextHead = nTextHead
        self.nTextLayer = nTextLayer
        self.nVideoState = nVideoState
        self.nVideoHead = nVideoHead
        self.nVideoLayer = nVideoLayer
        self.layerNormFirst = layerNormFirst
    }
}
