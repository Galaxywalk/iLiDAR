import Combine
import Foundation

final class CameraManager: ObservableObject, CaptureDataReceiver {
    let capturedData = CameraCapturedData()
    let transport = StreamTransport()
    let controller: CameraController

    @Published var dataAvailable = false
    @Published var errorMessage: String?

    @Published var isFilteringDepth: Bool {
        didSet {
            guard isFilteringDepth != oldValue else { return }
            UserDefaults.standard.set(isFilteringDepth, forKey: Keys.filtering)
            controller.isFilteringEnabled = isFilteringDepth
            syncStreamConfig()
        }
    }

    @Published var isStreamingEnabled: Bool {
        didSet {
            guard isStreamingEnabled != oldValue else { return }
            UserDefaults.standard.set(isStreamingEnabled, forKey: Keys.streaming)
            syncStreamConfig()
        }
    }

    @Published var targetFPS: Int {
        didSet {
            guard targetFPS != oldValue else { return }
            UserDefaults.standard.set(targetFPS, forKey: Keys.fps)
            syncStreamConfig()
        }
    }

    @Published var rgbResolution: RGBResolution {
        didSet {
            guard rgbResolution != oldValue else { return }
            UserDefaults.standard.set(rgbResolution.rawValue, forKey: Keys.rgbWidth)
            syncStreamConfig()
        }
    }

    @Published var jpegQuality: Float {
        didSet {
            guard abs(jpegQuality - oldValue) > 0.001 else { return }
            UserDefaults.standard.set(jpegQuality, forKey: Keys.jpegQuality)
            syncStreamConfig()
        }
    }

    private enum Keys {
        static let filtering = "ilidar.depthFiltering"
        static let streaming = "ilidar.streamingEnabled"
        static let fps = "ilidar.targetFPS"
        static let rgbWidth = "ilidar.rgbWidth"
        static let jpegQuality = "ilidar.jpegQuality"
    }

    init() {
        let defaults = UserDefaults.standard
        let savedFiltering = defaults.object(forKey: Keys.filtering) as? Bool ?? true
        let savedStreaming = defaults.object(forKey: Keys.streaming) as? Bool ?? true
        let savedFPS = defaults.object(forKey: Keys.fps) as? Int ?? 15
        let savedRGB = (defaults.object(forKey: Keys.rgbWidth) as? Int)
            .flatMap(RGBResolution.init(rawValue:)) ?? .w960
        let savedQuality = defaults.object(forKey: Keys.jpegQuality) as? Float ?? 0.45

        self.isFilteringDepth = savedFiltering
        self.isStreamingEnabled = savedStreaming
        self.targetFPS = max(1, min(30, savedFPS))
        self.rgbResolution = savedRGB
        self.jpegQuality = max(0.2, min(0.9, savedQuality))

        self.controller = CameraController(transport: transport)

        controller.isFilteringEnabled = savedFiltering
        syncStreamConfig()
        controller.delegate = self
        controller.startStream()
    }

    private func syncStreamConfig() {
        controller.updateStreamConfig(
            enabled: isStreamingEnabled,
            targetFPS: targetFPS,
            rgbResolution: rgbResolution,
            jpegQuality: jpegQuality
        )
    }

    private let uiMailboxLock = NSLock()
    private var pendingCapturedData: CameraCapturedData?
    private var uiUpdateScheduled = false

    func onConfigurationError(_ message: String) {
        errorMessage = message
    }

    func onNewData(capturedData: CameraCapturedData) {
        let shouldSchedule = uiMailboxLock.withLock { () -> Bool in
            pendingCapturedData = capturedData
            guard !uiUpdateScheduled else { return false }
            uiUpdateScheduled = true
            return true
        }
        guard shouldSchedule else { return }

        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            let latest = self.uiMailboxLock.withLock { () -> CameraCapturedData? in
                let item = self.pendingCapturedData
                self.pendingCapturedData = nil
                self.uiUpdateScheduled = false
                return item
            }
            guard let latest else { return }
            self.capturedData.replace(with: latest)
            if !self.dataAvailable {
                self.dataAvailable = true
            }
        }
    }
}
