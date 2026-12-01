import AVFoundation
import Combine
import Foundation
import SwiftUI

final class CameraManager: ObservableObject, CaptureDataReceiver {
    let capturedData = CameraCapturedData()
    let transport = StreamTransport()
    let controller: CameraController

    @Published var dataAvailable = false
    @Published var errorMessage: String?

    @Published var isFilteringDepth: Bool {
        didSet {
            UserDefaults.standard.set(isFilteringDepth, forKey: Keys.filtering)
            controller.isFilteringEnabled = isFilteringDepth
            syncStreamConfig()
        }
    }

    @Published var isStreamingEnabled: Bool {
        didSet {
            UserDefaults.standard.set(isStreamingEnabled, forKey: Keys.streaming)
            syncStreamConfig()
        }
    }

    @Published var targetFPS: Int {
        didSet {
            UserDefaults.standard.set(targetFPS, forKey: Keys.fps)
            syncStreamConfig()
        }
    }

    @Published var jpegQuality: Float {
        didSet {
            UserDefaults.standard.set(jpegQuality, forKey: Keys.jpegQuality)
            syncStreamConfig()
        }
    }

    @Published var useLZ4Compression: Bool {
        didSet {
            UserDefaults.standard.set(useLZ4Compression, forKey: Keys.lz4)
            syncStreamConfig()
        }
    }

    private enum Keys {
        static let filtering = "ilidar.depthFiltering"
        static let streaming = "ilidar.streamingEnabled"
        static let fps = "ilidar.targetFPS"
        static let jpegQuality = "ilidar.jpegQuality"
        static let lz4 = "ilidar.useLZ4"
    }

    init() {
        let defaults = UserDefaults.standard
        let savedFiltering = defaults.object(forKey: Keys.filtering) as? Bool ?? true
        let savedStreaming = defaults.object(forKey: Keys.streaming) as? Bool ?? true
        let savedFPS = defaults.object(forKey: Keys.fps) as? Int ?? 15
        let savedQuality = defaults.object(forKey: Keys.jpegQuality) as? Float ?? 0.5
        let savedLZ4 = defaults.object(forKey: Keys.lz4) as? Bool ?? true

        self.isFilteringDepth = savedFiltering
        self.isStreamingEnabled = savedStreaming
        self.targetFPS = max(1, min(30, savedFPS))
        self.jpegQuality = max(0.2, min(0.9, savedQuality))
        self.useLZ4Compression = savedLZ4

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
            jpegQuality: jpegQuality,
            useLZ4: useLZ4Compression
        )
    }

    func onConfigurationError(_ message: String) {
        errorMessage = message
    }

    func onNewData(capturedData: CameraCapturedData) {
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            self.capturedData.depth = capturedData.depth
            self.capturedData.colorY = capturedData.colorY
            self.capturedData.colorCbCr = capturedData.colorCbCr
            self.capturedData.cameraIntrinsics = capturedData.cameraIntrinsics
            self.capturedData.cameraReferenceDimensions = capturedData.cameraReferenceDimensions
            if !self.dataAvailable {
                self.dataAvailable = true
            }
        }
    }
}
