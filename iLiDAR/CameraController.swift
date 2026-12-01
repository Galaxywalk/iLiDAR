import AVFoundation
import CoreMedia
import Foundation
import Metal
import QuartzCore
import simd

protocol CaptureDataReceiver: AnyObject {
    func onNewData(capturedData: CameraCapturedData)
    func onConfigurationError(_ message: String)
}

final class CameraCapturedData {
    var depth: MTLTexture?
    var colorY: MTLTexture?
    var colorCbCr: MTLTexture?
    var cameraIntrinsics: matrix_float3x3
    var cameraReferenceDimensions: CGSize

    init(
        depth: MTLTexture? = nil,
        colorY: MTLTexture? = nil,
        colorCbCr: MTLTexture? = nil,
        cameraIntrinsics: matrix_float3x3 = matrix_float3x3(),
        cameraReferenceDimensions: CGSize = .zero
    ) {
        self.depth = depth
        self.colorY = colorY
        self.colorCbCr = colorCbCr
        self.cameraIntrinsics = cameraIntrinsics
        self.cameraReferenceDimensions = cameraReferenceDimensions
    }
}

final class CameraController: NSObject {
    enum ConfigurationError: LocalizedError {
        case cameraPermissionDenied
        case lidarDeviceUnavailable
        case requiredFormatUnavailable

        var errorDescription: String? {
            switch self {
            case .cameraPermissionDenied:
                return "Camera access is denied. Enable Camera access in Settings > iLiDAR."
            case .lidarDeviceUnavailable:
                return "LiDAR rear camera is unavailable on this device (requires iPhone Pro / iPad Pro)."
            case .requiredFormatUnavailable:
                return "Required 1920x1440 RGB + Float16 LiDAR depth format is unavailable."
            }
        }
    }

    let captureSession = AVCaptureSession()
    weak var delegate: CaptureDataReceiver?

    private let preferredWidthResolution: Int32 = 1920
    private let videoQueue = DispatchQueue(label: "com.ilidar.capture", qos: .userInteractive)
    private let sessionQueue = DispatchQueue(label: "com.ilidar.session", qos: .userInitiated)

    private var isSessionConfigured = false
    private var depthDataOutput: AVCaptureDepthDataOutput?
    private var videoDataOutput: AVCaptureVideoDataOutput?
    private var outputVideoSync: AVCaptureDataOutputSynchronizer?
    private var textureCache: CVMetalTextureCache?

    private let transport: StreamTransport
    private let encoder = FrameEncoder()

    // Stream configuration (updated atomically via lock)
    private let configLock = NSLock()
    private var _isStreamingEnabled: Bool = true
    private var _targetFPS: Int = 15
    private var _jpegQuality: Float = 0.5
    private var _useLZ4: Bool = true
    private var _isFilteringEnabled: Bool = true

    private var frameCounter: UInt64 = 0
    private var lastTransmissionTime: TimeInterval = 0

    var isFilteringEnabled: Bool {
        get { configLock.withLock { _isFilteringEnabled } }
        set {
            configLock.withLock { _isFilteringEnabled = newValue }
            sessionQueue.async { [weak self] in
                self?.depthDataOutput?.isFilteringEnabled = newValue
            }
        }
    }

    func updateStreamConfig(enabled: Bool, targetFPS: Int, jpegQuality: Float, useLZ4: Bool) {
        configLock.withLock {
            _isStreamingEnabled = enabled
            _targetFPS = max(1, min(30, targetFPS))
            _jpegQuality = max(0.1, min(0.95, jpegQuality))
            _useLZ4 = useLZ4
        }
    }

    init(transport: StreamTransport) {
        self.transport = transport
        super.init()

        CVMetalTextureCacheCreate(
            kCFAllocatorDefault,
            nil,
            MetalEnvironment.shared.metalDevice,
            nil,
            &textureCache
        )
    }

    func startStream() {
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            configureAndStartOnSessionQueue()
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
                guard let self else { return }
                if granted {
                    self.configureAndStartOnSessionQueue()
                } else {
                    self.reportError(ConfigurationError.cameraPermissionDenied)
                }
            }
        case .denied, .restricted:
            reportError(ConfigurationError.cameraPermissionDenied)
        @unknown default:
            reportError(ConfigurationError.cameraPermissionDenied)
        }
    }

    func stopStream() {
        sessionQueue.async { [weak self] in
            guard let self, self.captureSession.isRunning else { return }
            self.captureSession.stopRunning()
        }
    }

    private func configureAndStartOnSessionQueue() {
        sessionQueue.async { [weak self] in
            guard let self else { return }
            if !self.isSessionConfigured {
                do {
                    try self.setupSession()
                    self.isSessionConfigured = true
                } catch {
                    self.reportError(error)
                    return
                }
            }
            if !self.captureSession.isRunning {
                self.captureSession.startRunning()
            }
        }
    }

    private func reportError(_ error: Error) {
        let message = error.localizedDescription
        DispatchQueue.main.async { [weak self] in
            self?.delegate?.onConfigurationError(message)
        }
    }

    private func setupSession() throws {
        captureSession.sessionPreset = .inputPriority
        captureSession.beginConfiguration()
        defer { captureSession.commitConfiguration() }

        guard let device = AVCaptureDevice.default(.builtInLiDARDepthCamera, for: .video, position: .back) else {
            throw ConfigurationError.lidarDeviceUnavailable
        }

        guard let format = (device.formats.last { candidate in
            candidate.formatDescription.dimensions.width == preferredWidthResolution &&
            candidate.formatDescription.mediaSubType.rawValue == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange &&
            !candidate.isVideoBinned &&
            !candidate.supportedDepthDataFormats.isEmpty
        }),
        let depthFormat = (format.supportedDepthDataFormats.last { candidate in
            candidate.formatDescription.mediaSubType.rawValue == kCVPixelFormatType_DepthFloat16
        }) else {
            throw ConfigurationError.requiredFormatUnavailable
        }

        try device.lockForConfiguration()
        device.activeFormat = format
        device.activeDepthDataFormat = depthFormat
        device.unlockForConfiguration()

        let deviceInput = try AVCaptureDeviceInput(device: device)
        guard captureSession.canAddInput(deviceInput) else {
            throw ConfigurationError.requiredFormatUnavailable
        }
        captureSession.addInput(deviceInput)

        let videoOut = AVCaptureVideoDataOutput()
        videoOut.alwaysDiscardsLateVideoFrames = true
        guard captureSession.canAddOutput(videoOut) else {
            throw ConfigurationError.requiredFormatUnavailable
        }
        captureSession.addOutput(videoOut)
        self.videoDataOutput = videoOut

        let depthOut = AVCaptureDepthDataOutput()
        depthOut.alwaysDiscardsLateDepthData = true
        depthOut.isFilteringEnabled = isFilteringEnabled
        guard captureSession.canAddOutput(depthOut) else {
            throw ConfigurationError.requiredFormatUnavailable
        }
        captureSession.addOutput(depthOut)
        self.depthDataOutput = depthOut

        let sync = AVCaptureDataOutputSynchronizer(dataOutputs: [depthOut, videoOut])
        sync.setDelegate(self, queue: videoQueue)
        self.outputVideoSync = sync

        if let connection = videoOut.connection(with: .video),
           connection.isCameraIntrinsicMatrixDeliverySupported {
            connection.isCameraIntrinsicMatrixDeliveryEnabled = true
        }
    }
}

extension CameraController: AVCaptureDataOutputSynchronizerDelegate {
    func dataOutputSynchronizer(
        _ synchronizer: AVCaptureDataOutputSynchronizer,
        didOutput synchronizedDataCollection: AVCaptureSynchronizedDataCollection
    ) {
        guard let depthOut = depthDataOutput,
              let videoOut = videoDataOutput,
              let cache = textureCache,
              let syncedDepth = synchronizedDataCollection.synchronizedData(for: depthOut) as? AVCaptureSynchronizedDepthData,
              !syncedDepth.depthDataWasDropped,
              let syncedVideo = synchronizedDataCollection.synchronizedData(for: videoOut) as? AVCaptureSynchronizedSampleBufferData,
              !syncedVideo.sampleBufferWasDropped,
              let colorBuffer = syncedVideo.sampleBuffer.imageBuffer,
              let calibration = syncedDepth.depthData.cameraCalibrationData else {
            return
        }

        let depthData = CVPixelBufferGetPixelFormatType(syncedDepth.depthData.depthDataMap) == kCVPixelFormatType_DepthFloat16
            ? syncedDepth.depthData
            : syncedDepth.depthData.converting(toDepthDataType: kCVPixelFormatType_DepthFloat16)
        let depthBuffer = depthData.depthDataMap

        let captured = CameraCapturedData(
            depth: depthBuffer.texture(withFormat: .r16Float, planeIndex: 0, addToCache: cache),
            colorY: colorBuffer.texture(withFormat: .r8Unorm, planeIndex: 0, addToCache: cache),
            colorCbCr: colorBuffer.texture(withFormat: .rg8Unorm, planeIndex: 1, addToCache: cache),
            cameraIntrinsics: calibration.intrinsicMatrix,
            cameraReferenceDimensions: calibration.intrinsicMatrixReferenceDimensions
        )
        delegate?.onNewData(capturedData: captured)

        let (streamingEnabled, fps, jpegQuality, useLZ4, smoothed) = configLock.withLock {
            (_isStreamingEnabled, _targetFPS, _jpegQuality, _useLZ4, _isFilteringEnabled)
        }
        guard streamingEnabled else { return }

        let now = CACurrentMediaTime()
        if fps < 30 {
            let minInterval = (1.0 / Double(fps)) * 0.92
            guard now - lastTransmissionTime >= minInterval else { return }
        }

        guard transport.tryAcquireSendSlot() else { return }
        lastTransmissionTime = now
        frameCounter &+= 1
        let currentFrameID = frameCounter

        let ptsSeconds = CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(syncedVideo.sampleBuffer))
        let timestampNs: UInt64 = (ptsSeconds.isFinite && ptsSeconds > 0)
            ? UInt64(ptsSeconds * 1_000_000_000.0)
            : DispatchTime.now().uptimeNanoseconds

        encoder.encodeAsync(
            frameID: currentFrameID,
            timestampNs: timestampNs,
            colorBuffer: colorBuffer,
            depthBuffer: depthBuffer,
            intrinsics: calibration.intrinsicMatrix,
            referenceDimensions: calibration.intrinsicMatrixReferenceDimensions,
            jpegQuality: jpegQuality,
            useLZ4: useLZ4,
            depthSmoothed: smoothed
        ) { [weak self] packet in
            guard let self else { return }
            if let packet {
                self.transport.sendEncodedPacket(packet)
            } else {
                self.transport.releaseSendSlot()
            }
        }
    }
}
