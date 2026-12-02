import AVFoundation
import CoreMedia
import CoreVideo
import Foundation
import Metal
import QuartzCore
import UIKit
import simd

protocol CaptureDataReceiver: AnyObject {
    func onNewData(capturedData: CameraCapturedData)
    func onConfigurationError(_ message: String)
}

final class CameraCapturedData {
    var depth: MTLTexture?
    var colorY: MTLTexture?
    var colorCbCr: MTLTexture?
    private var cvColorY: CVMetalTexture?
    private var cvColorCbCr: CVMetalTexture?

    init(
        depth: MTLTexture? = nil,
        colorY: MTLTexture? = nil,
        colorCbCr: MTLTexture? = nil,
        cvColorY: CVMetalTexture? = nil,
        cvColorCbCr: CVMetalTexture? = nil
    ) {
        self.depth = depth
        self.colorY = colorY
        self.colorCbCr = colorCbCr
        self.cvColorY = cvColorY
        self.cvColorCbCr = cvColorCbCr
    }

    func replace(with other: CameraCapturedData) {
        self.depth = other.depth
        self.colorY = other.colorY
        self.colorCbCr = other.colorCbCr
        self.cvColorY = other.cvColorY
        self.cvColorCbCr = other.cvColorCbCr
    }
}

final class CameraController: NSObject {
    weak var delegate: CaptureDataReceiver?

    private let videoQueue = DispatchQueue(label: "com.ilidar.capture", qos: .userInteractive)
    private var textureCache: CVMetalTextureCache?
    private var depthTextureRing: [MTLTexture] = []
    private var depthRingWidth: Int = 0
    private var depthRingHeight: Int = 0
    private var depthRingIndex: Int = 0
    private var lifecycleObservers: [NSObjectProtocol] = []

    #if targetEnvironment(simulator)
    private var simulatorTimer: DispatchSourceTimer?
    private var simulatorPhase: Float = 0
    #else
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
    private let preferredWidthResolution: Int32 = 1920
    private let sessionQueue = DispatchQueue(label: "com.ilidar.session", qos: .userInitiated)
    private var isSessionConfigured = false
    private var depthDataOutput: AVCaptureDepthDataOutput?
    private var videoDataOutput: AVCaptureVideoDataOutput?
    private var outputVideoSync: AVCaptureDataOutputSynchronizer?
    #endif

    private let transport: StreamTransport
    private let encoder = FrameEncoder()

    // Stream configuration (updated atomically via lock)
    private let configLock = NSLock()
    private var _isStreamingEnabled: Bool = true
    private var _targetFPS: Int = 15
    private var _rgbResolution: RGBResolution = .w960
    private var _jpegQuality: Float = 0.45
    private var _isFilteringEnabled: Bool = true
    private var _forceImmediateSend: Bool = true

    private var frameCounter: UInt64 = 0
    private var uiFrameCounter: UInt64 = 0
    private var lastTransmissionTime: TimeInterval = 0

    var isFilteringEnabled: Bool {
        get { configLock.withLock { _isFilteringEnabled } }
        set {
            configLock.withLock { _isFilteringEnabled = newValue }
            #if !targetEnvironment(simulator)
            sessionQueue.async { [weak self] in
                self?.depthDataOutput?.isFilteringEnabled = newValue
            }
            #endif
        }
    }

    func updateStreamConfig(enabled: Bool, targetFPS: Int, rgbResolution: RGBResolution, jpegQuality: Float) {
        let resumed = configLock.withLock { () -> Bool in
            let wasDisabled = !_isStreamingEnabled && enabled
            _isStreamingEnabled = enabled
            _targetFPS = max(1, min(30, targetFPS))
            _rgbResolution = rgbResolution
            _jpegQuality = max(0.1, min(0.95, jpegQuality))
            if wasDisabled {
                _forceImmediateSend = true
            }
            return wasDisabled
        }
        if resumed {
            encoder.requestKeyframe()
        }
    }

    init(transport: StreamTransport) {
        self.transport = transport
        super.init()

        transport.onPeerConnected = { [weak self] in
            guard let self else { return }
            self.configLock.withLock {
                self._forceImmediateSend = true
            }
            self.encoder.requestKeyframe()
        }

        CVMetalTextureCacheCreate(
            kCFAllocatorDefault,
            nil,
            MetalEnvironment.shared.metalDevice,
            nil,
            &textureCache
        )

        #if !targetEnvironment(simulator)
        let activeObs = NotificationCenter.default.addObserver(
            forName: UIApplication.didBecomeActiveNotification,
            object: nil,
            queue: nil
        ) { [weak self] _ in
            self?.resumeSessionIfNeeded()
        }
        let interruptObs = NotificationCenter.default.addObserver(
            forName: AVCaptureSession.interruptionEndedNotification,
            object: captureSession,
            queue: nil
        ) { [weak self] _ in
            self?.resumeSessionIfNeeded()
        }
        lifecycleObservers = [activeObs, interruptObs]
        #endif
    }

    deinit {
        for obs in lifecycleObservers {
            NotificationCenter.default.removeObserver(obs)
        }
    }

    func startStream() {
        #if targetEnvironment(simulator)
        startSimulatorStream()
        #else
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
        #endif
    }

    func stopStream() {
        #if targetEnvironment(simulator)
        videoQueue.async { [weak self] in
            self?.simulatorTimer?.cancel()
            self?.simulatorTimer = nil
        }
        #else
        sessionQueue.async { [weak self] in
            guard let self, self.captureSession.isRunning else { return }
            self.captureSession.stopRunning()
        }
        #endif
    }

    private func uploadDepthRingTexture(rawDepth: Data, width: Int, height: Int) -> MTLTexture? {
        guard width > 0, height > 0 else { return nil }
        if depthTextureRing.count != 3 || depthRingWidth != width || depthRingHeight != height {
            let desc = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .r16Float,
                width: width,
                height: height,
                mipmapped: false
            )
            desc.usage = [.shaderRead]
            desc.storageMode = .shared
            var newRing: [MTLTexture] = []
            for _ in 0..<3 {
                if let tex = MetalEnvironment.shared.metalDevice.makeTexture(descriptor: desc) {
                    newRing.append(tex)
                }
            }
            guard newRing.count == 3 else { return nil }
            depthTextureRing = newRing
            depthRingWidth = width
            depthRingHeight = height
            depthRingIndex = 0
        }

        let texture = depthTextureRing[depthRingIndex]
        depthRingIndex = (depthRingIndex + 1) % 3
        let rowBytes = width * MemoryLayout<UInt16>.size
        rawDepth.withUnsafeBytes { ptr in
            guard let base = ptr.baseAddress else { return }
            texture.replace(
                region: MTLRegionMake2D(0, 0, width, height),
                mipmapLevel: 0,
                withBytes: base,
                bytesPerRow: rowBytes
            )
        }
        return texture
    }

    fileprivate func processCapturedPair(
        colorBuffer: CVPixelBuffer,
        depthBuffer: CVPixelBuffer,
        intrinsics: matrix_float3x3,
        referenceDimensions: CGSize,
        timestampNs: UInt64
    ) {
        let depthWidth = CVPixelBufferGetWidth(depthBuffer)
        let depthHeight = CVPixelBufferGetHeight(depthBuffer)
        guard let rawDepth = FrameEncoder.extractFloat16Depth(from: depthBuffer) else { return }

        if let cache = textureCache {
            uiFrameCounter &+= 1
            if uiFrameCounter % 30 == 0 {
                CVMetalTextureCacheFlush(cache, 0)
            }
            if let depthTex = uploadDepthRingTexture(rawDepth: rawDepth, width: depthWidth, height: depthHeight),
               let yPair = colorBuffer.metalTexturePair(withFormat: .r8Unorm, planeIndex: 0, addToCache: cache),
               let uvPair = colorBuffer.metalTexturePair(withFormat: .rg8Unorm, planeIndex: 1, addToCache: cache) {
                let captured = CameraCapturedData(
                    depth: depthTex,
                    colorY: yPair.texture,
                    colorCbCr: uvPair.texture,
                    cvColorY: yPair.cvTexture,
                    cvColorCbCr: uvPair.cvTexture
                )
                delegate?.onNewData(capturedData: captured)
            }
        }

        let (streamingEnabled, fps, rgbRes, quality, smoothed, forceImmediate) = configLock.withLock {
            let immediate = _forceImmediateSend
            _forceImmediateSend = false
            return (_isStreamingEnabled, _targetFPS, _rgbResolution, _jpegQuality, _isFilteringEnabled, immediate)
        }
        guard streamingEnabled else { return }

        let now = CACurrentMediaTime()
        if !forceImmediate && fps < 30 {
            let minInterval = (1.0 / Double(fps)) * 0.92
            guard now - lastTransmissionTime >= minInterval else { return }
        }

        guard let slotGeneration = transport.tryAcquireSendSlot() else { return }
        lastTransmissionTime = now
        frameCounter &+= 1
        let currentFrameID = frameCounter
        let transportRef = transport

        encoder.encodeAsync(
            frameID: currentFrameID,
            timestampNs: timestampNs,
            colorBuffer: colorBuffer,
            rawDepth: rawDepth,
            depthWidth: depthWidth,
            depthHeight: depthHeight,
            intrinsics: intrinsics,
            referenceDimensions: referenceDimensions,
            rgbResolution: rgbRes,
            quality: quality,
            depthSmoothed: smoothed,
            isStillValid: { transportRef.isGenerationActive(slotGeneration) }
        ) { packet in
            if let packet {
                transportRef.sendEncodedPacket(packet, for: slotGeneration)
            } else {
                transportRef.releaseSendSlot(for: slotGeneration)
            }
        }
    }
}

#if !targetEnvironment(simulator)
extension CameraController: AVCaptureDataOutputSynchronizerDelegate {
    fileprivate func resumeSessionIfNeeded() {
        sessionQueue.async { [weak self] in
            guard let self, self.isSessionConfigured, !self.captureSession.isRunning else { return }
            self.captureSession.startRunning()
        }
    }

    fileprivate func configureAndStartOnSessionQueue() {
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

    fileprivate func reportError(_ error: Error) {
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

        let matchingFormats = device.formats.filter { candidate in
            candidate.formatDescription.dimensions.width == preferredWidthResolution &&
            candidate.formatDescription.mediaSubType.rawValue == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange &&
            !candidate.supportedDepthDataFormats.isEmpty
        }
        guard let format = (matchingFormats.last { !$0.isVideoBinned } ?? matchingFormats.last),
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
        videoOut.videoSettings = [
            kCVPixelBufferPixelFormatTypeKey as String: Int(kCVPixelFormatType_420YpCbCr8BiPlanarFullRange)
        ]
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

    func dataOutputSynchronizer(
        _ synchronizer: AVCaptureDataOutputSynchronizer,
        didOutput synchronizedDataCollection: AVCaptureSynchronizedDataCollection
    ) {
        guard let depthOut = depthDataOutput,
              let videoOut = videoDataOutput,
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

        let ptsSeconds = CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(syncedVideo.sampleBuffer))
        let timestampNs: UInt64 = (ptsSeconds.isFinite && ptsSeconds > 0)
            ? UInt64(ptsSeconds * 1_000_000_000.0)
            : DispatchTime.now().uptimeNanoseconds

        processCapturedPair(
            colorBuffer: colorBuffer,
            depthBuffer: depthData.depthDataMap,
            intrinsics: calibration.intrinsicMatrix,
            referenceDimensions: calibration.intrinsicMatrixReferenceDimensions,
            timestampNs: timestampNs
        )
    }
}
#else
extension CameraController {
    fileprivate func startSimulatorStream() {
        videoQueue.async { [weak self] in
            guard let self, self.simulatorTimer == nil else { return }
            let timer = DispatchSource.makeTimerSource(queue: self.videoQueue)
            timer.schedule(deadline: .now(), repeating: .milliseconds(33))
            timer.setEventHandler { [weak self] in
                self?.emitSyntheticFrame()
            }
            self.simulatorTimer = timer
            timer.resume()
        }
    }

    private func emitSyntheticFrame() {
        let rgbW = 640
        let rgbH = 480
        let depthW = 320
        let depthH = 240
        let attrs: [CFString: Any] = [kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary]

        var colorBuf: CVPixelBuffer?
        var depthBuf: CVPixelBuffer?
        guard CVPixelBufferCreate(
            kCFAllocatorDefault, rgbW, rgbH,
            kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
            attrs as CFDictionary, &colorBuf
        ) == kCVReturnSuccess,
        CVPixelBufferCreate(
            kCFAllocatorDefault, depthW, depthH,
            kCVPixelFormatType_DepthFloat16,
            attrs as CFDictionary, &depthBuf
        ) == kCVReturnSuccess,
        let colorBuffer = colorBuf,
        let depthBuffer = depthBuf else {
            return
        }

        simulatorPhase += 0.08
        let phase = simulatorPhase

        CVPixelBufferLockBaseAddress(colorBuffer, [])
        if let yBase = CVPixelBufferGetBaseAddressOfPlane(colorBuffer, 0)?.assumingMemoryBound(to: UInt8.self),
           let uvBase = CVPixelBufferGetBaseAddressOfPlane(colorBuffer, 1)?.assumingMemoryBound(to: UInt8.self) {
            let yBpr = CVPixelBufferGetBytesPerRowOfPlane(colorBuffer, 0)
            let uvBpr = CVPixelBufferGetBytesPerRowOfPlane(colorBuffer, 1)
            let shift = Int(sinf(phase) * 40.0 + 40.0)
            for y in 0..<rgbH {
                let row = yBase.advanced(by: y * yBpr)
                for x in 0..<rgbW {
                    row[x] = UInt8(clamping: 40 + ((x + shift) * 180) / rgbW)
                }
            }
            for y in 0..<(rgbH / 2) {
                let row = uvBase.advanced(by: y * uvBpr)
                for x in 0..<(rgbW / 2) {
                    row[x * 2] = UInt8(clamping: 96 + (y * 96) / (rgbH / 2))
                    row[x * 2 + 1] = UInt8(clamping: 160 - (x * 96) / (rgbW / 2))
                }
            }
        }
        CVPixelBufferUnlockBaseAddress(colorBuffer, [])

        CVPixelBufferLockBaseAddress(depthBuffer, [])
        if let dBase = CVPixelBufferGetBaseAddress(depthBuffer) {
            let dBpr = CVPixelBufferGetBytesPerRow(depthBuffer)
            for y in 0..<depthH {
                let row = dBase.advanced(by: y * dBpr).assumingMemoryBound(to: UInt16.self)
                let ny = (Float(y) / Float(depthH)) * 2.0 - 1.0
                for x in 0..<depthW {
                    let nx = (Float(x) / Float(depthW)) * 2.0 - 1.0
                    let r2 = nx * nx + ny * ny
                    let wave = 0.35 * cosf(r2 * 5.0 - phase * 1.5)
                    let meters = max(0.4, 1.8 + 0.9 * r2 + wave)
                    row[x] = Self.float32ToFloat16Bits(meters)
                }
            }
        }
        CVPixelBufferUnlockBaseAddress(depthBuffer, [])

        let intrinsics = matrix_float3x3(
            SIMD3<Float>(480.0, 0, 0),
            SIMD3<Float>(0, 480.0, 0),
            SIMD3<Float>(320.0, 240.0, 1.0)
        )
        processCapturedPair(
            colorBuffer: colorBuffer,
            depthBuffer: depthBuffer,
            intrinsics: intrinsics,
            referenceDimensions: CGSize(width: rgbW, height: rgbH),
            timestampNs: DispatchTime.now().uptimeNanoseconds
        )
    }

    private static func float32ToFloat16Bits(_ value: Float) -> UInt16 {
        let bits = value.bitPattern
        let sign = UInt16((bits >> 16) & 0x8000)
        let exp = Int((bits >> 23) & 0xFF) - 127 + 15
        let mantissa = bits & 0x007F_FFFF
        if exp <= 0 { return sign }
        if exp >= 31 { return sign | 0x7C00 }
        return sign | (UInt16(exp) << 10) | UInt16(mantissa >> 13)
    }
}
#endif
