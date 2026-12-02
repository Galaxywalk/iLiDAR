import CoreGraphics
import CoreImage
import CoreMedia
import CoreVideo
import Foundation
import ImageIO
import Metal
import UIKit
import VideoToolbox
import simd

enum RGBResolution: Int, CaseIterable, Identifiable {
    case w640 = 640
    case w960 = 960
    case w1920 = 1920

    var id: Int { rawValue }

    var label: String {
        switch self {
        case .w640: return "640×480"
        case .w960: return "960×720"
        case .w1920: return "1920×1440"
        }
    }
}

/// Guarantees that `StreamTransport` send-slot completion is invoked exactly once on every code path.
private final class CompletionGate {
    private let lock = NSLock()
    private var handler: ((Data?) -> Void)?

    init(_ handler: @escaping (Data?) -> Void) {
        self.handler = handler
    }

    func complete(_ data: Data?) {
        let cb: ((Data?) -> Void)? = lock.withLock {
            let current = handler
            handler = nil
            return current
        }
        cb?(data)
    }

    deinit {
        handler?(nil)
    }
}

final class FrameEncoder {
    private let encodeQueue = DispatchQueue(label: "com.ilidar.frame-encoder", qos: .userInitiated)
    private let packetQueue = DispatchQueue(label: "com.ilidar.frame-packetizer", qos: .userInitiated)
    private let ciContext: CIContext
    private let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()

    private let keyframeLock = NSLock()
    private var pendingForceKeyframe = true

    private var vtSession: VTCompressionSession?
    private var transferSession: VTPixelTransferSession?
    private var pixelBufferPool: CVPixelBufferPool?
    private var vtWidth: Int = 0
    private var vtHeight: Int = 0
    private var lastAppliedBitrate: Int = 0
    private var lastBitrateUpdateTime: TimeInterval = 0
    private var lastPTSNs: Int64 = 0
    private var hevcUnavailable = false
    private var resignObserver: NSObjectProtocol?

    init(metalDevice: MTLDevice = MetalEnvironment.shared.metalDevice) {
        self.ciContext = CIContext(
            mtlDevice: metalDevice,
            options: [
                .useSoftwareRenderer: false,
                .cacheIntermediates: false
            ]
        )

        self.resignObserver = NotificationCenter.default.addObserver(
            forName: UIApplication.willResignActiveNotification,
            object: nil,
            queue: nil
        ) { [weak self] _ in
            guard let self else { return }
            self.encodeQueue.async {
                self.teardownHEVCSession()
                self.requestKeyframe()
            }
        }
    }

    deinit {
        if let resignObserver {
            NotificationCenter.default.removeObserver(resignObserver)
        }
        if let vtSession {
            VTCompressionSessionInvalidate(vtSession)
        }
        if let transferSession {
            VTPixelTransferSessionInvalidate(transferSession)
        }
    }

    func requestKeyframe() {
        keyframeLock.withLock {
            pendingForceKeyframe = true
        }
    }

    func encodeAsync(
        frameID: UInt64,
        timestampNs: UInt64,
        colorBuffer: CVPixelBuffer,
        depthBuffer: CVPixelBuffer,
        intrinsics: matrix_float3x3,
        referenceDimensions: CGSize,
        rgbResolution: RGBResolution,
        targetFPS: Int,
        quality: Float,
        depthSmoothed: Bool,
        isStillValid: @escaping () -> Bool,
        completion: @escaping (Data?) -> Void
    ) {
        let gate = CompletionGate(completion)

        encodeQueue.async { [weak self] in
            guard let self, isStillValid() else {
                gate.complete(nil)
                return
            }

            let srcWidth = CVPixelBufferGetWidth(colorBuffer)
            let srcHeight = CVPixelBufferGetHeight(colorBuffer)
            let rgbWidth = min(srcWidth, rgbResolution.rawValue)
            let rawHeight = Int((Double(srcHeight) * Double(rgbWidth) / Double(max(srcWidth, 1))).rounded())
            let rgbHeight = (rgbWidth == srcWidth) ? srcHeight : max(2, rawHeight & ~1)

            let depthWidth = CVPixelBufferGetWidth(depthBuffer)
            let depthHeight = CVPixelBufferGetHeight(depthBuffer)

            guard let rawDepth = Self.extractFloat16Depth(from: depthBuffer) else {
                gate.complete(nil)
                return
            }

            let kRGB = Self.scaledIntrinsics(
                intrinsics,
                from: referenceDimensions,
                targetWidth: rgbWidth,
                targetHeight: rgbHeight
            )
            let kDepth = Self.scaledIntrinsics(
                intrinsics,
                from: referenceDimensions,
                targetWidth: depthWidth,
                targetHeight: depthHeight
            )

            if self.submitHEVCFrame(
                colorBuffer: colorBuffer,
                srcWidth: srcWidth,
                srcHeight: srcHeight,
                dstWidth: rgbWidth,
                dstHeight: rgbHeight,
                frameID: frameID,
                timestampNs: timestampNs,
                depthWidth: depthWidth,
                depthHeight: depthHeight,
                kRGB: kRGB,
                kDepth: kDepth,
                rawDepth: rawDepth,
                targetFPS: targetFPS,
                quality: quality,
                depthSmoothed: depthSmoothed,
                isStillValid: isStillValid,
                gate: gate
            ) {
                return
            }

            // Automatic JPEG fallback when HEVC encoder is unavailable (e.g., older Simulator)
            guard let jpeg = self.encodeJPEG(
                from: colorBuffer,
                srcWidth: srcWidth,
                srcHeight: srcHeight,
                dstWidth: rgbWidth,
                dstHeight: rgbHeight,
                quality: quality
            ) else {
                gate.complete(nil)
                return
            }

            self.packetQueue.async {
                guard isStillValid() else {
                    gate.complete(nil)
                    return
                }
                let packet = StreamProtocol.encodeRGBDFrame(
                    frameID: frameID,
                    timestampNs: timestampNs,
                    rgbWidth: UInt16(rgbWidth),
                    rgbHeight: UInt16(rgbHeight),
                    depthWidth: UInt16(depthWidth),
                    depthHeight: UInt16(depthHeight),
                    kRGB: kRGB,
                    kDepth: kDepth,
                    rgbData: jpeg,
                    rgbIsHEVC: false,
                    rgbIsKeyframe: true,
                    rawDepthData: rawDepth,
                    depthSmoothed: depthSmoothed
                )
                gate.complete(packet)
            }
        }
    }

    // MARK: - Non-Blocking Low-Latency Hardware VideoToolbox HEVC

    private func submitHEVCFrame(
        colorBuffer: CVPixelBuffer,
        srcWidth: Int,
        srcHeight: Int,
        dstWidth: Int,
        dstHeight: Int,
        frameID: UInt64,
        timestampNs: UInt64,
        depthWidth: Int,
        depthHeight: Int,
        kRGB: SIMD4<Float>,
        kDepth: SIMD4<Float>,
        rawDepth: Data,
        targetFPS: Int,
        quality: Float,
        depthSmoothed: Bool,
        isStillValid: @escaping () -> Bool,
        gate: CompletionGate
    ) -> Bool {
        guard !hevcUnavailable else { return false }
        guard let session = ensureHEVCSession(
            width: dstWidth,
            height: dstHeight,
            targetFPS: targetFPS,
            quality: quality
        ) else {
            hevcUnavailable = true
            return false
        }

        // Copy/scale into encoder's own exact-size pixel buffer pool so AVCaptureSession's
        // finite IOSurface camera pool is released in < 0.3 ms and never starves.
        let encoderInput: CVPixelBuffer
        if let pooled = copyOrScaleToPoolBuffer(colorBuffer, width: dstWidth, height: dstHeight) {
            encoderInput = pooled
        } else if srcWidth == dstWidth && srcHeight == dstHeight {
            encoderInput = colorBuffer
        } else {
            return false
        }

        let forceKeyframe = keyframeLock.withLock { () -> Bool in
            let force = pendingForceKeyframe
            pendingForceKeyframe = false
            return force
        }

        let rawPts = Int64(min(timestampNs, UInt64(Int64.max - 2_000_000)))
        let monotonicNs = max(rawPts, lastPTSNs + 1_000_000)
        lastPTSNs = monotonicNs
        let pts = CMTime(value: monotonicNs, timescale: 1_000_000_000)
        let duration = CMTime(value: 1, timescale: Int32(max(1, min(30, targetFPS))))

        var frameProps: CFDictionary?
        if forceKeyframe {
            frameProps = [kVTEncodeFrameOptionKey_ForceKeyFrame: kCFBooleanTrue] as CFDictionary
        }

        var infoFlags = VTEncodeInfoFlags()
        let status = VTCompressionSessionEncodeFrame(
            session,
            imageBuffer: encoderInput,
            presentationTimeStamp: pts,
            duration: duration,
            frameProperties: frameProps,
            infoFlagsOut: &infoFlags
        ) { [weak self] cbStatus, cbFlags, sampleBuffer in
            guard cbStatus == noErr else {
                self?.handleAsyncEncoderError(wasKeyframe: forceKeyframe)
                gate.complete(nil)
                return
            }
            if cbFlags.contains(.frameDropped) {
                if forceKeyframe {
                    self?.requestKeyframe()
                }
                gate.complete(nil)
                return
            }
            guard let sampleBuffer,
                  CMSampleBufferDataIsReady(sampleBuffer),
                  let hevc = Self.extractHEVCAnnexB(from: sampleBuffer) else {
                // Encoded picture was not packaged; force next frame to re-anchor reference chain
                self?.requestKeyframe()
                gate.complete(nil)
                return
            }

            guard let self, isStillValid() else {
                self?.requestKeyframe()
                gate.complete(nil)
                return
            }

            self.packetQueue.async {
                guard isStillValid() else {
                    self.requestKeyframe()
                    gate.complete(nil)
                    return
                }
                let packet = StreamProtocol.encodeRGBDFrame(
                    frameID: frameID,
                    timestampNs: timestampNs,
                    rgbWidth: UInt16(dstWidth),
                    rgbHeight: UInt16(dstHeight),
                    depthWidth: UInt16(depthWidth),
                    depthHeight: UInt16(depthHeight),
                    kRGB: kRGB,
                    kDepth: kDepth,
                    rgbData: hevc.data,
                    rgbIsHEVC: true,
                    rgbIsKeyframe: hevc.isKeyframe,
                    rawDepthData: rawDepth,
                    depthSmoothed: depthSmoothed
                )
                gate.complete(packet)
            }
        }

        if status != noErr {
            if forceKeyframe {
                requestKeyframe()
            }
            teardownHEVCSession()
            gate.complete(nil)
        }
        return true
    }

    private func handleAsyncEncoderError(wasKeyframe: Bool) {
        if wasKeyframe {
            requestKeyframe()
        }
        encodeQueue.async { [weak self] in
            guard let self else { return }
            self.teardownHEVCSession()
            self.requestKeyframe()
        }
    }

    private func ensureHEVCSession(
        width: Int,
        height: Int,
        targetFPS: Int,
        quality: Float
    ) -> VTCompressionSession? {
        if let existing = vtSession, vtWidth == width, vtHeight == height {
            applyDynamicBitrateIfNeeded(
                session: existing,
                width: width,
                height: height,
                targetFPS: targetFPS,
                quality: quality,
                force: false
            )
            return existing
        }

        teardownHEVCSession()

        let sourceAttrs: [CFString: Any] = [
            kCVPixelBufferPixelFormatTypeKey: Int(kCVPixelFormatType_420YpCbCr8BiPlanarFullRange),
            kCVPixelBufferWidthKey: width,
            kCVPixelBufferHeightKey: height,
            kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary
        ]

        var createdPool: CVPixelBufferPool?
        let poolAttrs: [CFString: Any] = [kCVPixelBufferPoolMinimumBufferCountKey: 3]
        CVPixelBufferPoolCreate(
            kCFAllocatorDefault,
            poolAttrs as CFDictionary,
            sourceAttrs as CFDictionary,
            &createdPool
        )
        self.pixelBufferPool = createdPool

        var created: VTCompressionSession?
        let status = VTCompressionSessionCreate(
            allocator: kCFAllocatorDefault,
            width: Int32(width),
            height: Int32(height),
            codecType: kCMVideoCodecType_HEVC,
            encoderSpecification: nil,
            imageBufferAttributes: sourceAttrs as CFDictionary,
            compressedDataAllocator: nil,
            outputCallback: nil,
            refcon: nil,
            compressionSessionOut: &created
        )
        guard status == noErr, let session = created else {
            pixelBufferPool = nil
            return nil
        }

        let fps = max(1, min(30, targetFPS))
        let gopFrames = max(2, min(30, fps))
        VTSessionSetProperty(session, key: kVTCompressionPropertyKey_RealTime, value: kCFBooleanTrue)
        VTSessionSetProperty(session, key: kVTCompressionPropertyKey_AllowFrameReordering, value: kCFBooleanFalse)
        VTSessionSetProperty(session, key: kVTCompressionPropertyKey_MaxFrameDelayCount, value: 0 as CFNumber)
        VTSessionSetProperty(session, key: kVTCompressionPropertyKey_ProfileLevel, value: kVTProfileLevel_HEVC_Main_AutoLevel)
        VTSessionSetProperty(session, key: kVTCompressionPropertyKey_ExpectedFrameRate, value: fps as CFNumber)
        VTSessionSetProperty(session, key: kVTCompressionPropertyKey_MaxKeyFrameInterval, value: gopFrames as CFNumber)
        VTSessionSetProperty(session, key: kVTCompressionPropertyKey_MaxKeyFrameIntervalDuration, value: 1.5 as CFNumber)

        applyDynamicBitrateIfNeeded(
            session: session,
            width: width,
            height: height,
            targetFPS: fps,
            quality: quality,
            force: true
        )
        VTCompressionSessionPrepareToEncodeFrames(session)

        vtSession = session
        vtWidth = width
        vtHeight = height
        requestKeyframe()
        return session
    }

    private func applyDynamicBitrateIfNeeded(
        session: VTCompressionSession,
        width: Int,
        height: Int,
        targetFPS: Int,
        quality: Float,
        force: Bool
    ) {
        let now = CACurrentMediaTime()
        if !force && (now - lastBitrateUpdateTime) < 0.5 {
            return
        }

        let fps = max(1, min(30, targetFPS))
        let clampedQ = Double(max(0.2, min(0.9, quality)))
        let pixelScale = pow(Double(width * height) / Double(960 * 720), 0.75)
        let bpp = 0.04 + 0.18 * clampedQ
        let targetBitrate = max(250_000, Int(Double(960 * 720) * pixelScale * Double(fps) * bpp))

        let deltaRatio = Double(abs(targetBitrate - lastAppliedBitrate)) / Double(max(lastAppliedBitrate, 1))
        if force || deltaRatio >= 0.20 {
            let gopFrames = max(2, min(30, fps))
            VTSessionSetProperty(session, key: kVTCompressionPropertyKey_MaxKeyFrameInterval, value: gopFrames as CFNumber)
            VTSessionSetProperty(session, key: kVTCompressionPropertyKey_AverageBitRate, value: targetBitrate as CFNumber)
            let byteLimitPerSec = Int(Double(targetBitrate) * 1.5 / 8.0)
            let dataRateLimits = [byteLimitPerSec as NSNumber, 1.0 as NSNumber] as CFArray
            VTSessionSetProperty(session, key: kVTCompressionPropertyKey_DataRateLimits, value: dataRateLimits)
            lastAppliedBitrate = targetBitrate
            lastBitrateUpdateTime = now
        }
    }

    private func teardownHEVCSession() {
        if let vtSession {
            VTCompressionSessionInvalidate(vtSession)
            self.vtSession = nil
        }
        pixelBufferPool = nil
        vtWidth = 0
        vtHeight = 0
        lastAppliedBitrate = 0
        lastBitrateUpdateTime = 0
    }

    private func copyOrScaleToPoolBuffer(
        _ source: CVPixelBuffer,
        width: Int,
        height: Int
    ) -> CVPixelBuffer? {
        if transferSession == nil {
            var created: VTPixelTransferSession?
            if VTPixelTransferSessionCreate(allocator: kCFAllocatorDefault, pixelTransferSessionOut: &created) == noErr {
                transferSession = created
            }
        }
        guard let transfer = transferSession else { return nil }

        var dstBuffer: CVPixelBuffer?
        if let pool = pixelBufferPool {
            CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &dstBuffer)
        }
        if dstBuffer == nil {
            let attrs: [CFString: Any] = [kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary]
            CVPixelBufferCreate(
                kCFAllocatorDefault,
                width,
                height,
                kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
                attrs as CFDictionary,
                &dstBuffer
            )
        }
        guard let dst = dstBuffer,
              VTPixelTransferSessionTransferImage(transfer, from: source, to: dst) == noErr else {
            return nil
        }
        return dst
    }

    private static func extractHEVCAnnexB(from sampleBuffer: CMSampleBuffer) -> (data: Data, isKeyframe: Bool)? {
        guard let formatDesc = CMSampleBufferGetFormatDescription(sampleBuffer),
              let blockBuffer = CMSampleBufferGetDataBuffer(sampleBuffer) else {
            return nil
        }

        let attachmentIsSync: Bool = {
            guard let attachments = CMSampleBufferGetSampleAttachmentsArray(sampleBuffer, createIfNecessary: false) as? [NSDictionary],
                  let first = attachments.first else {
                return true
            }
            let notSync = (first[kCMSampleAttachmentKey_NotSync] as? Bool) ?? false
            return !notSync
        }()

        var paramSetCount: Int = 0
        var nalHeaderLength: Int32 = 4
        let psInfoStatus = CMVideoFormatDescriptionGetHEVCParameterSetAtIndex(
            formatDesc,
            parameterSetIndex: 0,
            parameterSetPointerOut: nil,
            parameterSetSizeOut: nil,
            parameterSetCountOut: &paramSetCount,
            nalUnitHeaderLengthOut: &nalHeaderLength
        )
        guard psInfoStatus == noErr, nalHeaderLength > 0 else { return nil }

        let totalBlockLen = CMBlockBufferGetDataLength(blockBuffer)
        guard totalBlockLen > 0 else { return nil }

        var rawBytes = Data(count: totalBlockLen)
        let copyStatus = rawBytes.withUnsafeMutableBytes { dstRaw -> OSStatus in
            guard let dstBase = dstRaw.baseAddress else { return -1 }
            return CMBlockBufferCopyDataBytes(
                blockBuffer,
                atOffset: 0,
                dataLength: totalBlockLen,
                destination: dstBase
            )
        }
        guard copyStatus == kCMBlockBufferNoErr else { return nil }

        let startCode: [UInt8] = [0x00, 0x00, 0x00, 0x01]
        let lenFieldSize = Int(nalHeaderLength)
        var containsIRAPSlice = false
        var naluPayload = Data(capacity: totalBlockLen + 16)

        rawBytes.withUnsafeBytes { srcRaw in
            guard let bytes = srcRaw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
            var offset = 0
            while offset + lenFieldSize <= totalBlockLen {
                var naluLen = 0
                for i in 0..<lenFieldSize {
                    naluLen = (naluLen << 8) | Int(bytes[offset + i])
                }
                offset += lenFieldSize
                guard naluLen > 0, offset + naluLen <= totalBlockLen else { break }
                let nalType = (bytes[offset] >> 1) & 0x3F
                if (16...21).contains(nalType) {
                    containsIRAPSlice = true
                }
                naluPayload.append(contentsOf: startCode)
                naluPayload.append(bytes.advanced(by: offset), count: naluLen)
                offset += naluLen
            }
        }
        guard !naluPayload.isEmpty else { return nil }

        let isKeyframe = attachmentIsSync || containsIRAPSlice
        if !isKeyframe {
            return (naluPayload, false)
        }

        var annexB = Data(capacity: naluPayload.count + 256)
        for idx in 0..<paramSetCount {
            var ptr: UnsafePointer<UInt8>?
            var size: Int = 0
            let status = CMVideoFormatDescriptionGetHEVCParameterSetAtIndex(
                formatDesc,
                parameterSetIndex: idx,
                parameterSetPointerOut: &ptr,
                parameterSetSizeOut: &size,
                parameterSetCountOut: nil,
                nalUnitHeaderLengthOut: nil
            )
            if status == noErr, let ptr, size > 0 {
                annexB.append(contentsOf: startCode)
                annexB.append(ptr, count: size)
            }
        }
        annexB.append(naluPayload)
        return (annexB, true)
    }

    // MARK: - JPEG Fallback (Simulator Compatibility)

    private func encodeJPEG(
        from colorBuffer: CVPixelBuffer,
        srcWidth: Int,
        srcHeight: Int,
        dstWidth: Int,
        dstHeight: Int,
        quality: Float
    ) -> Data? {
        var ciImage = CIImage(cvPixelBuffer: colorBuffer)
        if dstWidth != srcWidth || dstHeight != srcHeight {
            let sx = CGFloat(dstWidth) / CGFloat(max(srcWidth, 1))
            let sy = CGFloat(dstHeight) / CGFloat(max(srcHeight, 1))
            ciImage = ciImage
                .transformed(by: CGAffineTransform(scaleX: sx, y: sy))
                .cropped(to: CGRect(x: 0, y: 0, width: dstWidth, height: dstHeight))
        }

        let qualityOption = CIImageRepresentationOption(
            rawValue: kCGImageDestinationLossyCompressionQuality as String
        )
        if let fastData = ciContext.jpegRepresentation(
            of: ciImage,
            colorSpace: colorSpace,
            options: [qualityOption: CGFloat(quality)]
        ) {
            return fastData
        }
        guard let cgImage = ciContext.createCGImage(ciImage, from: ciImage.extent) else {
            return nil
        }
        return UIImage(cgImage: cgImage).jpegData(compressionQuality: CGFloat(quality))
    }

    static func scaledIntrinsics(
        _ matrix: matrix_float3x3,
        from referenceDimensions: CGSize,
        targetWidth: Int,
        targetHeight: Int
    ) -> SIMD4<Float> {
        let refW = max(Float(referenceDimensions.width), 1.0)
        let refH = max(Float(referenceDimensions.height), 1.0)
        let scaleX = Float(targetWidth) / refW
        let scaleY = Float(targetHeight) / refH
        return SIMD4<Float>(
            matrix.columns.0.x * scaleX,
            matrix.columns.1.y * scaleY,
            matrix.columns.2.x * scaleX,
            matrix.columns.2.y * scaleY
        )
    }

    static func extractFloat16Depth(from pixelBuffer: CVPixelBuffer) -> Data? {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        let rowBytes = width * MemoryLayout<UInt16>.size
        let totalBytes = rowBytes * height

        let basePtr = CVPixelBufferIsPlanar(pixelBuffer)
            ? CVPixelBufferGetBaseAddressOfPlane(pixelBuffer, 0)
            : CVPixelBufferGetBaseAddress(pixelBuffer)
        guard let srcBase = basePtr else { return nil }

        if bytesPerRow == rowBytes {
            return Data(bytes: srcBase, count: totalBytes)
        }

        var data = Data(count: totalBytes)
        data.withUnsafeMutableBytes { dstRaw in
            guard let dstBase = dstRaw.baseAddress else { return }
            for row in 0..<height {
                memcpy(
                    dstBase.advanced(by: row * rowBytes),
                    srcBase.advanced(by: row * bytesPerRow),
                    min(bytesPerRow, rowBytes)
                )
            }
        }
        return data
    }
}
