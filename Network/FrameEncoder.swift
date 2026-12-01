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

final class FrameEncoder {
    private final class EncodedSampleBox {
        var payload: (data: Data, isKeyframe: Bool)?
    }

    private let encodeQueue = DispatchQueue(label: "com.ilidar.frame-encoder", qos: .userInitiated)
    private let ciContext: CIContext
    private let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()

    private let keyframeLock = NSLock()
    private var pendingForceKeyframe = true

    private var vtSession: VTCompressionSession?
    private var transferSession: VTPixelTransferSession?
    private var vtWidth: Int = 0
    private var vtHeight: Int = 0
    private var lastAppliedBitrate: Int = 0
    private var lastAppliedFPS: Int = 0
    private var lastPTSNs: Int64 = 0
    private var hevcUnavailable = false

    init(metalDevice: MTLDevice = MetalEnvironment.shared.metalDevice) {
        self.ciContext = CIContext(
            mtlDevice: metalDevice,
            options: [
                .useSoftwareRenderer: false,
                .cacheIntermediates: false
            ]
        )
    }

    deinit {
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
        completion: @escaping (Data?) -> Void
    ) {
        encodeQueue.async { [self] in
            let srcWidth = CVPixelBufferGetWidth(colorBuffer)
            let srcHeight = CVPixelBufferGetHeight(colorBuffer)
            let rgbWidth = min(srcWidth, rgbResolution.rawValue)
            let rawHeight = Int((Double(srcHeight) * Double(rgbWidth) / Double(max(srcWidth, 1))).rounded())
            let rgbHeight = (rgbWidth == srcWidth) ? srcHeight : max(2, rawHeight & ~1)

            let depthWidth = CVPixelBufferGetWidth(depthBuffer)
            let depthHeight = CVPixelBufferGetHeight(depthBuffer)

            guard let rawDepth = Self.extractFloat16Depth(from: depthBuffer) else {
                completion(nil)
                return
            }

            let rgbData: Data
            let rgbIsHEVC: Bool
            let rgbIsKeyframe: Bool

            if let hevc = encodeHEVC(
                from: colorBuffer,
                srcWidth: srcWidth,
                srcHeight: srcHeight,
                dstWidth: rgbWidth,
                dstHeight: rgbHeight,
                timestampNs: timestampNs,
                targetFPS: targetFPS,
                quality: quality
            ) {
                rgbData = hevc.data
                rgbIsHEVC = true
                rgbIsKeyframe = hevc.isKeyframe
            } else if let jpeg = encodeJPEG(
                from: colorBuffer,
                srcWidth: srcWidth,
                srcHeight: srcHeight,
                dstWidth: rgbWidth,
                dstHeight: rgbHeight,
                quality: quality
            ) {
                rgbData = jpeg
                rgbIsHEVC = false
                rgbIsKeyframe = true
            } else {
                completion(nil)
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

            let packet = StreamProtocol.encodeRGBDFrame(
                frameID: frameID,
                timestampNs: timestampNs,
                rgbWidth: UInt16(rgbWidth),
                rgbHeight: UInt16(rgbHeight),
                depthWidth: UInt16(depthWidth),
                depthHeight: UInt16(depthHeight),
                kRGB: kRGB,
                kDepth: kDepth,
                rgbData: rgbData,
                rgbIsHEVC: rgbIsHEVC,
                rgbIsKeyframe: rgbIsKeyframe,
                rawDepthData: rawDepth,
                depthSmoothed: depthSmoothed
            )
            completion(packet)
        }
    }

    // MARK: - Low-Latency Hardware VideoToolbox HEVC (Zero B-Frames)

    private func encodeHEVC(
        from colorBuffer: CVPixelBuffer,
        srcWidth: Int,
        srcHeight: Int,
        dstWidth: Int,
        dstHeight: Int,
        timestampNs: UInt64,
        targetFPS: Int,
        quality: Float
    ) -> (data: Data, isKeyframe: Bool)? {
        guard !hevcUnavailable else { return nil }
        guard let session = ensureHEVCSession(
            width: dstWidth,
            height: dstHeight,
            targetFPS: targetFPS,
            quality: quality
        ) else {
            hevcUnavailable = true
            return nil
        }

        let inputBuffer: CVPixelBuffer
        if srcWidth == dstWidth && srcHeight == dstHeight {
            inputBuffer = colorBuffer
        } else if let scaled = scalePixelBuffer(colorBuffer, width: dstWidth, height: dstHeight, session: session) {
            inputBuffer = scaled
        } else {
            return nil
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

        var frameProps: CFDictionary?
        if forceKeyframe {
            frameProps = [kVTEncodeFrameOptionKey_ForceKeyFrame: kCFBooleanTrue] as CFDictionary
        }

        let box = EncodedSampleBox()
        var infoFlags = VTEncodeInfoFlags()
        let status = VTCompressionSessionEncodeFrame(
            session,
            imageBuffer: inputBuffer,
            presentationTimeStamp: pts,
            duration: .invalid,
            frameProperties: frameProps,
            infoFlagsOut: &infoFlags
        ) { cbStatus, _, sampleBuffer in
            guard cbStatus == noErr,
                  let sampleBuffer,
                  CMSampleBufferDataIsReady(sampleBuffer) else {
                return
            }
            box.payload = Self.extractHEVCAnnexB(from: sampleBuffer)
        }

        guard status == noErr else {
            if forceKeyframe {
                requestKeyframe()
            }
            teardownHEVCSession()
            return nil
        }

        VTCompressionSessionCompleteFrames(session, untilPresentationTimeStamp: pts)
        if box.payload == nil && forceKeyframe {
            requestKeyframe()
        }
        return box.payload
    }

    private func ensureHEVCSession(
        width: Int,
        height: Int,
        targetFPS: Int,
        quality: Float
    ) -> VTCompressionSession? {
        if let existing = vtSession, vtWidth == width, vtHeight == height {
            applyDynamicRateControl(session: existing, width: width, height: height, targetFPS: targetFPS, quality: quality)
            return existing
        }

        teardownHEVCSession()

        let sourceAttrs: [CFString: Any] = [
            kCVPixelBufferPixelFormatTypeKey: Int(kCVPixelFormatType_420YpCbCr8BiPlanarFullRange),
            kCVPixelBufferWidthKey: width,
            kCVPixelBufferHeightKey: height,
            kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary
        ]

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
            return nil
        }

        VTSessionSetProperty(session, key: kVTCompressionPropertyKey_RealTime, value: kCFBooleanTrue)
        VTSessionSetProperty(session, key: kVTCompressionPropertyKey_AllowFrameReordering, value: kCFBooleanFalse)
        VTSessionSetProperty(session, key: kVTCompressionPropertyKey_ProfileLevel, value: kVTProfileLevel_HEVC_Main_AutoLevel)
        VTSessionSetProperty(session, key: kVTCompressionPropertyKey_MaxKeyFrameInterval, value: 30 as CFNumber)
        VTSessionSetProperty(session, key: kVTCompressionPropertyKey_MaxKeyFrameIntervalDuration, value: 2.0 as CFNumber)

        applyDynamicRateControl(session: session, width: width, height: height, targetFPS: targetFPS, quality: quality)
        VTCompressionSessionPrepareToEncodeFrames(session)

        vtSession = session
        vtWidth = width
        vtHeight = height
        requestKeyframe()
        return session
    }

    private func applyDynamicRateControl(
        session: VTCompressionSession,
        width: Int,
        height: Int,
        targetFPS: Int,
        quality: Float
    ) {
        let fps = max(1, min(30, targetFPS))
        let clampedQ = Double(max(0.2, min(0.9, quality)))
        let pixelScale = pow(Double(width * height) / Double(960 * 720), 0.75)
        let bpp = 0.04 + 0.18 * clampedQ
        let targetBitrate = max(250_000, Int(Double(960 * 720) * pixelScale * Double(fps) * bpp))

        if abs(targetBitrate - lastAppliedBitrate) > 60_000 || fps != lastAppliedFPS {
            VTSessionSetProperty(session, key: kVTCompressionPropertyKey_ExpectedFrameRate, value: fps as CFNumber)
            VTSessionSetProperty(session, key: kVTCompressionPropertyKey_AverageBitRate, value: targetBitrate as CFNumber)
            VTSessionSetProperty(session, key: kVTCompressionPropertyKey_Quality, value: clampedQ as CFNumber)
            lastAppliedBitrate = targetBitrate
            lastAppliedFPS = fps
        }
    }

    private func teardownHEVCSession() {
        if let vtSession {
            VTCompressionSessionInvalidate(vtSession)
            self.vtSession = nil
        }
        vtWidth = 0
        vtHeight = 0
        lastAppliedBitrate = 0
        lastAppliedFPS = 0
    }

    private func scalePixelBuffer(
        _ source: CVPixelBuffer,
        width: Int,
        height: Int,
        session: VTCompressionSession
    ) -> CVPixelBuffer? {
        if transferSession == nil {
            var created: VTPixelTransferSession?
            if VTPixelTransferSessionCreate(allocator: kCFAllocatorDefault, pixelTransferSessionOut: &created) == noErr {
                transferSession = created
            }
        }
        guard let transfer = transferSession else { return nil }

        var dstBuffer: CVPixelBuffer?
        if let pool = VTCompressionSessionGetPixelBufferPool(session) {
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

        let isKeyframe: Bool = {
            guard let attachments = CMSampleBufferGetSampleAttachmentsArray(sampleBuffer, createIfNecessary: false) as? [[CFString: Any]],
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

        let startCode: [UInt8] = [0x00, 0x00, 0x00, 0x01]
        var annexB = Data(capacity: totalBlockLen + (isKeyframe ? 256 : 16))

        if isKeyframe {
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
        }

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

        let lenFieldSize = Int(nalHeaderLength)
        var offset = 0
        rawBytes.withUnsafeBytes { srcRaw in
            guard let bytes = srcRaw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
            while offset + lenFieldSize <= totalBlockLen {
                var naluLen = 0
                for i in 0..<lenFieldSize {
                    naluLen = (naluLen << 8) | Int(bytes[offset + i])
                }
                offset += lenFieldSize
                guard naluLen > 0, offset + naluLen <= totalBlockLen else { break }
                annexB.append(contentsOf: startCode)
                annexB.append(bytes.advanced(by: offset), count: naluLen)
                offset += naluLen
            }
        }

        guard !annexB.isEmpty else { return nil }
        return (annexB, isKeyframe)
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
