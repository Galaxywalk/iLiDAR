import CoreGraphics
import CoreImage
import CoreVideo
import Foundation
import ImageIO
import Metal
import UIKit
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
    private let encodeQueue = DispatchQueue(label: "com.ilidar.frame-encoder", qos: .userInitiated)
    private let ciContext: CIContext
    private let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()

    init(metalDevice: MTLDevice = MetalEnvironment.shared.metalDevice) {
        self.ciContext = CIContext(
            mtlDevice: metalDevice,
            options: [
                .useSoftwareRenderer: false,
                .cacheIntermediates: false
            ]
        )
    }

    func encodeAsync(
        frameID: UInt64,
        timestampNs: UInt64,
        colorBuffer: CVPixelBuffer,
        depthBuffer: CVPixelBuffer,
        intrinsics: matrix_float3x3,
        referenceDimensions: CGSize,
        rgbResolution: RGBResolution,
        jpegQuality: Float,
        depthSmoothed: Bool,
        completion: @escaping (Data?) -> Void
    ) {
        encodeQueue.async { [self] in
            let srcWidth = CVPixelBufferGetWidth(colorBuffer)
            let srcHeight = CVPixelBufferGetHeight(colorBuffer)
            let rgbWidth = min(srcWidth, rgbResolution.rawValue)
            let rgbHeight = (rgbWidth == srcWidth)
                ? srcHeight
                : max(2, Int((Double(srcHeight) * Double(rgbWidth) / Double(max(srcWidth, 1))).rounded()))

            let depthWidth = CVPixelBufferGetWidth(depthBuffer)
            let depthHeight = CVPixelBufferGetHeight(depthBuffer)

            guard let jpegData = encodeJPEG(
                from: colorBuffer,
                srcWidth: srcWidth,
                srcHeight: srcHeight,
                dstWidth: rgbWidth,
                dstHeight: rgbHeight,
                quality: jpegQuality
            ),
            let rawDepth = Self.extractFloat16Depth(from: depthBuffer) else {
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
                jpegData: jpegData,
                rawDepthData: rawDepth,
                depthSmoothed: depthSmoothed
            )
            completion(packet)
        }
    }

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
