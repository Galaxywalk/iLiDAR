import CoreVideo
import Foundation
import Metal

extension CVPixelBuffer {
    func metalTexturePair(
        withFormat pixelFormat: MTLPixelFormat,
        planeIndex: Int,
        addToCache cache: CVMetalTextureCache
    ) -> (texture: MTLTexture, cvTexture: CVMetalTexture)? {
        let width = CVPixelBufferIsPlanar(self)
            ? CVPixelBufferGetWidthOfPlane(self, planeIndex)
            : CVPixelBufferGetWidth(self)
        let height = CVPixelBufferIsPlanar(self)
            ? CVPixelBufferGetHeightOfPlane(self, planeIndex)
            : CVPixelBufferGetHeight(self)

        var cvTexture: CVMetalTexture?
        let status = CVMetalTextureCacheCreateTextureFromImage(
            kCFAllocatorDefault,
            cache,
            self,
            nil,
            pixelFormat,
            width,
            height,
            planeIndex,
            &cvTexture
        )
        guard status == kCVReturnSuccess,
              let retained = cvTexture,
              let mtlTexture = CVMetalTextureGetTexture(retained) else {
            return nil
        }
        return (mtlTexture, retained)
    }
}
