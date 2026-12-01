import CoreVideo
import Foundation
import Metal

extension CVPixelBuffer {
    func texture(withFormat pixelFormat: MTLPixelFormat, planeIndex: Int, addToCache cache: CVMetalTextureCache) -> MTLTexture? {
        let width = CVPixelBufferIsPlanar(self)
            ? CVPixelBufferGetWidthOfPlane(self, planeIndex)
            : CVPixelBufferGetWidth(self)
        let height = CVPixelBufferIsPlanar(self)
            ? CVPixelBufferGetHeightOfPlane(self, planeIndex)
            : CVPixelBufferGetHeight(self)

        var cvTexture: CVMetalTexture?
        CVMetalTextureCacheCreateTextureFromImage(
            nil,
            cache,
            self,
            nil,
            pixelFormat,
            width,
            height,
            planeIndex,
            &cvTexture
        )
        guard let texture = cvTexture else { return nil }
        return CVMetalTextureGetTexture(texture)
    }
}
