import Metal
import MetalKit
import SwiftUI

struct DepthOverlay: View {
    @ObservedObject var manager: CameraManager
    var depthOpacity: Float = 0.42
    @Binding var maxDepth: Float
    @Binding var minDepth: Float

    var body: some View {
        MetalRGBDOverlayView(
            rotationAngle: 0,
            maxDepth: $maxDepth,
            minDepth: $minDepth,
            depthOpacity: depthOpacity,
            capturedData: manager.capturedData
        )
    }
}

struct MetalRGBDOverlayView: UIViewRepresentable, MetalRepresentable {
    var rotationAngle: Double
    @Binding var maxDepth: Float
    @Binding var minDepth: Float
    var depthOpacity: Float
    var capturedData: CameraCapturedData

    func makeCoordinator() -> MTKRGBDOverlayCoordinator {
        MTKRGBDOverlayCoordinator(parent: self)
    }
}

final class MTKRGBDOverlayCoordinator: MTKCoordinator<MetalRGBDOverlayView> {
    override func preparePipelineAndDepthState() {
        guard let metalDevice = mtkView.device else { return }
        do {
            let library = MetalEnvironment.shared.metalLibrary
            let pipelineDescriptor = MTLRenderPipelineDescriptor()
            pipelineDescriptor.colorAttachments[0].pixelFormat = .bgra8Unorm
            pipelineDescriptor.vertexFunction = library.makeFunction(name: "planeVertexShader")
            pipelineDescriptor.fragmentFunction = library.makeFunction(name: "planeFragmentShaderRGBDOverlay")
            pipelineDescriptor.vertexDescriptor = createPlaneMetalVertexDescriptor()
            pipelineDescriptor.depthAttachmentPixelFormat = .depth32Float
            pipelineState = try metalDevice.makeRenderPipelineState(descriptor: pipelineDescriptor)

            let depthDescriptor = MTLDepthStencilDescriptor()
            depthDescriptor.isDepthWriteEnabled = true
            depthDescriptor.depthCompareFunction = .less
            depthState = metalDevice.makeDepthStencilState(descriptor: depthDescriptor)
        } catch {
            print("Failed to create RGBD overlay pipeline: \(error)")
        }
    }

    override func draw(in view: MTKView) {
        guard let colorY = parent.capturedData.colorY,
              let colorCbCr = parent.capturedData.colorCbCr,
              let depthTexture = parent.capturedData.depth,
              let pipelineState,
              let drawable = view.currentDrawable,
              let commandBuffer = metalCommandQueue.makeCommandBuffer(),
              let passDescriptor = view.currentRenderPassDescriptor,
              let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: passDescriptor) else {
            return
        }

        let vertexData: [Float] = [
            -1, -1, 1, 1,
             1, -1, 1, 0,
            -1,  1, 0, 1,
             1,  1, 0, 0
        ]
        var minDepth = parent.minDepth
        var maxDepth = parent.maxDepth
        var alpha = parent.depthOpacity

        encoder.setVertexBytes(vertexData, length: vertexData.count * MemoryLayout<Float>.stride, index: 0)
        encoder.setFragmentTexture(colorY, index: 0)
        encoder.setFragmentTexture(colorCbCr, index: 1)
        encoder.setFragmentTexture(depthTexture, index: 2)
        encoder.setFragmentBytes(&minDepth, length: MemoryLayout<Float>.stride, index: 0)
        encoder.setFragmentBytes(&maxDepth, length: MemoryLayout<Float>.stride, index: 1)
        encoder.setFragmentBytes(&alpha, length: MemoryLayout<Float>.stride, index: 2)
        encoder.setDepthStencilState(depthState)
        encoder.setRenderPipelineState(pipelineState)
        encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4)
        encoder.endEncoding()

        commandBuffer.present(drawable)
        commandBuffer.commit()
    }
}
