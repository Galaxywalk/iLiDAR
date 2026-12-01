import Foundation
import Metal
import MetalKit
import SwiftUI

struct MetalTextureDepthView: UIViewRepresentable, MetalRepresentable {
    var rotationAngle: Double
    @Binding var maxDepth: Float
    @Binding var minDepth: Float
    var capturedData: CameraCapturedData

    func makeCoordinator() -> MTKDepthTextureCoordinator {
        MTKDepthTextureCoordinator(parent: self)
    }

    func updateUIView(_ view: MTKView, context: UIViewRepresentableContext<MetalTextureDepthView>) {
        context.coordinator.parent = self
        view.transform = CGAffineTransform(rotationAngle: rotationAngle)
    }
}

final class MTKDepthTextureCoordinator: MTKCoordinator<MetalTextureDepthView> {
    override func preparePipelineAndDepthState() {
        guard let metalDevice = mtkView.device else { return }
        do {
            let library = MetalEnvironment.shared.metalLibrary
            let pipelineDescriptor = MTLRenderPipelineDescriptor()
            pipelineDescriptor.colorAttachments[0].pixelFormat = .bgra8Unorm
            pipelineDescriptor.vertexFunction = library.makeFunction(name: "planeVertexShader")
            pipelineDescriptor.fragmentFunction = library.makeFunction(name: "planeFragmentShaderDepth")
            pipelineDescriptor.vertexDescriptor = createPlaneMetalVertexDescriptor()
            pipelineDescriptor.depthAttachmentPixelFormat = .depth32Float
            pipelineState = try metalDevice.makeRenderPipelineState(descriptor: pipelineDescriptor)

            let depthDescriptor = MTLDepthStencilDescriptor()
            depthDescriptor.isDepthWriteEnabled = true
            depthDescriptor.depthCompareFunction = .less
            depthState = metalDevice.makeDepthStencilState(descriptor: depthDescriptor)
        } catch {
            print("Failed to create depth pipeline: \(error)")
        }
    }

    override func draw(in view: MTKView) {
        guard let depthTexture = parent.capturedData.depth,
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
        encoder.setVertexBytes(vertexData, length: vertexData.count * MemoryLayout<Float>.stride, index: 0)
        encoder.setFragmentBytes(&minDepth, length: MemoryLayout<Float>.stride, index: 0)
        encoder.setFragmentBytes(&maxDepth, length: MemoryLayout<Float>.stride, index: 1)
        encoder.setFragmentTexture(depthTexture, index: 0)
        encoder.setDepthStencilState(depthState)
        encoder.setRenderPipelineState(pipelineState)
        encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4)
        encoder.endEncoding()

        commandBuffer.present(drawable)
        commandBuffer.commit()
    }
}
