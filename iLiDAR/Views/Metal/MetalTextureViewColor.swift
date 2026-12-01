import Metal
import MetalKit
import SwiftUI

struct MetalTextureViewColor: UIViewRepresentable, MetalRepresentable {
    var rotationAngle: Double
    var capturedData: CameraCapturedData

    func makeCoordinator() -> MTKColorTextureCoordinator {
        MTKColorTextureCoordinator(parent: self)
    }

    func updateUIView(_ view: MTKView, context: UIViewRepresentableContext<MetalTextureViewColor>) {
        context.coordinator.parent = self
        view.transform = CGAffineTransform(rotationAngle: rotationAngle)
    }
}

final class MTKColorTextureCoordinator: MTKCoordinator<MetalTextureViewColor> {
    override func preparePipelineAndDepthState() {
        guard let metalDevice = mtkView.device else { return }
        do {
            let library = MetalEnvironment.shared.metalLibrary
            let pipelineDescriptor = MTLRenderPipelineDescriptor()
            pipelineDescriptor.colorAttachments[0].pixelFormat = .bgra8Unorm
            pipelineDescriptor.vertexFunction = library.makeFunction(name: "planeVertexShader")
            pipelineDescriptor.fragmentFunction = library.makeFunction(name: "planeFragmentShaderColor")
            pipelineDescriptor.vertexDescriptor = createPlaneMetalVertexDescriptor()
            pipelineDescriptor.depthAttachmentPixelFormat = .depth32Float
            pipelineState = try metalDevice.makeRenderPipelineState(descriptor: pipelineDescriptor)

            let depthDescriptor = MTLDepthStencilDescriptor()
            depthDescriptor.isDepthWriteEnabled = true
            depthDescriptor.depthCompareFunction = .less
            depthState = metalDevice.makeDepthStencilState(descriptor: depthDescriptor)
        } catch {
            print("Failed to create color pipeline: \(error)")
        }
    }

    override func draw(in view: MTKView) {
        guard let colorY = parent.capturedData.colorY,
              let colorCbCr = parent.capturedData.colorCbCr,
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
        encoder.setVertexBytes(vertexData, length: vertexData.count * MemoryLayout<Float>.stride, index: 0)
        encoder.setFragmentTexture(colorY, index: 0)
        encoder.setFragmentTexture(colorCbCr, index: 1)
        encoder.setDepthStencilState(depthState)
        encoder.setRenderPipelineState(pipelineState)
        encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4)
        encoder.endEncoding()

        commandBuffer.present(drawable)
        commandBuffer.commit()
    }
}
