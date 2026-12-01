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
            maxDepth: $maxDepth,
            minDepth: $minDepth,
            depthOpacity: depthOpacity,
            capturedData: manager.capturedData
        )
    }
}

private struct MetalRGBDOverlayView: UIViewRepresentable {
    @Binding var maxDepth: Float
    @Binding var minDepth: Float
    var depthOpacity: Float
    var capturedData: CameraCapturedData

    func makeCoordinator() -> Coordinator {
        Coordinator(parent: self)
    }

    func makeUIView(context: Context) -> MTKView {
        let view = MTKView(frame: .zero, device: MetalEnvironment.shared.metalDevice)
        view.delegate = context.coordinator
        view.preferredFramesPerSecond = 60
        view.isOpaque = true
        view.framebufferOnly = false
        view.backgroundColor = .black
        view.clearColor = MTLClearColor(red: 0.04, green: 0.04, blue: 0.06, alpha: 1.0)
        view.autoResizeDrawable = true
        view.enableSetNeedsDisplay = false
        view.isPaused = false
        view.colorPixelFormat = .bgra8Unorm
        view.contentMode = .scaleAspectFit
        context.coordinator.preparePipeline(for: view)
        return view
    }

    func updateUIView(_ view: MTKView, context: Context) {
        context.coordinator.parent = self
    }

    final class Coordinator: NSObject, MTKViewDelegate {
        var parent: MetalRGBDOverlayView
        private let commandQueue = MetalEnvironment.shared.metalCommandQueue
        private var pipelineState: MTLRenderPipelineState?

        init(parent: MetalRGBDOverlayView) {
            self.parent = parent
        }

        func preparePipeline(for view: MTKView) {
            guard let device = view.device else { return }
            let library = MetalEnvironment.shared.metalLibrary

            let vertexDescriptor = MTLVertexDescriptor()
            vertexDescriptor.attributes[0].format = .float2
            vertexDescriptor.attributes[0].offset = 0
            vertexDescriptor.attributes[0].bufferIndex = 0
            vertexDescriptor.attributes[1].format = .float2
            vertexDescriptor.attributes[1].offset = MemoryLayout<SIMD2<Float>>.stride
            vertexDescriptor.attributes[1].bufferIndex = 0
            vertexDescriptor.layouts[0].stride = 2 * MemoryLayout<SIMD2<Float>>.stride
            vertexDescriptor.layouts[0].stepRate = 1
            vertexDescriptor.layouts[0].stepFunction = .perVertex

            let descriptor = MTLRenderPipelineDescriptor()
            descriptor.colorAttachments[0].pixelFormat = .bgra8Unorm
            descriptor.vertexFunction = library.makeFunction(name: "planeVertexShader")
            descriptor.fragmentFunction = library.makeFunction(name: "planeFragmentShaderRGBDOverlay")
            descriptor.vertexDescriptor = vertexDescriptor
            pipelineState = try? device.makeRenderPipelineState(descriptor: descriptor)
        }

        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

        func draw(in view: MTKView) {
            guard let colorY = parent.capturedData.colorY,
                  let colorCbCr = parent.capturedData.colorCbCr,
                  let depthTexture = parent.capturedData.depth,
                  let pipelineState,
                  let drawable = view.currentDrawable,
                  let commandBuffer = commandQueue.makeCommandBuffer(),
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

            encoder.setRenderPipelineState(pipelineState)
            encoder.setVertexBytes(vertexData, length: vertexData.count * MemoryLayout<Float>.stride, index: 0)
            encoder.setFragmentTexture(colorY, index: 0)
            encoder.setFragmentTexture(colorCbCr, index: 1)
            encoder.setFragmentTexture(depthTexture, index: 2)
            encoder.setFragmentBytes(&minDepth, length: MemoryLayout<Float>.stride, index: 0)
            encoder.setFragmentBytes(&maxDepth, length: MemoryLayout<Float>.stride, index: 1)
            encoder.setFragmentBytes(&alpha, length: MemoryLayout<Float>.stride, index: 2)
            encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4)
            encoder.endEncoding()

            commandBuffer.present(drawable)
            commandBuffer.commit()
        }
    }
}
