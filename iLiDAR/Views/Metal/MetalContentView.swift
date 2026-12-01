import Metal
import MetalKit
import SwiftUI

protocol MetalRepresentable: UIViewRepresentable {
    var rotationAngle: Double { get set }
}

extension MetalRepresentable where Self.Coordinator: MTKCoordinator<Self> {
    func makeUIView(context: UIViewRepresentableContext<Self>) -> MTKView {
        let mtkView = MTKView(frame: .zero, device: MetalEnvironment.shared.metalDevice)
        mtkView.delegate = context.coordinator
        mtkView.backgroundColor = .black
        context.coordinator.setupView(mtkView: mtkView)
        return mtkView
    }

    func updateUIView(_ view: MTKView, context: UIViewRepresentableContext<Self>) {
        context.coordinator.parent = self
        if rotationAngle != 0 {
            view.transform = CGAffineTransform(rotationAngle: rotationAngle)
        }
    }
}

class MTKCoordinator<MTKViewRepresentable: MetalRepresentable>: NSObject, MTKViewDelegate {
    weak var mtkView: MTKView!

    var pipelineState: MTLRenderPipelineState!
    var metalCommandQueue: MTLCommandQueue
    var depthState: MTLDepthStencilState!
    var parent: MTKViewRepresentable

    init(parent: MTKViewRepresentable) {
        self.parent = parent
        self.metalCommandQueue = MetalEnvironment.shared.metalCommandQueue
        super.init()
    }

    func setupView(mtkView: MTKView) {
        self.mtkView = mtkView
        self.mtkView.device = MetalEnvironment.shared.metalDevice
        self.mtkView.preferredFramesPerSecond = 60
        self.mtkView.isOpaque = true
        self.mtkView.framebufferOnly = false
        self.mtkView.clearColor = MTLClearColor(red: 0.04, green: 0.04, blue: 0.06, alpha: 1.0)
        self.mtkView.autoResizeDrawable = true
        self.mtkView.enableSetNeedsDisplay = false
        self.mtkView.isPaused = false
        self.mtkView.colorPixelFormat = .bgra8Unorm
        self.mtkView.depthStencilPixelFormat = .depth32Float
        self.mtkView.contentMode = .scaleAspectFit
        preparePipelineAndDepthState()
    }

    func createPlaneMetalVertexDescriptor() -> MTLVertexDescriptor {
        let descriptor = MTLVertexDescriptor()
        descriptor.attributes[0].format = .float2
        descriptor.attributes[0].offset = 0
        descriptor.attributes[0].bufferIndex = 0

        descriptor.attributes[1].format = .float2
        descriptor.attributes[1].offset = MemoryLayout<SIMD2<Float>>.stride
        descriptor.attributes[1].bufferIndex = 0

        descriptor.layouts[0].stride = 2 * MemoryLayout<SIMD2<Float>>.stride
        descriptor.layouts[0].stepRate = 1
        descriptor.layouts[0].stepFunction = .perVertex
        return descriptor
    }

    func preparePipelineAndDepthState() {}
    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}
    func draw(in view: MTKView) {}
}
