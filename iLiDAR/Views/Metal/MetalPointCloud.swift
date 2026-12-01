import Foundation
import Metal
import MetalKit
import SwiftUI
import simd

struct MetalPointCloudView: UIViewRepresentable, MetalRepresentable {
    var rotationAngle: Double
    @Binding var maxDepth: Float
    @Binding var minDepth: Float
    var yaw: Float
    var pitch: Float
    var zoom: Float
    var capturedData: CameraCapturedData

    func makeCoordinator() -> MTKPointCloudCoordinator {
        MTKPointCloudCoordinator(parent: self)
    }

    func updateUIView(_ view: MTKView, context: UIViewRepresentableContext<MetalPointCloudView>) {
        context.coordinator.parent = self
        view.transform = CGAffineTransform(rotationAngle: rotationAngle)
    }
}

final class MTKPointCloudCoordinator: MTKCoordinator<MetalPointCloudView> {
    override func preparePipelineAndDepthState() {
        guard let metalDevice = mtkView.device else { return }
        do {
            let library = MetalEnvironment.shared.metalLibrary
            let pipelineDescriptor = MTLRenderPipelineDescriptor()
            pipelineDescriptor.colorAttachments[0].pixelFormat = .bgra8Unorm
            pipelineDescriptor.vertexFunction = library.makeFunction(name: "pointCloudVertexShader")
            pipelineDescriptor.fragmentFunction = library.makeFunction(name: "pointCloudFragmentShader")
            pipelineDescriptor.depthAttachmentPixelFormat = .depth32Float
            pipelineState = try metalDevice.makeRenderPipelineState(descriptor: pipelineDescriptor)

            let depthDescriptor = MTLDepthStencilDescriptor()
            depthDescriptor.isDepthWriteEnabled = true
            depthDescriptor.depthCompareFunction = .less
            depthState = metalDevice.makeDepthStencilState(descriptor: depthDescriptor)
        } catch {
            print("Failed to create point cloud pipeline: \(error)")
        }
    }

    private func calcPMVMatrix(viewSize: CGSize) -> matrix_float4x4 {
        let safeHeight = max(Float(viewSize.height), 1.0)
        let aspect = max(Float(viewSize.width), 1.0) / safeHeight
        let projection = makePerspectiveMatrixProjection(
            fovyRadians: Float.pi / 3.0,
            aspect: aspect,
            nearZ: 10.0,
            farZ: 15000.0
        )

        var orientationOrig = simd_float4x4()
        orientationOrig.columns.0 = [0, -1, 0, 0]
        orientationOrig.columns.1 = [-1, 0, 0, 0]
        orientationOrig.columns.2 = [0, 0, 1, 0]
        orientationOrig.columns.3 = [0, 0, 0, 1]

        let pivotZ: Float = 1500.0
        var toPivot = matrix_identity_float4x4
        toPivot.columns.3 = [0, 0, -pivotZ, 1]

        let rotY = matrix_float4x4(simd_quatf(angle: parent.yaw, axis: SIMD3<Float>(0, 1, 0)))
        let rotX = matrix_float4x4(simd_quatf(angle: parent.pitch, axis: SIMD3<Float>(1, 0, 0)))

        var fromPivot = matrix_identity_float4x4
        fromPivot.columns.3 = [0, 0, pivotZ / max(parent.zoom, 0.25), 1]

        return projection * fromPivot * rotX * rotY * toPivot * orientationOrig
    }

    override func draw(in view: MTKView) {
        guard let depthTexture = parent.capturedData.depth,
              let colorY = parent.capturedData.colorY,
              let colorCbCr = parent.capturedData.colorCbCr,
              let pipelineState,
              let drawable = view.currentDrawable,
              let commandBuffer = metalCommandQueue.makeCommandBuffer(),
              let passDescriptor = view.currentRenderPassDescriptor,
              let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: passDescriptor) else {
            return
        }

        let depthRes = simd_float2(Float(depthTexture.width), Float(depthTexture.height))
        let refDims = parent.capturedData.cameraReferenceDimensions
        let scaleX = max(Float(refDims.width), 1.0) / max(depthRes.x, 1.0)
        let scaleY = max(Float(refDims.height), 1.0) / max(depthRes.y, 1.0)

        var intrinsics = parent.capturedData.cameraIntrinsics
        intrinsics[0][0] /= scaleX
        intrinsics[1][1] /= scaleY
        intrinsics[2][0] /= scaleX
        intrinsics[2][1] /= scaleY

        var pmv = calcPMVMatrix(viewSize: view.drawableSize)
        var minDepth = parent.minDepth
        var maxDepth = parent.maxDepth

        encoder.setDepthStencilState(depthState)
        encoder.setRenderPipelineState(pipelineState)
        encoder.setVertexTexture(depthTexture, index: 0)
        encoder.setVertexTexture(colorY, index: 1)
        encoder.setVertexTexture(colorCbCr, index: 2)
        encoder.setVertexBytes(&pmv, length: MemoryLayout<matrix_float4x4>.stride, index: 0)
        encoder.setVertexBytes(&intrinsics, length: MemoryLayout<matrix_float3x3>.stride, index: 1)
        encoder.setFragmentBytes(&minDepth, length: MemoryLayout<Float>.stride, index: 0)
        encoder.setFragmentBytes(&maxDepth, length: MemoryLayout<Float>.stride, index: 1)
        encoder.drawPrimitives(type: .point, vertexStart: 0, vertexCount: depthTexture.width * depthTexture.height)
        encoder.endEncoding()

        commandBuffer.present(drawable)
        commandBuffer.commit()
    }
}

private func makePerspectiveMatrixProjection(fovyRadians: Float, aspect: Float, nearZ: Float, farZ: Float) -> simd_float4x4 {
    let yProj: Float = 1.0 / tanf(fovyRadians * 0.5)
    let xProj: Float = yProj / aspect
    let zProj: Float = farZ / (farZ - nearZ)
    return simd_float4x4(
        SIMD4<Float>(xProj, 0, 0, 0),
        SIMD4<Float>(0, yProj, 0, 0),
        SIMD4<Float>(0, 0, zProj, 1.0),
        SIMD4<Float>(0, 0, -zProj * nearZ, 0)
    )
}
