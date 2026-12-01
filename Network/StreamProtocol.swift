import Compression
import Foundation
import simd

enum StreamProtocol {
    static let magic: [UInt8] = [0x49, 0x4C, 0x44, 0x52] // "ILDR"
    static let version: UInt8 = 2
    static let envelopeSize = 16
    static let frameHeaderSize = 64

    enum MessageType: UInt8 {
        case sessionInfo = 0x01
        case rgbdFrame = 0x02
        case heartbeat = 0x03
    }

    struct FrameFlags: OptionSet {
        let rawValue: UInt16
        static let depthLZ4 = FrameFlags(rawValue: 1 << 0)
        static let depthSmoothed = FrameFlags(rawValue: 1 << 1)
    }

    static func encodeSessionInfo(deviceName: String, sessionID: String) -> Data {
        let meta: [String: Any] = [
            "device": deviceName,
            "session_id": sessionID,
            "protocol": Int(version)
        ]
        let headerData = (try? JSONSerialization.data(withJSONObject: meta)) ?? Data()
        var packet = Data(capacity: envelopeSize + headerData.count)
        appendEnvelope(
            to: &packet,
            type: .sessionInfo,
            flags: [],
            headerLength: UInt32(headerData.count),
            payloadLength: 0
        )
        packet.append(headerData)
        return packet
    }

    static func encodeHeartbeat() -> Data {
        var packet = Data(capacity: envelopeSize)
        appendEnvelope(to: &packet, type: .heartbeat, flags: [], headerLength: 0, payloadLength: 0)
        return packet
    }

    static func encodeRGBDFrame(
        frameID: UInt64,
        timestampNs: UInt64,
        rgbWidth: UInt16,
        rgbHeight: UInt16,
        depthWidth: UInt16,
        depthHeight: UInt16,
        kRGB: SIMD4<Float>,
        kDepth: SIMD4<Float>,
        jpegData: Data,
        rawDepthData: Data,
        useLZ4: Bool,
        depthSmoothed: Bool
    ) -> Data {
        var flags: FrameFlags = depthSmoothed ? [.depthSmoothed] : []
        let depthPayload: Data
        if useLZ4, let compressed = compressLZ4Raw(rawDepthData) {
            depthPayload = compressed
            flags.insert(.depthLZ4)
        } else {
            depthPayload = rawDepthData
        }

        let payloadLength = jpegData.count + depthPayload.count
        var packet = Data(capacity: envelopeSize + frameHeaderSize + payloadLength)

        appendEnvelope(
            to: &packet,
            type: .rgbdFrame,
            flags: flags,
            headerLength: UInt32(frameHeaderSize),
            payloadLength: UInt32(payloadLength)
        )

        // 64-byte fixed binary frame header (big-endian)
        packet.appendUInt64BE(frameID)
        packet.appendUInt64BE(timestampNs)
        packet.appendUInt16BE(rgbWidth)
        packet.appendUInt16BE(rgbHeight)
        packet.appendUInt16BE(depthWidth)
        packet.appendUInt16BE(depthHeight)

        packet.appendFloat32BE(kRGB.x)
        packet.appendFloat32BE(kRGB.y)
        packet.appendFloat32BE(kRGB.z)
        packet.appendFloat32BE(kRGB.w)

        packet.appendFloat32BE(kDepth.x)
        packet.appendFloat32BE(kDepth.y)
        packet.appendFloat32BE(kDepth.z)
        packet.appendFloat32BE(kDepth.w)

        packet.appendUInt32BE(UInt32(jpegData.count))
        packet.appendUInt32BE(UInt32(depthPayload.count))

        packet.append(jpegData)
        packet.append(depthPayload)
        return packet
    }

    static func compressLZ4Raw(_ source: Data) -> Data? {
        guard !source.isEmpty else { return nil }
        let capacity = source.count
        var destination = Data(count: capacity)
        let written = source.withUnsafeBytes { srcRaw -> Int in
            guard let srcPtr = srcRaw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return 0 }
            return destination.withUnsafeMutableBytes { dstRaw -> Int in
                guard let dstPtr = dstRaw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return 0 }
                return compression_encode_buffer(dstPtr, capacity, srcPtr, source.count, nil, COMPRESSION_LZ4_RAW)
            }
        }
        guard written > 0 && written < source.count else { return nil }
        destination.count = written
        return destination
    }

    private static func appendEnvelope(
        to data: inout Data,
        type: MessageType,
        flags: FrameFlags,
        headerLength: UInt32,
        payloadLength: UInt32
    ) {
        data.append(contentsOf: magic)
        data.append(version)
        data.append(type.rawValue)
        data.appendUInt16BE(flags.rawValue)
        data.appendUInt32BE(headerLength)
        data.appendUInt32BE(payloadLength)
    }
}

private extension Data {
    mutating func appendUInt16BE(_ value: UInt16) {
        Swift.withUnsafeBytes(of: value.bigEndian) { append(contentsOf: $0) }
    }

    mutating func appendUInt32BE(_ value: UInt32) {
        Swift.withUnsafeBytes(of: value.bigEndian) { append(contentsOf: $0) }
    }

    mutating func appendUInt64BE(_ value: UInt64) {
        Swift.withUnsafeBytes(of: value.bigEndian) { append(contentsOf: $0) }
    }

    mutating func appendFloat32BE(_ value: Float) {
        Swift.withUnsafeBytes(of: value.bitPattern.bigEndian) { append(contentsOf: $0) }
    }
}
