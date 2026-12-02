"""ILDR v2 binary wire protocol encoder, decoder (HEVC + JPEG + LZ4), and RGBDFrame model."""

from __future__ import annotations

import io
import json
import struct
from dataclasses import dataclass
from enum import IntEnum, IntFlag

import av
import av.logging
import lz4.block
import numpy as np
from PIL import Image

av.logging.set_level(av.logging.ERROR)

MAGIC = b"ILDR"
PROTOCOL_VERSION = 2

ENVELOPE_STRUCT = struct.Struct(">4sBBHII")  # 16 bytes
FRAME_HEADER_STRUCT = struct.Struct(">QQHHHH8fII")  # 64 bytes


class ProtocolError(ValueError):
    """Raised when an invalid or unsupported ILDR stream packet is encountered."""


class MsgType(IntEnum):
    SESSION_INFO = 0x01
    RGBD_FRAME = 0x02


class FrameFlags(IntFlag):
    NONE = 0
    DEPTH_LZ4 = 1 << 0
    DEPTH_SMOOTHED = 1 << 1
    RGB_HEVC = 1 << 2
    RGB_KEYFRAME = 1 << 3


@dataclass(slots=True, frozen=True)
class SessionInfo:
    device: str
    session_id: str
    protocol: int = PROTOCOL_VERSION


@dataclass(slots=True)
class RGBDFrame:
    frame_id: int
    timestamp_ns: int
    rgb: np.ndarray  # (H, W, 3) uint8
    depth: np.ndarray  # (h, w) float32 in meters
    K_rgb: np.ndarray  # (3, 3) float32
    K_depth: np.ndarray  # (3, 3) float32
    depth_smoothed: bool = False
    rgb_jpeg: bytes | None = None

    @property
    def timestamp(self) -> float:
        """Hardware capture presentation timestamp in seconds."""
        return self.timestamp_ns * 1e-9

    def upright(self) -> RGBDFrame:
        """Rotate sensor-landscape buffers 90 deg clockwise into upright portrait coordinates."""
        rh, _rw, _ = self.rgb.shape
        dh, _dw = self.depth.shape
        k_rgb_rot = make_intrinsics_matrix(
            float(self.K_rgb[1, 1]),
            float(self.K_rgb[0, 0]),
            float((rh - 1) - self.K_rgb[1, 2]),
            float(self.K_rgb[0, 2]),
        )
        k_depth_rot = make_intrinsics_matrix(
            float(self.K_depth[1, 1]),
            float(self.K_depth[0, 0]),
            float((dh - 1) - self.K_depth[1, 2]),
            float(self.K_depth[0, 2]),
        )
        return RGBDFrame(
            frame_id=self.frame_id,
            timestamp_ns=self.timestamp_ns,
            rgb=np.ascontiguousarray(np.rot90(self.rgb, k=-1)),
            depth=np.ascontiguousarray(np.rot90(self.depth, k=-1)),
            K_rgb=k_rgb_rot,
            K_depth=k_depth_rot,
            depth_smoothed=self.depth_smoothed,
            rgb_jpeg=None,
        )

    def to_pointcloud(
        self,
        min_depth: float = 0.1,
        max_depth: float = 10.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Back-project depth map into colored 3D camera-frame points.

        Returns:
            points: (N, 3) float32 array in meters (+X right, +Y down, +Z forward).
            colors: (N, 3) uint8 RGB array aligned with each 3D point.
        """
        dh, dw = self.depth.shape
        rh, rw, _ = self.rgb.shape

        valid = np.isfinite(self.depth) & (self.depth >= min_depth) & (self.depth <= max_depth)
        vs, us = np.nonzero(valid)
        if vs.size == 0:
            return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint8)

        z = self.depth[vs, us]
        fx, fy = float(self.K_depth[0, 0]), float(self.K_depth[1, 1])
        cx, cy = float(self.K_depth[0, 2]), float(self.K_depth[1, 2])

        x = (us.astype(np.float32) - cx) * z / max(fx, 1e-6)
        y = (vs.astype(np.float32) - cy) * z / max(fy, 1e-6)
        points = np.stack((x, y, z), axis=-1).astype(np.float32, copy=False)

        rgb_u = np.clip((us.astype(np.float32) * (rw / dw)).astype(np.int32), 0, rw - 1)
        rgb_v = np.clip((vs.astype(np.float32) * (rh / dh)).astype(np.int32), 0, rh - 1)
        colors = self.rgb[rgb_v, rgb_u]
        return points, colors


class _HEVCDecoder:
    """Low-latency stateful Annex-B H.265/HEVC decoder backed by PyAV (bundled FFmpeg)."""

    def __init__(self) -> None:
        self._ctx: av.CodecContext | None = None
        self._size_wh: tuple[int, int] | None = None
        self._synced: bool = False

    def reset(self) -> None:
        self._ctx = None
        self._size_wh = None
        self._synced = False

    def _open_context(self, width: int, height: int) -> av.CodecContext:
        ctx = av.CodecContext.create("hevc", "r")
        ctx.thread_type = "SLICE"
        ctx.flags |= av.codec.context.Flags.low_delay
        ctx.open()
        self._ctx = ctx
        self._size_wh = (width, height)
        self._synced = True
        return ctx

    def decode(
        self,
        annexb_bytes: bytes,
        width: int,
        height: int,
        is_keyframe: bool,
    ) -> np.ndarray | None:
        if not annexb_bytes:
            return None

        if is_keyframe and self._size_wh not in (None, (width, height)):
            self.reset()

        if not self._synced:
            if not is_keyframe:
                return None

        had_existing_ctx = self._ctx is not None
        ctx = self._ctx if self._ctx is not None else self._open_context(width, height)

        try:
            frames = ctx.decode(av.Packet(annexb_bytes))
        except av.AVError:
            self.reset()
            if is_keyframe and had_existing_ctx:
                try:
                    fresh_ctx = self._open_context(width, height)
                    frames = fresh_ctx.decode(av.Packet(annexb_bytes))
                except av.AVError:
                    self.reset()
                    return None
            else:
                return None

        if not frames:
            return None
        return frames[-1].to_ndarray(format="rgb24")


def make_intrinsics_matrix(fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    return np.array(
        [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )


def encode_session_info(device: str, session_id: str) -> bytes:
    header = json.dumps(
        {"device": device, "session_id": session_id, "protocol": PROTOCOL_VERSION}
    ).encode("utf-8")
    envelope = ENVELOPE_STRUCT.pack(
        MAGIC,
        PROTOCOL_VERSION,
        MsgType.SESSION_INFO,
        0,
        len(header),
        0,
    )
    return envelope + header


def delta_shuffle_compress_lz4(depth_f16: np.ndarray) -> bytes | None:
    u16 = np.ascontiguousarray(depth_f16, dtype="<f2").view("<u2").ravel()
    if u16.size == 0:
        return None
    delta = np.empty_like(u16)
    delta[0] = u16[0]
    delta[1:] = u16[1:] - u16[:-1]
    shuffled = np.ascontiguousarray(delta.view(np.uint8).reshape(-1, 2).T).tobytes()
    compressed = lz4.block.compress(shuffled, store_size=False)
    if 0 < len(compressed) < len(shuffled):
        return compressed
    return None


def delta_unshuffle_decompress_lz4(compressed: bytes, word_count: int) -> np.ndarray:
    raw_len = word_count * 2
    try:
        shuffled = lz4.block.decompress(compressed, uncompressed_size=raw_len)
    except lz4.block.LZ4BlockError as exc:
        raise ProtocolError(f"Corrupt LZ4 depth block: {exc}") from exc
    if len(shuffled) != raw_len:
        raise ProtocolError(f"Depth byte count mismatch: expected={raw_len}, got={len(shuffled)}")
    delta_u8 = np.frombuffer(shuffled, dtype=np.uint8).reshape(2, word_count).T.copy()
    restored_u16 = np.cumsum(delta_u8.view("<u2"), dtype=np.uint16)
    return restored_u16.view("<f2")


def encode_rgbd_frame(
    *,
    frame_id: int,
    timestamp_ns: int,
    rgb_jpeg: bytes = b"",
    rgb_hevc: bytes | None = None,
    rgb_is_keyframe: bool = True,
    rgb_size_wh: tuple[int, int],
    depth_f16: np.ndarray,
    k_rgb: tuple[float, float, float, float],
    k_depth: tuple[float, float, float, float],
    use_lz4: bool = True,
    depth_smoothed: bool = False,
) -> bytes:
    if depth_f16.dtype != np.float16 or depth_f16.ndim != 2:
        raise ValueError("depth_f16 must be a 2D float16 numpy array")

    depth_h, depth_w = depth_f16.shape
    rgb_w, rgb_h = rgb_size_wh

    flags = FrameFlags.DEPTH_SMOOTHED if depth_smoothed else FrameFlags.NONE
    if rgb_hevc is not None:
        rgb_payload = rgb_hevc
        flags |= FrameFlags.RGB_HEVC
        if rgb_is_keyframe:
            flags |= FrameFlags.RGB_KEYFRAME
    else:
        rgb_payload = rgb_jpeg

    compressed = delta_shuffle_compress_lz4(depth_f16) if use_lz4 else None
    if compressed is not None:
        depth_payload = compressed
        flags |= FrameFlags.DEPTH_LZ4
    else:
        depth_payload = np.ascontiguousarray(depth_f16, dtype="<f2").tobytes()

    frame_header = FRAME_HEADER_STRUCT.pack(
        frame_id,
        timestamp_ns,
        rgb_w,
        rgb_h,
        depth_w,
        depth_h,
        *k_rgb,
        *k_depth,
        len(rgb_payload),
        len(depth_payload),
    )
    envelope = ENVELOPE_STRUCT.pack(
        MAGIC,
        PROTOCOL_VERSION,
        MsgType.RGBD_FRAME,
        int(flags),
        FRAME_HEADER_STRUCT.size,
        len(rgb_payload) + len(depth_payload),
    )
    return envelope + frame_header + rgb_payload + depth_payload


def decode_rgbd_frame(
    flags: FrameFlags,
    buf: bytes | bytearray,
    header_offset: int = 0,
    payload_len: int | None = None,
    hevc_decoder: _HEVCDecoder | None = None,
) -> RGBDFrame | None:
    (
        frame_id,
        timestamp_ns,
        rgb_w,
        rgb_h,
        depth_w,
        depth_h,
        fx_r,
        fy_r,
        cx_r,
        cy_r,
        fx_d,
        fy_d,
        cx_d,
        cy_d,
        rgb_size,
        depth_size,
    ) = FRAME_HEADER_STRUCT.unpack_from(buf, header_offset)

    if rgb_w == 0 or rgb_h == 0 or depth_w == 0 or depth_h == 0:
        raise ProtocolError(
            f"Invalid zero frame dimensions: rgb={(rgb_w, rgb_h)}, depth={(depth_w, depth_h)}"
        )

    if payload_len is not None and (rgb_size + depth_size) != payload_len:
        raise ProtocolError(
            f"Payload length mismatch: header={rgb_size + depth_size}, envelope={payload_len}"
        )

    p_start = header_offset + FRAME_HEADER_STRUCT.size
    rgb_end = p_start + rgb_size
    depth_end = rgb_end + depth_size

    rgb_bytes = bytes(buf[p_start:rgb_end])
    depth_bytes = bytes(buf[rgb_end:depth_end])

    word_count = depth_w * depth_h
    if flags & FrameFlags.DEPTH_LZ4:
        depth_f16 = delta_unshuffle_decompress_lz4(depth_bytes, word_count)
    else:
        expected_depth_bytes = word_count * 2
        if len(depth_bytes) != expected_depth_bytes:
            raise ProtocolError(
                f"Depth byte count mismatch: expected={expected_depth_bytes}, "
                f"got={len(depth_bytes)}"
            )
        depth_f16 = np.frombuffer(depth_bytes, dtype="<f2")

    depth = depth_f16.astype(np.float32).reshape((depth_h, depth_w))

    if flags & FrameFlags.RGB_HEVC:
        decoder = hevc_decoder if hevc_decoder is not None else _HEVCDecoder()
        decoded_rgb = decoder.decode(
            rgb_bytes,
            rgb_w,
            rgb_h,
            is_keyframe=bool(flags & FrameFlags.RGB_KEYFRAME),
        )
        if decoded_rgb is None:
            return None
        rgb = decoded_rgb
        saved_jpeg: bytes | None = None
    else:
        try:
            with Image.open(io.BytesIO(rgb_bytes)) as img:
                rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
        except OSError as exc:
            raise ProtocolError(f"Corrupt JPEG RGB payload: {exc}") from exc
        saved_jpeg = rgb_bytes

    if rgb.shape[0] != rgb_h or rgb.shape[1] != rgb_w:
        raise ProtocolError(
            f"Decoded RGB shape {rgb.shape[:2]} does not match header {(rgb_h, rgb_w)}"
        )

    return RGBDFrame(
        frame_id=frame_id,
        timestamp_ns=timestamp_ns,
        rgb=rgb,
        depth=depth,
        K_rgb=make_intrinsics_matrix(fx_r, fy_r, cx_r, cy_r),
        K_depth=make_intrinsics_matrix(fx_d, fy_d, cx_d, cy_d),
        depth_smoothed=bool(flags & FrameFlags.DEPTH_SMOOTHED),
        rgb_jpeg=saved_jpeg,
    )


class StreamUnpacker:
    """Zero-quadratic-copy incremental stream parser for ILDR v2 packets."""

    _COMPACT_THRESHOLD = 65536
    _MAX_PACKET_SIZE = 32 * 1024 * 1024  # 32 MB sanity bound

    def __init__(self) -> None:
        self._buf = bytearray()
        self._pos = 0
        self._hevc_decoder = _HEVCDecoder()

    def feed(self, chunk: bytes) -> list[SessionInfo | RGBDFrame]:
        if not chunk:
            return []
        self._buf.extend(chunk)
        out: list[SessionInfo | RGBDFrame] = []

        while True:
            available = len(self._buf) - self._pos
            if available < ENVELOPE_STRUCT.size:
                break

            magic, version, raw_type, raw_flags, header_len, payload_len = (
                ENVELOPE_STRUCT.unpack_from(self._buf, self._pos)
            )
            if magic != MAGIC:
                raise ProtocolError(f"Invalid stream magic: {magic!r}")
            if version != PROTOCOL_VERSION:
                raise ProtocolError(f"Unsupported protocol version: {version}")

            total_size = ENVELOPE_STRUCT.size + header_len + payload_len
            if total_size > self._MAX_PACKET_SIZE:
                raise ProtocolError(f"Packet exceeds maximum allowed size ({total_size} bytes)")
            if available < total_size:
                break

            h_start = self._pos + ENVELOPE_STRUCT.size
            p_start = h_start + header_len
            p_end = p_start + payload_len

            try:
                msg_type = MsgType(raw_type)
            except ValueError as exc:
                raise ProtocolError(f"Unknown message type: {raw_type:#x}") from exc
            flags = FrameFlags(raw_flags)

            if msg_type == MsgType.SESSION_INFO:
                self._hevc_decoder.reset()
                try:
                    meta = json.loads(self._buf[h_start:p_start].decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise ProtocolError(f"Corrupt SESSION_INFO JSON: {exc}") from exc
                out.append(
                    SessionInfo(
                        device=str(meta.get("device", "unknown")),
                        session_id=str(meta.get("session_id", "")),
                        protocol=int(meta.get("protocol", PROTOCOL_VERSION)),
                    )
                )
            elif msg_type == MsgType.RGBD_FRAME:
                if header_len != FRAME_HEADER_STRUCT.size:
                    raise ProtocolError(f"Invalid RGBD header size: {header_len}")
                frame = decode_rgbd_frame(
                    flags,
                    self._buf,
                    h_start,
                    payload_len,
                    hevc_decoder=self._hevc_decoder,
                )
                if frame is not None:
                    out.append(frame)

            self._pos = p_end

        if self._pos >= self._COMPACT_THRESHOLD or self._pos == len(self._buf):
            del self._buf[: self._pos]
            self._pos = 0

        return out
