from __future__ import annotations

import plistlib
import re
import socket
import sys
import threading
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest
from PIL import Image

import ilidar
from ilidar.cli import main as cli_main
from ilidar.protocol import (
    ENVELOPE_STRUCT,
    FRAME_HEADER_STRUCT,
    ProtocolError,
    RGBDFrame,
    SessionInfo,
    StreamUnpacker,
    encode_rgbd_frame,
    encode_session_info,
)
from ilidar.usbmux import (
    DEFAULT_UNIX_SOCKET,
    DEFAULT_WINDOWS_ADDR,
    HEADER_STRUCT,
    MSG_PLIST,
    PROTO_VERSION_PLIST,
    list_usb_devices,
    resolve_usbmuxd_address,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_DEPTH = REPO_ROOT / "Server" / "example_data" / "example_depth_data.bin"
EXAMPLE_RGB = REPO_ROOT / "Server" / "example_data" / "example_rgb_image.jpg"


@pytest.fixture(scope="module")
def sample_payloads() -> tuple[bytes, tuple[int, int], np.ndarray]:
    rgb_jpeg = EXAMPLE_RGB.read_bytes()
    with Image.open(EXAMPLE_RGB) as img:
        rgb_wh = img.size
    depth_f16 = np.frombuffer(EXAMPLE_DEPTH.read_bytes(), dtype="<f2").reshape((240, 320))
    return rgb_jpeg, rgb_wh, depth_f16


def _encode_annexb_hevc_sequence(
    width: int,
    height: int,
    num_frames: int,
) -> list[tuple[bytes, bool]]:
    enc = av.CodecContext.create("libx265", "w")
    enc.width = width
    enc.height = height
    enc.pix_fmt = "yuv420p"
    enc.time_base = Fraction(1, 30)
    enc.max_b_frames = 0
    enc.options = {
        "preset": "ultrafast",
        "tune": "zerolatency",
        "x265-params": "bframes=0:repeat-headers=1:keyint=30:log-level=error",
    }
    enc.open()

    out: list[tuple[bytes, bool]] = []
    for idx in range(num_frames):
        img = np.zeros((height, width, 3), dtype=np.uint8)
        img[..., 0] = (40 + idx * 45) % 255
        img[..., 1] = 120
        img[..., 2] = (200 - idx * 30) % 255
        vf = av.VideoFrame.from_ndarray(img, format="rgb24")
        vf.pts = idx
        if idx == 0:
            vf.pict_type = av.video.frame.PictureType.I
        pkts = enc.encode(vf)
        assert len(pkts) == 1
        out.append((bytes(pkts[0]), bool(pkts[0].is_keyframe or idx == 0)))
    return out


def test_wire_header_sizes() -> None:
    assert ENVELOPE_STRUCT.size == 16
    assert FRAME_HEADER_STRUCT.size == 64


@pytest.mark.parametrize("use_lz4", [True, False])
def test_protocol_roundtrip_and_fragmentation(
    sample_payloads: tuple[bytes, tuple[int, int], np.ndarray],
    use_lz4: bool,
) -> None:
    rgb_jpeg, rgb_wh, depth_f16 = sample_payloads
    k_rgb = (1420.0, 1420.0, 960.0, 720.0)
    k_depth = (236.6667, 236.6667, 160.0, 120.0)

    stream_bytes = encode_session_info("iPhone 15 Pro", "20261201_120000") + encode_rgbd_frame(
        frame_id=42,
        timestamp_ns=123_456_789_000,
        rgb_jpeg=rgb_jpeg,
        rgb_size_wh=rgb_wh,
        depth_f16=depth_f16,
        k_rgb=k_rgb,
        k_depth=k_depth,
        use_lz4=use_lz4,
        depth_smoothed=True,
    )

    if use_lz4:
        depth_payload_len = len(stream_bytes) - (
            len(encode_session_info("iPhone 15 Pro", "20261201_120000"))
            + 16
            + 64
            + len(rgb_jpeg)
        )
        assert depth_payload_len < 60 * 1024

    unpacker = StreamUnpacker()
    events: list[SessionInfo | RGBDFrame] = []
    step = 37
    for idx in range(0, len(stream_bytes), step):
        events.extend(unpacker.feed(stream_bytes[idx : idx + step]))

    assert len(events) == 2
    info, frame = events
    assert isinstance(info, SessionInfo)
    assert info.device == "iPhone 15 Pro"

    assert isinstance(frame, RGBDFrame)
    assert frame.frame_id == 42
    assert frame.timestamp == pytest.approx(123.456789)
    assert frame.depth_smoothed is True
    assert frame.rgb.shape == (1440, 1920, 3)
    assert frame.depth.shape == (240, 320)
    assert np.array_equal(frame.depth.astype(np.float16), depth_f16)


def test_hevc_streaming_keyframe_sync_and_resolution_switch(
    sample_payloads: tuple[bytes, tuple[int, int], np.ndarray],
    tmp_path: Path,
) -> None:
    _, _, depth_f16 = sample_payloads
    seq_640 = _encode_annexb_hevc_sequence(640, 480, 3)
    seq_960 = _encode_annexb_hevc_sequence(960, 720, 2)

    # 1. Orphan P-frame before first IDR keyframe is safely skipped without error
    orphan_pkt = encode_rgbd_frame(
        frame_id=99,
        timestamp_ns=1_000_000,
        rgb_hevc=seq_640[1][0],
        rgb_is_keyframe=False,
        rgb_size_wh=(640, 480),
        depth_f16=depth_f16,
        k_rgb=(480.0, 480.0, 320.0, 240.0),
        k_depth=(240.0, 240.0, 160.0, 120.0),
    )

    stream_bytes = orphan_pkt + b"".join(
        encode_rgbd_frame(
            frame_id=i + 1,
            timestamp_ns=(i + 1) * 33_333_333,
            rgb_hevc=annexb,
            rgb_is_keyframe=is_kf,
            rgb_size_wh=(640, 480),
            depth_f16=depth_f16,
            k_rgb=(480.0, 480.0, 320.0, 240.0),
            k_depth=(240.0, 240.0, 160.0, 120.0),
        )
        for i, (annexb, is_kf) in enumerate(seq_640)
    ) + b"".join(
        encode_rgbd_frame(
            frame_id=i + 4,
            timestamp_ns=(i + 4) * 33_333_333,
            rgb_hevc=annexb,
            rgb_is_keyframe=is_kf,
            rgb_size_wh=(960, 720),
            depth_f16=depth_f16,
            k_rgb=(720.0, 720.0, 480.0, 360.0),
            k_depth=(240.0, 240.0, 160.0, 120.0),
        )
        for i, (annexb, is_kf) in enumerate(seq_960)
    )

    unpacker = StreamUnpacker()
    frames = [x for x in unpacker.feed(stream_bytes) if isinstance(x, RGBDFrame)]
    assert [f.frame_id for f in frames] == [1, 2, 3, 4, 5]
    assert frames[0].rgb.shape == (480, 640, 3)
    assert frames[2].rgb.shape == (480, 640, 3)
    assert frames[3].rgb.shape == (720, 960, 3)
    assert np.array_equal(frames[4].depth.astype(np.float16), depth_f16)

    # Verify standalone per-frame NPZ recording works seamlessly on HEVC-decoded frames
    rec_dir = tmp_path / "hevc_rec"
    rec = ilidar.SessionRecorder(rec_dir)
    for f in frames[:2]:
        rec.write_frame(f)
    replayed = list(ilidar.load_recording(rec_dir))
    assert len(replayed) == 2
    assert replayed[0].rgb.shape == (480, 640, 3)


def test_hevc_same_resolution_reinit_and_corrupt_packet_recovery(
    sample_payloads: tuple[bytes, tuple[int, int], np.ndarray],
) -> None:
    _, _, depth_f16 = sample_payloads
    seq_a = _encode_annexb_hevc_sequence(640, 480, 2)
    seq_b = _encode_annexb_hevc_sequence(640, 480, 2)

    corrupt_hevc_kf = encode_rgbd_frame(
        frame_id=50,
        timestamp_ns=500_000_000,
        rgb_hevc=b"\x00\x00\x00\x01\x26\x01\xff\xff\xde\xad",
        rgb_is_keyframe=True,
        rgb_size_wh=(640, 480),
        depth_f16=depth_f16,
        k_rgb=(480.0, 480.0, 320.0, 240.0),
        k_depth=(240.0, 240.0, 160.0, 120.0),
    )

    stream_bytes = (
        b"".join(
            encode_rgbd_frame(
                frame_id=i + 1,
                timestamp_ns=(i + 1) * 33_333_333,
                rgb_hevc=annexb,
                rgb_is_keyframe=is_kf,
                rgb_size_wh=(640, 480),
                depth_f16=depth_f16,
                k_rgb=(480.0, 480.0, 320.0, 240.0),
                k_depth=(240.0, 240.0, 160.0, 120.0),
            )
            for i, (annexb, is_kf) in enumerate(seq_a)
        )
        + corrupt_hevc_kf
        + b"".join(
            encode_rgbd_frame(
                frame_id=i + 10,
                timestamp_ns=(i + 10) * 200_000_000,
                rgb_hevc=annexb,
                rgb_is_keyframe=is_kf,
                rgb_size_wh=(640, 480),
                depth_f16=depth_f16,
                k_rgb=(480.0, 480.0, 320.0, 240.0),
                k_depth=(240.0, 240.0, 160.0, 120.0),
            )
            for i, (annexb, is_kf) in enumerate(seq_b)
        )
    )

    unpacker = StreamUnpacker()
    frames = [x for x in unpacker.feed(stream_bytes) if isinstance(x, RGBDFrame)]
    assert [f.frame_id for f in frames] == [1, 2, 10, 11]


def test_usbmux_address_resolution_windows_linux_macos(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("USBMUXD_SOCKET_ADDRESS", raising=False)
    monkeypatch.setattr(sys, "platform", "win32")
    assert resolve_usbmuxd_address() == DEFAULT_WINDOWS_ADDR

    monkeypatch.setattr(sys, "platform", "linux")
    assert resolve_usbmuxd_address() == DEFAULT_UNIX_SOCKET

    monkeypatch.setattr(sys, "platform", "darwin")
    assert resolve_usbmuxd_address() == DEFAULT_UNIX_SOCKET

    monkeypatch.setenv("USBMUXD_SOCKET_ADDRESS", "192.168.50.1:27015")
    assert resolve_usbmuxd_address() == ("192.168.50.1", 27015)

    monkeypatch.setenv("USBMUXD_SOCKET_ADDRESS", "TCP:127.0.0.1:27015")
    assert resolve_usbmuxd_address() == ("127.0.0.1", 27015)

    # Windows drive path must not be misparsed as host:port
    monkeypatch.setenv("USBMUXD_SOCKET_ADDRESS", r"C:\ProgramData\usbmuxd.sock")
    assert resolve_usbmuxd_address() == r"C:\ProgramData\usbmuxd.sock"


def test_cross_platform_usbmuxd_list_and_stream_tunnel(
    sample_payloads: tuple[bytes, tuple[int, int], np.ndarray],
) -> None:
    rgb_jpeg, rgb_wh, depth_f16 = sample_payloads
    wire_payload = encode_session_info("iPhone 16 Pro USB", "usb_sess") + encode_rgbd_frame(
        frame_id=7,
        timestamp_ns=70_000_000,
        rgb_jpeg=rgb_jpeg,
        rgb_size_wh=rgb_wh,
        depth_f16=depth_f16,
        k_rgb=(1440.0, 1440.0, 960.0, 720.0),
        k_depth=(240.0, 240.0, 160.0, 120.0),
    )

    # Mock TCP usbmuxd server (matches Windows 127.0.0.1:27015 & TCP USBMUXD_SOCKET_ADDRESS)
    mux_srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    mux_srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    mux_srv.bind(("127.0.0.1", 0))
    mux_srv.listen(4)
    mux_addr = ("127.0.0.1", mux_srv.getsockname()[1])
    observed_connect_ports: list[int] = []
    stop_mux = threading.Event()

    def _send_mux_plist(conn: socket.socket, body_dict: dict, tag: int) -> None:
        raw = plistlib.dumps(body_dict, fmt=plistlib.FMT_XML)
        hdr = HEADER_STRUCT.pack(HEADER_STRUCT.size + len(raw), PROTO_VERSION_PLIST, MSG_PLIST, tag)
        conn.sendall(hdr + raw)

    def _mux_worker() -> None:
        mux_srv.settimeout(0.2)
        while not stop_mux.is_set():
            try:
                conn, _ = mux_srv.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            with conn:
                hdr = conn.recv(HEADER_STRUCT.size)
                if len(hdr) < HEADER_STRUCT.size:
                    continue
                total_len, _ver, _msg, tag = HEADER_STRUCT.unpack(hdr)
                req = plistlib.loads(conn.recv(total_len - HEADER_STRUCT.size))
                mtype = req.get("MessageType")
                if mtype == "ListDevices":
                    _send_mux_plist(
                        conn,
                        {
                            "DeviceList": [
                                {
                                    "DeviceID": 3,
                                    "MessageType": "Attached",
                                    "Properties": {
                                        "ConnectionType": "Network",
                                        "SerialNumber": "WIFI-IGNORED",
                                    },
                                },
                                {
                                    "DeviceID": 4,
                                    "MessageType": "Attached",
                                    "Properties": {
                                        "ConnectionType": "USB",
                                        "SerialNumber": "IPAD-IDLE-0001",
                                        "ProductID": 0x12A8,
                                    },
                                },
                                {
                                    "DeviceID": 5,
                                    "MessageType": "Attached",
                                    "Properties": {
                                        "ConnectionType": "USB",
                                        "SerialNumber": "00008130-ABCDEF123456",
                                        "ProductID": 0x12A8,
                                    },
                                },
                            ]
                        },
                        tag,
                    )
                elif mtype == "Connect":
                    raw_port_be = int(req["PortNumber"])
                    port_host = ((raw_port_be << 8) & 0xFF00) | ((raw_port_be >> 8) & 0x00FF)
                    observed_connect_ports.append(port_host)
                    if req["DeviceID"] == 5 and port_host == 5678:
                        _send_mux_plist(conn, {"MessageType": "Result", "Number": 0}, tag)
                        conn.sendall(wire_payload)
                    else:
                        _send_mux_plist(conn, {"MessageType": "Result", "Number": 3}, tag)

    worker = threading.Thread(target=_mux_worker, daemon=True)
    worker.start()
    try:
        devs = list_usb_devices(mux_address=mux_addr)
        assert [d.device_id for d in devs] == [4, 5]

        # Device 4 refuses :5678; client automatically falls through to Device 5
        with ilidar.LiDARStream.usb(port=5678, mux_address=mux_addr) as s:
            frames = list(s)
            assert s.host == "usb:00008130"
            assert s.session_info is not None
            assert s.session_info.device == "iPhone 16 Pro USB"
            assert [f.frame_id for f in frames] == [7]
            assert observed_connect_ports == [5678, 5678]

        with pytest.raises(ConnectionRefusedError):
            with ilidar.LiDARStream.usb(port=9999, mux_address=mux_addr):
                pass
    finally:
        stop_mux.set()
        mux_srv.close()
        worker.join(timeout=2.0)


def test_protocol_bounds_and_corrupt_packet_guards() -> None:
    unpacker = StreamUnpacker()
    with pytest.raises(ProtocolError, match="Invalid stream magic"):
        unpacker.feed(b"BAD!" + b"\x00" * 16)

    oversized = ENVELOPE_STRUCT.pack(b"ILDR", 2, 2, 0, 64, 64 * 1024 * 1024)
    with pytest.raises(ProtocolError, match="exceeds maximum"):
        StreamUnpacker().feed(oversized)

    bad_type = ENVELOPE_STRUCT.pack(b"ILDR", 2, 0x7F, 0, 0, 0)
    with pytest.raises(ProtocolError, match="Unknown message type"):
        StreamUnpacker().feed(bad_type)

    corrupt_jpeg_hdr = FRAME_HEADER_STRUCT.pack(
        1, 1000, 16, 16, 4, 4, 10.0, 10.0, 8.0, 8.0, 5.0, 5.0, 2.0, 2.0, 4, 32
    )
    corrupt_pkt = (
        ENVELOPE_STRUCT.pack(b"ILDR", 2, 2, 0, 64, 36)
        + corrupt_jpeg_hdr
        + b"NOTJ"
        + (b"\x00" * 32)
    )
    with pytest.raises(ProtocolError, match="Corrupt JPEG"):
        StreamUnpacker().feed(corrupt_pkt)


def test_listen_mode_interruptible_close() -> None:
    s = ilidar.LiDARStream(host="127.0.0.1", port=0, mode="listen", advertise=False)
    err: list[BaseException] = []

    def _wait_open() -> None:
        try:
            s.open()
        except BaseException as exc:  # noqa: BLE001
            err.append(exc)

    t = threading.Thread(target=_wait_open, daemon=True)
    t.start()
    threading.Event().wait(0.15)
    s.close()
    t.join(timeout=1.5)
    assert not t.is_alive()
    assert len(err) == 1


def test_pointcloud_backprojection(
    sample_payloads: tuple[bytes, tuple[int, int], np.ndarray],
) -> None:
    rgb_jpeg, rgb_wh, depth_f16 = sample_payloads
    pkt = encode_rgbd_frame(
        frame_id=1,
        timestamp_ns=1_000_000_000,
        rgb_jpeg=rgb_jpeg,
        rgb_size_wh=rgb_wh,
        depth_f16=depth_f16,
        k_rgb=(1440.0, 1440.0, 960.0, 720.0),
        k_depth=(240.0, 240.0, 160.0, 120.0),
    )
    (frame,) = [x for x in StreamUnpacker().feed(pkt) if isinstance(x, RGBDFrame)]
    points, colors = frame.to_pointcloud(min_depth=0.5, max_depth=3.0)
    assert points.ndim == 2 and points.shape[1] == 3
    assert colors.shape == points.shape and colors.dtype == np.uint8
    assert np.all((points[:, 2] >= 0.5) & (points[:, 2] <= 3.0))

    upright = frame.upright()
    assert upright.rgb.shape == (1920, 1440, 3)
    assert upright.depth.shape == (320, 240)
    pts_up, _ = upright.to_pointcloud(min_depth=0.5, max_depth=3.0)
    assert pts_up.shape == points.shape
    np.testing.assert_allclose(
        np.sort(np.linalg.norm(pts_up, axis=1)),
        np.sort(np.linalg.norm(points, axis=1)),
        rtol=1e-5,
    )


def test_tcp_pull_and_listen_modes_plus_recording(
    sample_payloads: tuple[bytes, tuple[int, int], np.ndarray],
    tmp_path: Path,
) -> None:
    rgb_jpeg, rgb_wh, depth_f16 = sample_payloads
    wire_payload = encode_session_info("iPhone Test", "sess_01") + b"".join(
        encode_rgbd_frame(
            frame_id=i,
            timestamp_ns=i * 33_333_333,
            rgb_jpeg=rgb_jpeg,
            rgb_size_wh=rgb_wh,
            depth_f16=depth_f16,
            k_rgb=(1440.0, 1440.0, 960.0, 720.0),
            k_depth=(240.0, 240.0, 160.0, 120.0),
        )
        for i in range(1, 4)
    )

    iphone_srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    iphone_srv.bind(("127.0.0.1", 0))
    iphone_srv.listen(1)
    port = iphone_srv.getsockname()[1]

    def _serve_once() -> None:
        conn, _ = iphone_srv.accept()
        with conn:
            conn.sendall(wire_payload)
        iphone_srv.close()

    t = threading.Thread(target=_serve_once, daemon=True)
    t.start()

    rec_dir = tmp_path / "rec"
    recorder = ilidar.SessionRecorder(rec_dir)
    with ilidar.stream("127.0.0.1", port=port) as s:
        frames = list(s)
        assert s.session_info is not None
        assert s.session_info.device == "iPhone Test"
        recorder.write_session(s.session_info)
        for f in frames:
            recorder.write_frame(f)
    t.join(timeout=2.0)

    assert [f.frame_id for f in frames] == [1, 2, 3]
    replayed = list(ilidar.load_recording(rec_dir))
    assert len(replayed) == 3
    np.testing.assert_allclose(replayed[0].depth, frames[0].depth)
    assert cli_main(["replay", str(rec_dir)]) == 0

    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.bind(("127.0.0.1", 0))
    listen_port = probe.getsockname()[1]
    probe.close()

    def _push_client() -> None:
        for _ in range(20):
            try:
                with socket.create_connection(("127.0.0.1", listen_port), timeout=0.5) as cli:
                    cli.sendall(wire_payload)
                return
            except OSError:
                threading.Event().wait(0.05)

    t_cli = threading.Thread(target=_push_client, daemon=True)
    t_cli.start()
    with ilidar.LiDARStream(
        host="127.0.0.1", port=listen_port, mode="listen", advertise=False
    ) as s:
        pushed_frames = list(s)
    t_cli.join(timeout=2.0)
    assert [f.frame_id for f in pushed_frames] == [1, 2, 3]


def test_xcode_project_and_plist_integrity() -> None:
    plist_path = REPO_ROOT / "iLiDAR" / "Info.plist"
    with plist_path.open("rb") as f:
        plist = plistlib.load(f)

    assert "_ilidar._tcp" in plist["NSBonjourServices"]
    assert plist["NSCameraUsageDescription"]
    assert plist["NSLocalNetworkUsageDescription"]
    assert plist["UISupportedInterfaceOrientations"] == ["UIInterfaceOrientationPortrait"]

    pbx_text = (REPO_ROOT / "iLiDAR.xcodeproj" / "project.pbxproj").read_text(encoding="utf-8")
    assert "Pods" not in pbx_text
    assert "Bridging-Header" not in pbx_text
    assert "CocoaAsyncSocket" not in pbx_text

    expected_sources = {
        p.name
        for folder in ("Network", "iLiDAR")
        for ext in ("*.swift", "*.metal")
        for p in (REPO_ROOT / folder).rglob(ext)
    }
    referenced_in_sources = set(
        re.findall(r"/\* ([^*]+\.(?:swift|metal)) in Sources \*/", pbx_text)
    )
    assert expected_sources == referenced_in_sources
