from __future__ import annotations

import plistlib
import re
import socket
import threading
from pathlib import Path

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
    encode_heartbeat,
    encode_rgbd_frame,
    encode_session_info,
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

    stream_bytes = (
        encode_session_info("iPhone 15 Pro", "20261201_120000")
        + encode_heartbeat()
        + encode_rgbd_frame(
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
    )

    if use_lz4:
        # Delta + Byte-Shuffle + LZ4 shrinks 150 KB real LiDAR depth down to ~55 KB
        depth_payload_len = len(stream_bytes) - (
            len(encode_session_info("iPhone 15 Pro", "20261201_120000"))
            + len(encode_heartbeat())
            + 16
            + 64
            + len(rgb_jpeg)
        )
        assert depth_payload_len < 60 * 1024

    # Feed in tiny irregular 37-byte chunks to verify TCP stream reassembly
    unpacker = StreamUnpacker()
    events: list[SessionInfo | RGBDFrame] = []
    step = 37
    for idx in range(0, len(stream_bytes), step):
        events.extend(unpacker.feed(stream_bytes[idx : idx + step]))

    assert len(events) == 2
    info, frame = events
    assert isinstance(info, SessionInfo)
    assert info.device == "iPhone 15 Pro"
    assert info.session_id == "20261201_120000"

    assert isinstance(frame, RGBDFrame)
    assert frame.frame_id == 42
    assert frame.timestamp == pytest.approx(123.456789)
    assert frame.depth_smoothed is True
    assert frame.rgb.shape == (1440, 1920, 3)
    assert frame.depth.shape == (240, 320)
    assert np.array_equal(frame.depth.astype(np.float16), depth_f16)
    np.testing.assert_allclose(np.diag(frame.K_depth)[:2], [236.6667, 236.6667], rtol=1e-5)


def test_invalid_magic_raises() -> None:
    unpacker = StreamUnpacker()
    with pytest.raises(ProtocolError, match="Invalid stream magic"):
        unpacker.feed(b"BAD!" + b"\x00" * 16)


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

    # 1. Pull mode (iPhone acting as NWListener, PC pulls via LiDARStream)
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

    # 2. Listen mode (PC listens, iPhone connects and pushes)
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

    # Every .swift and .metal file in iLiDAR/ and Network/ must be referenced in Sources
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
