"""Real-time TCP & native usbmuxd USB streaming, Bonjour discovery, and NPZ recording."""

from __future__ import annotations

import io
import json
import socket
import threading
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image
from zeroconf import IPVersion, ServiceBrowser, ServiceInfo, ServiceListener, Zeroconf

from .protocol import RGBDFrame, SessionInfo, StreamUnpacker
from .usbmux import (
    MuxAddress,
    USBMuxError,
    connect_usb_device,
    format_usb_troubleshooting,
)

BONJOUR_TYPE = "_ilidar._tcp.local."
DEFAULT_PORT = 5678
RECV_CHUNK_SIZE = 65536


@dataclass(slots=True, frozen=True)
class DiscoveredDevice:
    name: str
    host: str
    port: int


class _DiscoveryListener(ServiceListener):
    def __init__(self, first_event: threading.Event) -> None:
        self.devices: dict[str, DiscoveredDevice] = {}
        self._lock = threading.Lock()
        self._first_event = first_event

    def add_service(self, zc: Zeroconf, type_: str, name: str) -> None:
        self._resolve(zc, type_, name)

    def update_service(self, zc: Zeroconf, type_: str, name: str) -> None:
        self._resolve(zc, type_, name)

    def remove_service(self, zc: Zeroconf, type_: str, name: str) -> None:
        with self._lock:
            self.devices.pop(name, None)

    def _resolve(self, zc: Zeroconf, type_: str, name: str) -> None:
        info = zc.get_service_info(type_, name, timeout=1500)
        if info is None or info.port is None:
            return
        addrs = info.parsed_scoped_addresses(IPVersion.V4Only)
        if not addrs:
            return
        short_name = name.removesuffix(f".{type_}")
        device = DiscoveredDevice(name=short_name, host=addrs[0], port=int(info.port))
        with self._lock:
            self.devices[name] = device
        self._first_event.set()


def discover_devices(timeout: float = 2.5, first_only: bool = False) -> list[DiscoveredDevice]:
    """Discover iLiDAR peers on the local network via Bonjour/mDNS."""
    found_event = threading.Event()
    zc = Zeroconf(ip_version=IPVersion.V4Only)
    listener = _DiscoveryListener(found_event)
    browser = ServiceBrowser(zc, BONJOUR_TYPE, listener)
    try:
        if first_only:
            found_event.wait(timeout=timeout)
        else:
            found_event.wait(timeout=min(timeout, 0.5))
            threading.Event().wait(timeout=max(0.0, timeout - 0.5))
        return sorted(listener.devices.values(), key=lambda d: d.name)
    finally:
        browser.cancel()
        zc.close()


class _BonjourAdvertiser:
    """Advertises a PC listener via mDNS so the iPhone app can connect with one tap."""

    def __init__(self, port: int, service_name: str | None = None) -> None:
        self._port = port
        self._hostname = service_name or socket.gethostname().split(".")[0] or "iLiDAR-PC"
        self._zc: Zeroconf | None = None
        self._info: ServiceInfo | None = None

    def start(self) -> None:
        local_ip = _detect_lan_ipv4()
        if not local_ip:
            return
        zc: Zeroconf | None = None
        try:
            zc = Zeroconf(ip_version=IPVersion.V4Only)
            info = ServiceInfo(
                type_=BONJOUR_TYPE,
                name=f"{self._hostname}.{BONJOUR_TYPE}",
                addresses=[socket.inet_aton(local_ip)],
                port=self._port,
                server=f"{self._hostname}.local.",
            )
            zc.register_service(info, allow_name_change=True)
            self._zc = zc
            self._info = info
        except Exception:  # noqa: BLE001
            if zc is not None:
                zc.close()

    def stop(self) -> None:
        if self._zc is not None and self._info is not None:
            try:
                self._zc.unregister_service(self._info)
            except Exception:  # noqa: BLE001
                pass
            self._zc.close()
        self._zc = None
        self._info = None


def _detect_lan_ipv4() -> str | None:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            if not ip.startswith("127."):
                return ip
    except OSError:
        pass
    return None


class LiDARStream:
    """Iterable RGB-D frame stream supporting plug-and-play USB, Bonjour Wi-Fi, IP, and listen."""

    def __init__(
        self,
        host: str | None = None,
        port: int = DEFAULT_PORT,
        *,
        mode: Literal["auto", "connect", "usb", "listen"] = "auto",
        serial: str | None = None,
        timeout: float = 5.0,
        advertise: bool = True,
        mux_address: MuxAddress | None = None,
    ) -> None:
        if host is not None and mode == "auto":
            mode = "connect"
        self.host = host
        self.port = port
        self.mode = mode
        self.serial = serial
        self.timeout = timeout
        self.advertise = advertise
        self.mux_address = mux_address
        self.session_info: SessionInfo | None = None

        self._conn: socket.socket | None = None
        self._server_sock: socket.socket | None = None
        self._advertiser: _BonjourAdvertiser | None = None
        self._closed: bool = False

    @classmethod
    def usb(
        cls,
        port: int = DEFAULT_PORT,
        *,
        serial: str | None = None,
        timeout: float = 5.0,
        mux_address: MuxAddress | None = None,
    ) -> LiDARStream:
        """Connect directly over USB via native `usbmuxd` (macOS, Linux, and Windows)."""
        return cls(
            port=port,
            mode="usb",
            serial=serial,
            timeout=timeout,
            mux_address=mux_address,
        )

    def __enter__(self) -> LiDARStream:
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def open(self) -> None:
        if self._conn is not None:
            return
        self._closed = False

        if self.mode == "usb":
            self._conn = self._open_usb()
        elif self.mode == "connect":
            if not self.host:
                raise ValueError("host is required when mode='connect'")
            self._conn = self._dial(self.host, self.port, self.timeout)
        elif self.mode == "auto":
            self._conn = self._open_auto()
        elif self.mode == "listen":
            self._conn = self._open_listen()
        else:
            raise ValueError(f"Unsupported stream mode: {self.mode!r}")

    def close(self) -> None:
        self._closed = True
        if self._advertiser is not None:
            self._advertiser.stop()
            self._advertiser = None
        if self._conn is not None:
            try:
                self._conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                self._conn.close()
            except OSError:
                pass
            self._conn = None
        if self._server_sock is not None:
            try:
                self._server_sock.close()
            except OSError:
                pass
            self._server_sock = None

    def __iter__(self) -> Iterator[RGBDFrame]:
        self.open()
        assert self._conn is not None
        self._conn.settimeout(1.0)
        unpacker = StreamUnpacker()
        idle_ticks = 0
        warned_idle = False
        while not self._closed and self._conn is not None:
            try:
                chunk = self._conn.recv(RECV_CHUNK_SIZE)
            except TimeoutError:
                idle_ticks += 1
                if idle_ticks >= 4 and not warned_idle:
                    warned_idle = True
                    print(
                        "[!] Connected, waiting for RGB-D frames — make sure iLiDAR is in "
                        "foreground with 'Stream ON' (and update the iOS app if rebuilt)."
                    )
                continue
            except OSError:
                if self._closed:
                    break
                raise
            if not chunk:
                break
            for item in unpacker.feed(chunk):
                if isinstance(item, SessionInfo):
                    self.session_info = item
                else:
                    idle_ticks = 0
                    warned_idle = False
                    yield item

    def _open_usb(self) -> socket.socket:
        try:
            conn, dev = connect_usb_device(
                self.port,
                serial=self.serial,
                timeout=min(self.timeout, 2.5),
                mux_address=self.mux_address,
            )
            short_id = dev.serial[:8] if dev.serial else str(dev.device_id)
            self.host = f"usb:{short_id}"
            return conn
        except ConnectionRefusedError:
            raise
        except USBMuxError as mux_err:
            if self.serial is not None or self.mux_address is not None:
                msg = f"{mux_err}\n{format_usb_troubleshooting(self.port)}"
                raise USBMuxError(msg) from mux_err

        # Fallback for Xcode Simulator or manual localhost tunnel
        try:
            self.host = "127.0.0.1"
            return self._dial("127.0.0.1", self.port, timeout=0.6)
        except OSError as exc:
            raise USBMuxError(format_usb_troubleshooting(self.port)) from exc

    def _open_auto(self) -> socket.socket:
        usb_refused: ConnectionRefusedError | None = None

        # 1. Check plug-and-play USB via native usbmuxd first (sub-10ms local IPC)
        try:
            conn, dev = connect_usb_device(
                self.port,
                serial=self.serial,
                timeout=0.3,
                mux_address=self.mux_address,
            )
            short_id = dev.serial[:8] if dev.serial else str(dev.device_id)
            self.host = f"usb:{short_id}"
            return conn
        except ConnectionRefusedError as exc:
            usb_refused = exc
        except OSError:
            pass

        # 2. Discover physical iPhone on LAN via Bonjour
        devices = discover_devices(timeout=min(self.timeout, 2.5), first_only=True)
        if devices:
            target = devices[0]
            self.host = target.host
            self.port = target.port
            return self._dial(target.host, target.port, self.timeout)

        # 3. Fall back to localhost (Xcode Simulator on 127.0.0.1)
        try:
            self.host = "127.0.0.1"
            return self._dial("127.0.0.1", self.port, timeout=0.5)
        except OSError:
            pass

        if usb_refused is not None:
            raise usb_refused

        raise TimeoutError(
            f"No iLiDAR device found via USB (usbmuxd), Bonjour Wi-Fi, or localhost:{self.port} "
            f"within {self.timeout:.1f}s. Pass the iPhone IP explicitly: `ilidar connect <IP>`."
        )

    def _open_listen(self) -> socket.socket:
        bind_host = self.host or "0.0.0.0"
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((bind_host, self.port))
        srv.listen(1)
        srv.settimeout(0.5)
        self._server_sock = srv
        if self.advertise:
            self._advertiser = _BonjourAdvertiser(port=srv.getsockname()[1])
            self._advertiser.start()
        try:
            while not self._closed:
                try:
                    conn, _ = srv.accept()
                    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    return conn
                except TimeoutError:
                    continue
            raise OSError("Listener closed")
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _dial(host: str, port: int, timeout: float) -> socket.socket:
        conn = socket.create_connection((host, port), timeout=timeout)
        conn.settimeout(None)
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return conn


def stream(
    host: str | None = None,
    port: int = DEFAULT_PORT,
    *,
    mode: Literal["auto", "connect", "usb", "listen"] = "auto",
    serial: str | None = None,
    timeout: float = 5.0,
) -> LiDARStream:
    """Convenience entrypoint: `with ilidar.stream() as s: for frame in s: ...`."""
    return LiDARStream(host=host, port=port, mode=mode, serial=serial, timeout=timeout)


class SessionRecorder:
    """Compact per-frame NPZ recorder preserving JPEG + Float16 depth + calibrated intrinsics."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.frames_written = 0
        self._meta_written = False

    def write_session(self, info: SessionInfo | None) -> None:
        if self._meta_written or info is None:
            return
        meta_path = self.directory / "session.json"
        meta_path.write_text(json.dumps(asdict(info), indent=2), encoding="utf-8")
        self._meta_written = True

    def write_frame(self, frame: RGBDFrame) -> Path:
        if frame.rgb_jpeg is not None:
            jpeg_bytes = frame.rgb_jpeg
        else:
            buf = io.BytesIO()
            Image.fromarray(frame.rgb).save(buf, format="JPEG", quality=85)
            jpeg_bytes = buf.getvalue()

        out_path = self.directory / f"frame_{frame.frame_id:08d}.npz"
        np.savez_compressed(
            out_path,
            frame_id=np.uint64(frame.frame_id),
            timestamp_ns=np.uint64(frame.timestamp_ns),
            rgb_jpeg=np.frombuffer(jpeg_bytes, dtype=np.uint8),
            depth_f16=frame.depth.astype(np.float16),
            K_rgb=frame.K_rgb,
            K_depth=frame.K_depth,
            depth_smoothed=np.bool_(frame.depth_smoothed),
        )
        self.frames_written += 1
        return out_path


def load_recording(directory: str | Path) -> Iterator[RGBDFrame]:
    """Replay a recorded session directory as an iterator of `RGBDFrame` objects."""
    base = Path(directory)
    for path in sorted(base.glob("frame_*.npz")):
        with np.load(path, allow_pickle=False) as data:
            jpeg_bytes = data["rgb_jpeg"].tobytes()
            with Image.open(io.BytesIO(jpeg_bytes)) as img:
                rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
            yield RGBDFrame(
                frame_id=int(data["frame_id"]),
                timestamp_ns=int(data["timestamp_ns"]),
                rgb=rgb,
                depth=data["depth_f16"].astype(np.float32),
                K_rgb=data["K_rgb"].astype(np.float32),
                K_depth=data["K_depth"].astype(np.float32),
                depth_smoothed=bool(data["depth_smoothed"]),
                rgb_jpeg=jpeg_bytes,
            )
