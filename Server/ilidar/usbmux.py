"""Cross-platform native usbmuxd client for macOS, Linux, and Windows (zero iproxy)."""

from __future__ import annotations

import os
import plistlib
import socket
import struct
import sys
import time
from dataclasses import dataclass

HEADER_STRUCT = struct.Struct("<IIII")  # length, version, message, tag
PROTO_VERSION_PLIST = 1
MSG_PLIST = 8

DEFAULT_UNIX_SOCKET = "/var/run/usbmuxd"
DEFAULT_WINDOWS_ADDR = ("127.0.0.1", 27015)

MuxAddress = str | tuple[str, int]


class USBMuxError(OSError):
    """Raised when usbmuxd daemon communication or USB device lookup fails."""


@dataclass(slots=True, frozen=True)
class USBMuxDevice:
    device_id: int
    serial: str
    connection_type: str = "USB"
    product_id: int = 0


def resolve_usbmuxd_address(override: MuxAddress | None = None) -> MuxAddress:
    """Resolve the platform-appropriate usbmuxd socket address.

    - Respects `USBMUXD_SOCKET_ADDRESS` (`host:port`, `TCP:host:port`, `UNIX:/path`, or `/path`).
    - Windows (`win32`): defaults to TCP `127.0.0.1:27015` (Apple Mobile Device Service).
    - macOS & Linux: defaults to Unix socket `/var/run/usbmuxd`.
    """
    if override is not None:
        return override

    env = os.environ.get("USBMUXD_SOCKET_ADDRESS", "").strip()
    if env:
        if env.upper().startswith("TCP:"):
            env = env[4:]
        elif env.upper().startswith("UNIX:"):
            return env[5:]

        # Avoid misparsing Windows drive paths like C:\path\sock as host:port
        is_windows_drive = len(env) >= 2 and env[1] == ":" and env[0].isalpha()
        if ":" in env and not is_windows_drive:
            host, _, port_str = env.rpartition(":")
            if host and port_str.isdigit():
                return (host.strip("[]"), int(port_str))
        return env

    if sys.platform == "win32":
        return DEFAULT_WINDOWS_ADDR
    return DEFAULT_UNIX_SOCKET


def _open_mux_socket(address: MuxAddress, timeout: float) -> socket.socket:
    if isinstance(address, tuple):
        sock = socket.create_connection(address, timeout=timeout)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return sock

    af_unix = getattr(socket, "AF_UNIX", None)
    if af_unix is None:
        raise USBMuxError("AF_UNIX sockets are not supported on this platform")

    sock = socket.socket(af_unix, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        sock.connect(address)
    except OSError as exc:
        sock.close()
        raise USBMuxError(f"Cannot connect to usbmuxd at {address}: {exc}") from exc
    return sock


def _recv_exact(sock: socket.socket, count: int) -> bytes:
    buf = bytearray()
    while len(buf) < count:
        chunk = sock.recv(count - len(buf))
        if not chunk:
            raise USBMuxError("Unexpected EOF from usbmuxd")
        buf.extend(chunk)
    return bytes(buf)


def _send_plist(sock: socket.socket, payload: dict, tag: int = 1) -> None:
    body = plistlib.dumps(payload, fmt=plistlib.FMT_XML)
    header = HEADER_STRUCT.pack(HEADER_STRUCT.size + len(body), PROTO_VERSION_PLIST, MSG_PLIST, tag)
    sock.sendall(header + body)


def _recv_plist(sock: socket.socket) -> dict:
    raw_header = _recv_exact(sock, HEADER_STRUCT.size)
    total_len, _version, msg_type, _tag = HEADER_STRUCT.unpack(raw_header)
    if total_len < HEADER_STRUCT.size or total_len > 4 * 1024 * 1024:
        raise USBMuxError(f"Invalid usbmuxd packet length: {total_len}")
    if msg_type != MSG_PLIST:
        raise USBMuxError(f"Unsupported usbmuxd message type: {msg_type}")
    body = _recv_exact(sock, total_len - HEADER_STRUCT.size)
    try:
        data = plistlib.loads(body)
    except plistlib.InvalidFileException as exc:
        raise USBMuxError(f"Malformed plist XML from usbmuxd: {exc}") from exc
    if not isinstance(data, dict):
        raise USBMuxError("Malformed plist response from usbmuxd")
    return data


def _parse_attached_device(entry: dict) -> USBMuxDevice | None:
    if entry.get("MessageType") != "Attached":
        return None
    props = entry.get("Properties") or {}
    conn_type = str(props.get("ConnectionType", "USB"))
    if conn_type != "USB":
        return None
    dev_id = entry.get("DeviceID", props.get("DeviceID"))
    if dev_id is None:
        return None
    serial = str(props.get("SerialNumber", ""))
    product_id = int(props.get("ProductID", 0))
    return USBMuxDevice(
        device_id=int(dev_id),
        serial=serial,
        connection_type=conn_type,
        product_id=product_id,
    )


def list_usb_devices(
    timeout: float = 1.5,
    mux_address: MuxAddress | None = None,
) -> list[USBMuxDevice]:
    """List USB-attached iOS devices via the system usbmuxd service."""
    addr = resolve_usbmuxd_address(mux_address)
    try:
        sock = _open_mux_socket(addr, timeout=timeout)
    except OSError as exc:
        raise USBMuxError(f"usbmuxd unavailable ({addr}): {exc}") from exc

    with sock:
        _send_plist(
            sock,
            {
                "MessageType": "ListDevices",
                "ClientVersionString": "ilidar-2.1",
                "ProgName": "ilidar",
                "kLibUSBMuxVersion": 3,
            },
            tag=1,
        )
        resp = _recv_plist(sock)

    if "DeviceList" in resp:
        devices = [
            dev
            for item in resp["DeviceList"]
            if isinstance(item, dict) and (dev := _parse_attached_device(item)) is not None
        ]
        return sorted(devices, key=lambda d: d.device_id)

    # Fallback for older usbmuxd implementations that only support Listen
    return _list_via_listen(addr, timeout=timeout)


def _list_via_listen(addr: MuxAddress, timeout: float) -> list[USBMuxDevice]:
    sock = _open_mux_socket(addr, timeout=timeout)
    devices: list[USBMuxDevice] = []
    with sock:
        _send_plist(
            sock,
            {
                "MessageType": "Listen",
                "ClientVersionString": "ilidar-2.1",
                "ProgName": "ilidar",
            },
            tag=2,
        )
        ack = _recv_plist(sock)
        if ack.get("MessageType") != "Result" or ack.get("Number") != 0:
            raise USBMuxError(f"usbmuxd Listen failed: {ack}")

        sock.settimeout(0.08)
        while True:
            try:
                msg = _recv_plist(sock)
            except (TimeoutError, OSError):
                break
            dev = _parse_attached_device(msg)
            if dev is not None:
                devices.append(dev)
    return sorted(devices, key=lambda d: d.device_id)


def connect_usb_device(
    port: int,
    *,
    serial: str | None = None,
    timeout: float = 2.5,
    mux_address: MuxAddress | None = None,
) -> tuple[socket.socket, USBMuxDevice]:
    """Open a direct USB tunnel to `port` on an attached iPhone without `iproxy`."""
    addr = resolve_usbmuxd_address(mux_address)
    deadline = time.monotonic() + max(0.05, timeout)

    devices: list[USBMuxDevice] = []
    while True:
        step_timeout = min(1.5, max(0.2, deadline - time.monotonic()))
        devices = list_usb_devices(timeout=step_timeout, mux_address=addr)
        if serial:
            needle = serial.lower()
            devices = [d for d in devices if d.serial.lower().startswith(needle)]
        if devices or time.monotonic() >= deadline:
            break
        time.sleep(0.15)

    if not devices:
        if serial:
            raise USBMuxError(f"No USB iOS device matching serial '{serial}' found via usbmuxd")
        raise USBMuxError("No USB-connected iPhone/iPad detected via usbmuxd")

    port_be = ((port << 8) & 0xFF00) | ((port >> 8) & 0x00FF)
    last_error: Exception | None = None

    for target in devices:
        sock = _open_mux_socket(addr, timeout=max(0.5, timeout))
        try:
            _send_plist(
                sock,
                {
                    "MessageType": "Connect",
                    "ClientVersionString": "ilidar-2.1",
                    "ProgName": "ilidar",
                    "DeviceID": target.device_id,
                    "PortNumber": port_be,
                },
                tag=3,
            )
            resp = _recv_plist(sock)
            if resp.get("MessageType") != "Result":
                raise USBMuxError(f"Unexpected usbmuxd Connect response: {resp}")
            code = int(resp.get("Number", -1))
            if code != 0:
                if code in (2, 3):
                    raise ConnectionRefusedError(
                        f"USB device {target.serial or target.device_id} refused TCP port {port}"
                    )
                raise USBMuxError(f"usbmuxd Connect failed with error code {code}")

            sock.settimeout(None)
            return sock, target
        except (ConnectionRefusedError, USBMuxError) as exc:
            sock.close()
            last_error = exc
        except BaseException:
            sock.close()
            raise

    assert last_error is not None
    raise last_error


def format_usb_troubleshooting(port: int) -> str:
    """Return concise OS-specific USB setup guidance for Windows, Linux, and macOS."""
    if sys.platform == "win32":
        return (
            "USB connection failed on Windows:\n"
            "  1. Install 'Apple Devices' (or iTunes) from Microsoft Store so Apple Mobile\n"
            "     Device Service runs on 127.0.0.1:27015.\n"
            f"  2. Plug in iPhone via USB, tap 'Trust This Computer', and open iLiDAR (:{port})."
        )
    if sys.platform.startswith("linux"):
        return (
            "USB connection failed on Linux:\n"
            "  1. Install usbmuxd (`sudo apt install usbmuxd`) and plug in your iPhone via USB.\n"
            f"  2. Unlock iPhone, tap 'Trust This Computer', and keep iLiDAR open (:{port}).\n"
            "  (WSL2 tip: set `USBMUXD_SOCKET_ADDRESS=<host_ip>:27015` or forward USB via usbipd.)"
        )
    return (
        "USB connection failed on macOS:\n"
        f"  1. Plug in iPhone via USB, tap 'Trust This Computer', and keep iLiDAR open (:{port})."
    )
