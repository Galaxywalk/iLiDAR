"""iLiDAR Python SDK — Real-time synchronized RGB-D streaming from iPhone."""

from .protocol import FrameFlags, MsgType, ProtocolError, RGBDFrame, SessionInfo
from .stream import (
    DiscoveredDevice,
    LiDARStream,
    SessionRecorder,
    discover_devices,
    load_recording,
    stream,
)
from .usbmux import USBMuxDevice, USBMuxError, list_usb_devices

__all__ = [
    "DiscoveredDevice",
    "FrameFlags",
    "LiDARStream",
    "MsgType",
    "ProtocolError",
    "RGBDFrame",
    "SessionInfo",
    "SessionRecorder",
    "USBMuxDevice",
    "USBMuxError",
    "discover_devices",
    "list_usb_devices",
    "load_recording",
    "stream",
]

__version__ = "2.1.0"
