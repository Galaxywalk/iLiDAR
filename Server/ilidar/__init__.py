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

__all__ = [
    "DiscoveredDevice",
    "FrameFlags",
    "LiDARStream",
    "MsgType",
    "ProtocolError",
    "RGBDFrame",
    "SessionInfo",
    "SessionRecorder",
    "discover_devices",
    "load_recording",
    "stream",
]

__version__ = "2.0.0"
