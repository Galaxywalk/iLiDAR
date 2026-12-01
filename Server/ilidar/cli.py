"""Command-line interface for iLiDAR streaming, live preview, discovery, and recording."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from .protocol import RGBDFrame
from .stream import DEFAULT_PORT, LiDARStream, SessionRecorder, discover_devices, load_recording


class _LivePreview:
    """Lightweight side-by-side Matplotlib viewer (imported lazily when --preview is enabled)."""

    def __init__(self) -> None:
        import matplotlib.pyplot as plt

        self._plt = plt
        plt.ion()
        self._fig, (self._ax_rgb, self._ax_depth) = plt.subplots(1, 2, figsize=(11, 4.8))
        if self._fig.canvas.manager is not None:
            self._fig.canvas.manager.set_window_title("iLiDAR Live RGB-D Stream")
        self._im_rgb = None
        self._im_depth = None
        plt.show(block=False)

    def update(self, frame: RGBDFrame) -> bool:
        if not self._plt.fignum_exists(self._fig.number):
            return False
        view = frame.upright()
        if self._im_rgb is None:
            self._im_rgb = self._ax_rgb.imshow(view.rgb)
            self._ax_rgb.set_title("RGB")
            self._ax_rgb.axis("off")
            self._im_depth = self._ax_depth.imshow(
                view.depth, cmap="plasma", vmin=0.1, vmax=5.0, interpolation="nearest"
            )
            self._ax_depth.set_title("LiDAR Depth (m)")
            self._ax_depth.axis("off")
            self._fig.colorbar(self._im_depth, ax=self._ax_depth, fraction=0.046, pad=0.04)
            self._fig.tight_layout()
        else:
            self._im_rgb.set_data(view.rgb)
            self._im_depth.set_data(view.depth)

        self._fig.canvas.draw_idle()
        self._plt.pause(0.001)
        return True

    def close(self) -> None:
        self._plt.close(self._fig)


def _run_stream(
    stream_obj: LiDARStream,
    record_dir: str | None,
    max_frames: int | None,
    preview: bool,
) -> int:
    recorder = SessionRecorder(record_dir) if record_dir else None
    viewer = _LivePreview() if preview else None
    count = 0
    window_start = time.monotonic()
    window_frames = 0

    try:
        with stream_obj as s:
            print(f"Connected to {s.host or 'peer'}:{s.port} — waiting for RGB-D frames...")
            for frame in s:
                if recorder is not None:
                    recorder.write_session(s.session_info)
                    recorder.write_frame(frame)

                if viewer is not None and not viewer.update(frame):
                    break

                count += 1
                window_frames += 1
                now = time.monotonic()
                elapsed = now - window_start
                if elapsed >= 1.0 or count == 1:
                    fps = window_frames / max(elapsed, 1e-3) if count > 1 else 0.0
                    valid = frame.depth[np.isfinite(frame.depth) & (frame.depth > 0)]
                    d_min = float(valid.min()) if valid.size else 0.0
                    d_max = float(valid.max()) if valid.size else 0.0
                    device_str = f" [{s.session_info.device}]" if s.session_info else ""
                    print(
                        f"[{count:06d}]{device_str} "
                        f"RGB={frame.rgb.shape[1]}x{frame.rgb.shape[0]} "
                        f"Depth={frame.depth.shape[1]}x{frame.depth.shape[0]} "
                        f"range=[{d_min:.2f}m..{d_max:.2f}m] "
                        f"fps={fps:.1f}"
                    )
                    window_start = now
                    window_frames = 0

                if max_frames is not None and count >= max_frames:
                    break
    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        if viewer is not None:
            viewer.close()

    if recorder is not None:
        print(f"Saved {recorder.frames_written} frames to {Path(record_dir).resolve()}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ilidar", description="iLiDAR RGB-D Stream CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_connect = sub.add_parser("connect", help="Pull stream from iPhone (USB or Wi-Fi)")
    p_connect.add_argument("host", nargs="?", default=None, help="iPhone IP (omit for auto/USB)")
    p_connect.add_argument("--usb", action="store_true", help="Connect via localhost iproxy tunnel")
    p_connect.add_argument("--port", type=int, default=DEFAULT_PORT)
    p_connect.add_argument("--timeout", type=float, default=5.0)
    p_connect.add_argument("--preview", action="store_true", help="Open live RGB-D preview window")
    p_connect.add_argument("--record", default=None, help="Directory to record .npz frames")
    p_connect.add_argument("--max-frames", type=int, default=None)

    p_listen = sub.add_parser("listen", help="Listen on PC and advertise via Bonjour")
    p_listen.add_argument("--host", default="0.0.0.0")
    p_listen.add_argument("--port", type=int, default=DEFAULT_PORT)
    p_listen.add_argument("--no-bonjour", action="store_true")
    p_listen.add_argument("--preview", action="store_true", help="Open live RGB-D preview window")
    p_listen.add_argument("--record", default=None, help="Directory to record .npz frames")
    p_listen.add_argument("--max-frames", type=int, default=None)

    p_disc = sub.add_parser("discover", help="Scan LAN for iLiDAR devices via Bonjour")
    p_disc.add_argument("--timeout", type=float, default=3.0)

    p_replay = sub.add_parser("replay", help="Inspect a recorded session directory")
    p_replay.add_argument("directory", help="Path to recorded session directory")

    args = parser.parse_args(argv)

    if args.command == "discover":
        devices = discover_devices(timeout=args.timeout)
        if not devices:
            print("No iLiDAR devices discovered on local network.")
            return 1
        for dev in devices:
            print(f"{dev.name}\t{dev.host}:{dev.port}")
        return 0

    if args.command == "replay":
        total = 0
        for frame in load_recording(args.directory):
            total += 1
            if total == 1:
                pts, _ = frame.to_pointcloud()
                print(
                    f"First frame #{frame.frame_id}: RGB={frame.rgb.shape}, "
                    f"Depth={frame.depth.shape}, points={len(pts)}"
                )
        print(f"Total frames in {args.directory}: {total}")
        return 0

    if args.command == "connect":
        if args.usb:
            s = LiDARStream.usb(port=args.port, timeout=args.timeout)
            print(f"Connecting over USB (127.0.0.1:{args.port})...")
        elif args.host:
            s = LiDARStream(host=args.host, port=args.port, mode="connect", timeout=args.timeout)
            print(f"Connecting to {args.host}:{args.port}...")
        else:
            s = LiDARStream(port=args.port, mode="auto", timeout=args.timeout)
            print("Searching USB (127.0.0.1) and Bonjour LAN...")
        return _run_stream(s, args.record, args.max_frames, args.preview)

    if args.command == "listen":
        bonjour_state = "off" if args.no_bonjour else "on"
        print(f"Listening on {args.host}:{args.port} (Bonjour={bonjour_state})...")
        s = LiDARStream(
            host=args.host,
            port=args.port,
            mode="listen",
            advertise=not args.no_bonjour,
        )
        return _run_stream(s, args.record, args.max_frames, args.preview)

    return 1


if __name__ == "__main__":
    sys.exit(main())
