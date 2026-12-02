"""Command-line interface for iLiDAR streaming, low-latency preview, discovery, and recording."""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .protocol import ProtocolError, RGBDFrame
from .stream import DEFAULT_PORT, LiDARStream, SessionRecorder, discover_devices, load_recording
from .usbmux import USBMuxError, list_usb_devices


def _colorize_depth_turbo(
    depth_m: np.ndarray, min_d: float = 0.1, max_d: float = 5.0
) -> np.ndarray:
    """Fast vectorized Jet/Turbo-like RGB colormap without Matplotlib overhead."""
    span = max(max_d - min_d, 1e-3)
    norm = np.clip((np.nan_to_num(depth_m, nan=0.0) - min_d) / span, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * norm - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * norm - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * norm - 1.0), 0.0, 1.0)
    mask = np.isfinite(depth_m) & (depth_m > 0.02)
    rgb = (np.stack((r, g, b), axis=-1) * 255.0).astype(np.uint8)
    rgb[~mask] = 0
    return rgb


def _compose_preview_canvas(frame: RGBDFrame, panel_height: int = 640) -> np.ndarray:
    """Compose upright [RGB | Depth] into a single (H, 2*W, 3) uint8 canvas in ~1.5 ms."""
    view = frame.upright()
    rh, rw, _ = view.rgb.shape
    panel_width = max(2, int(round(panel_height * (rw / max(rh, 1)))))

    rgb_resized = np.asarray(
        Image.fromarray(view.rgb).resize((panel_width, panel_height), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )
    depth_rgb = _colorize_depth_turbo(view.depth, min_d=0.1, max_d=5.0)
    depth_resized = np.asarray(
        Image.fromarray(depth_rgb).resize((panel_width, panel_height), Image.Resampling.NEAREST),
        dtype=np.uint8,
    )
    return np.hstack((rgb_resized, depth_resized))


class _LivePreview:
    """Low-latency desktop viewer using OpenCV (`cv2.imshow`) with Matplotlib fallback."""

    WINDOW_TITLE = "iLiDAR Live RGB-D (press Q / Esc to quit)"

    def __init__(self) -> None:
        self._cv2 = None
        self._plt = None
        self._fig = None
        self._im = None
        self._window_opened = False

        try:
            import cv2  # type: ignore[import-not-found]

            self._cv2 = cv2
        except ImportError:
            import matplotlib.pyplot as plt

            self._plt = plt

    def _ensure_open(self) -> None:
        if self._window_opened:
            return
        self._window_opened = True
        if self._cv2 is not None:
            self._cv2.namedWindow(self.WINDOW_TITLE, self._cv2.WINDOW_NORMAL)
        elif self._plt is not None:
            self._plt.ion()
            self._fig, ax = self._plt.subplots(figsize=(9, 6))
            if self._fig.canvas.manager is not None:
                self._fig.canvas.manager.set_window_title(self.WINDOW_TITLE)
            ax.axis("off")
            self._ax = ax
            self._fig.tight_layout(pad=0)
            self._plt.show(block=False)

    def _is_cv2_window_open(self) -> bool:
        assert self._cv2 is not None
        try:
            vis = self._cv2.getWindowProperty(self.WINDOW_TITLE, self._cv2.WND_PROP_VISIBLE)
            return bool(vis >= 1)
        except self._cv2.error:
            return False

    def render(self, frame: RGBDFrame, fps: float) -> bool:
        self._ensure_open()
        canvas_rgb = _compose_preview_canvas(frame)
        dh, dw = frame.depth.shape
        center_d = float(frame.depth[dh // 2, dw // 2])
        center_str = f"{center_d:.2f}m" if (np.isfinite(center_d) and center_d > 0) else "--"

        if self._cv2 is not None:
            cv2 = self._cv2
            bgr = cv2.cvtColor(canvas_rgb, cv2.COLOR_RGB2BGR)
            hud = f"#{frame.frame_id}  {fps:.1f} FPS  Center: {center_str}"
            cv2.putText(
                bgr, hud, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 128), 2, cv2.LINE_AA
            )
            cv2.imshow(self.WINDOW_TITLE, bgr)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                return False
            return self._is_cv2_window_open()

        assert self._plt is not None and self._fig is not None
        if not self._plt.fignum_exists(self._fig.number):
            return False
        if self._im is None:
            self._im = self._ax.imshow(canvas_rgb)
        else:
            self._im.set_data(canvas_rgb)
        self._fig.canvas.draw_idle()
        self._plt.pause(0.001)
        return True

    def pump_idle(self) -> bool:
        if not self._window_opened:
            time.sleep(0.01)
            return True
        if self._cv2 is not None:
            key = self._cv2.waitKey(5) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                return False
            return self._is_cv2_window_open()
        if self._plt is not None and self._fig is not None:
            if not self._plt.fignum_exists(self._fig.number):
                return False
            self._plt.pause(0.005)
        return True

    def close(self) -> None:
        if not self._window_opened:
            return
        self._window_opened = False
        if self._cv2 is not None:
            try:
                self._cv2.destroyAllWindows()
            except self._cv2.error:
                pass
        elif self._plt is not None and self._fig is not None:
            self._plt.close(self._fig)


def _run_stream(
    stream_obj: LiDARStream,
    record_dir: str | None,
    max_frames: int | None,
    preview: bool,
) -> int:
    recorder = SessionRecorder(record_dir) if record_dir else None

    if not preview:
        return _run_headless(stream_obj, recorder, record_dir, max_frames)

    # Decoupled receiver thread + latest-frame mailbox so GUI never stalls TCP recv
    lock = threading.Lock()
    latest_frame: RGBDFrame | None = None
    latest_fps: float = 0.0
    stop_event = threading.Event()
    worker_error: list[BaseException] = []

    def _receiver_loop() -> None:
        nonlocal latest_frame, latest_fps
        count = 0
        window_start = time.monotonic()
        window_frames = 0
        try:
            with stream_obj as s:
                print(f"Connected to {s.host or 'peer'}:{s.port} — streaming...")
                for frame in s:
                    if stop_event.is_set():
                        break
                    if recorder is not None:
                        recorder.write_session(s.session_info)
                        recorder.write_frame(frame)

                    count += 1
                    window_frames += 1
                    now = time.monotonic()
                    elapsed = now - window_start
                    if elapsed >= 0.5:
                        fps_val = window_frames / elapsed
                        window_start = now
                        window_frames = 0
                        valid = frame.depth[np.isfinite(frame.depth) & (frame.depth > 0)]
                        d_min = float(valid.min()) if valid.size else 0.0
                        d_max = float(valid.max()) if valid.size else 0.0
                        print(
                            f"[{count:06d}] RGB={frame.rgb.shape[1]}x{frame.rgb.shape[0]} "
                            f"Depth={frame.depth.shape[1]}x{frame.depth.shape[0]} "
                            f"range=[{d_min:.2f}m..{d_max:.2f}m] fps={fps_val:.1f}"
                        )
                    else:
                        fps_val = latest_fps

                    with lock:
                        latest_frame = frame
                        latest_fps = fps_val

                    if max_frames is not None and count >= max_frames:
                        break
        except BaseException as exc:  # noqa: BLE001
            if not stop_event.is_set():
                worker_error.append(exc)
        finally:
            stop_event.set()

    worker = threading.Thread(target=_receiver_loop, daemon=True)
    worker.start()

    viewer = _LivePreview()
    last_rendered_id = -1
    try:
        while True:
            with lock:
                frame_to_draw = latest_frame
                fps_to_draw = latest_fps
            if frame_to_draw is not None and frame_to_draw.frame_id != last_rendered_id:
                last_rendered_id = frame_to_draw.frame_id
                if not viewer.render(frame_to_draw, fps_to_draw):
                    stop_event.set()
                    break
            elif stop_event.is_set():
                break
            else:
                if not viewer.pump_idle():
                    stop_event.set()
                    break
    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        stop_event.set()
        stream_obj.close()
        viewer.close()
        worker.join(timeout=1.5)

    if worker_error and not isinstance(worker_error[0], KeyboardInterrupt):
        return _print_connection_error(worker_error[0], stream_obj)

    if recorder is not None and record_dir is not None:
        print(f"Saved {recorder.frames_written} frames to {Path(record_dir).resolve()}")
    return 0


def _print_connection_error(exc: BaseException, stream_obj: LiDARStream) -> int:
    if isinstance(exc, ConnectionRefusedError):
        target = f"{stream_obj.host or 'device'}:{stream_obj.port}"
        print(f"\n[!] Connection refused by {target}.", file=sys.stderr)
        print(
            "    Check the top-left badge on the iLiDAR app:\n"
            "    1. Make sure iLiDAR is in the foreground and shows `LISTEN <IP>:5678`.\n"
            "    2. If Config -> Mode is `Connect to PC` (badge `IDLE`), switch back\n"
            "       to `Listen (USB / Auto)` or run `ilidar listen --preview` on Mac.",
            file=sys.stderr,
        )
        return 1
    if isinstance(exc, ProtocolError):
        print(f"\n[!] Stream protocol error: {exc}", file=sys.stderr)
        return 1
    if isinstance(exc, (TimeoutError, OSError)):
        print(f"\n[!] Network error: {exc}", file=sys.stderr)
        return 1
    raise exc


def _run_headless(
    stream_obj: LiDARStream,
    recorder: SessionRecorder | None,
    record_dir: str | None,
    max_frames: int | None,
) -> int:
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
    except (OSError, ProtocolError) as exc:
        return _print_connection_error(exc, stream_obj)

    if recorder is not None and record_dir is not None:
        print(f"Saved {recorder.frames_written} frames to {Path(record_dir).resolve()}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ilidar", description="iLiDAR RGB-D Stream CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_connect = sub.add_parser("connect", help="Pull stream from iPhone (USB or Wi-Fi)")
    p_connect.add_argument("host", nargs="?", default=None, help="iPhone IP (omit for auto/USB)")
    p_connect.add_argument(
        "--usb", action="store_true", help="Connect over USB via native usbmuxd (no iproxy needed)"
    )
    p_connect.add_argument(
        "--serial", default=None, help="Optional iPhone UDID/serial prefix for USB selection"
    )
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

    p_disc = sub.add_parser("discover", help="Scan USB (usbmuxd) and LAN (Bonjour) for iPhones")
    p_disc.add_argument("--timeout", type=float, default=3.0)

    p_replay = sub.add_parser("replay", help="Inspect a recorded session directory")
    p_replay.add_argument("directory", help="Path to recorded session directory")

    args = parser.parse_args(argv)

    if args.command == "discover":
        try:
            usb_devs = list_usb_devices(timeout=1.0)
        except USBMuxError:
            usb_devs = []
        lan_devs = discover_devices(timeout=args.timeout)
        if not usb_devs and not lan_devs:
            print("No iLiDAR devices discovered over USB or local network.")
            return 1
        for udev in usb_devs:
            print(f"[USB]\t{udev.serial or udev.device_id}\t(device_id={udev.device_id})")
        for dev in lan_devs:
            print(f"[Wi-Fi]\t{dev.name}\t{dev.host}:{dev.port}")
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
            s = LiDARStream.usb(port=args.port, serial=args.serial, timeout=args.timeout)
            print(f"Connecting over native USB (usbmuxd, port {args.port})...")
        elif args.host:
            s = LiDARStream(host=args.host, port=args.port, mode="connect", timeout=args.timeout)
            print(f"Connecting to {args.host}:{args.port}...")
        else:
            s = LiDARStream(
                port=args.port, mode="auto", serial=args.serial, timeout=args.timeout
            )
            print("Searching USB (usbmuxd), Bonjour Wi-Fi, and localhost...")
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
