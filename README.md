# iLiDAR — Real-Time iPhone LiDAR + RGB-D Streaming

**iLiDAR** turns an iPhone Pro or iPad Pro into a low-latency, plug-and-play RGB-D sensor for robotics and 3D vision. It streams hardware-synchronized RGB images (`640×480` / `960×720` / `1920×1440`), bit-exact lossless `320×240` `Float16` LiDAR depth maps, presentation timestamps, and pre-scaled camera intrinsics over **wired USB (`iproxy`)** or **Wi-Fi (Bonjour auto-discovery)** directly into the **`ilidar` CLI and Python SDK**.

[Project Page](https://galaxywalk.github.io/project/ilidar/) · [MIT License](LICENSE.txt)

---

## What's New in v2

- **One-Command `ilidar` Toolchain**: Launch live streaming, a decoupled OpenCV RGB-D viewer (`--preview`), `.npz` recording (`--record`), LAN discovery, and offline replay from a single CLI or a 5-line Python API.
- **Wired USB & Zero-Config Wi-Fi**:
  - **USB Wired (`iproxy`)**: Tunnel TCP over Lightning / USB-C for sub-millisecond jitter, zero Wi-Fi interference, full `1920×1440 @ 30 FPS` throughput, and simultaneous device charging.
  - **Dual Network Modes**: **Listen Mode** (default — iPhone listens on `:5678` and advertises `_ilidar._tcp` via Bonjour; PC connects without typing IPs) and **Connect Mode** (PC runs `ilidar listen`; iPhone connects via Bonjour or **Saved Servers**).
- **Atomic `ILDR` v2 Protocol & Lossless Depth Codec**: Each RGB-D pair is sent as one atomic packet carrying nanosecond `CMSampleBuffer` timestamps, pre-scaled `K_rgb` & `K_depth`, Metal hardware JPEG, and **Delta + Byte-Shuffle + LZ4** `Float16` depth (`150 KB` raw → `~55 KB`, ~2.7× smaller, 100% bit-exact). Bounded 2-frame backpressure prevents latency buildup on slow links.
- **Pure Swift, Zero CocoaPods (+ Simulator Mode)**: Built solely on Apple's native `AVFoundation`, `Metal`, `Compression`, and `Network.framework`. Open `iLiDAR.xcodeproj` directly—no `pod install`—and test end-to-end without hardware using the synthetic 30 FPS iOS Simulator stream.

---

## Quick Start

### 1. Build & Launch the iOS App (Xcode 15+ / iOS 16+)
1. Open `iLiDAR.xcodeproj` in Xcode on macOS (no CocoaPods required).
2. Select your Apple Development team under **Signing & Capabilities**.
3. Run on a [LiDAR-equipped iPhone Pro / iPad Pro](https://support.apple.com/en-us/102468#:~:text=Use%20the%20Measure%20app%20with%20a%20Pro%20device) (iPhone 12 Pro or newer)—or on the **iOS Simulator** for synthetic testing—and allow **Camera** and **Local Network** access.
4. Keep the app in the foreground; by default it starts in **`LISTEN <IP>:5678`** mode with **`Stream ON`**.

### 2. Install the `ilidar` Toolchain (Python 3.10+)
```bash
pip install -e ".[viz]"   # Includes OpenCV / Matplotlib for `ilidar ... --preview`
# Or minimal headless SDK only: pip install -e .
```

### 3. Stream from the Command Line

**Option A — Wi-Fi Auto-Discovery (Zero IP Setup)**
```bash
ilidar connect --preview                        # Auto-discovers iPhone via Bonjour
ilidar connect 192.168.1.42 --preview           # Or connect to an explicit IP
ilidar discover                                 # List iLiDAR devices on the LAN
```

**Option B — Wired USB Connection (Recommended for 30 FPS / High-Res / Long Captures)**

Install `iproxy` (`brew install libimobiledevice` on macOS, or `sudo apt install libimobiledevice-utils usbmuxd` on Ubuntu), plug in the iPhone via USB, and run:
```bash
iproxy 5678 5678 &
ilidar connect --usb --preview --record ./recordings/run_01
```

**Option C — PC as Server & Offline Replay**
```bash
# Switch iPhone Config -> Mode to "Connect to PC", then tap your PC under Connection:
ilidar listen --port 5678 --preview --record ./recordings/run_01

# Inspect a recorded session offline:
ilidar replay ./recordings/run_01
```

### 4. Stream & Replay in Python
```python
import ilidar

# Auto-discovers Wi-Fi (Bonjour) first, then falls back to USB/Simulator (127.0.0.1:5678).
# For dedicated wired USB without Bonjour scan: ilidar.stream(mode="usb")
with ilidar.stream() as s:
    for frame in s:
        rgb = frame.rgb              # (720, 960, 3) uint8 by default (sensor-landscape)
        depth = frame.depth          # (240, 320) float32 in meters
        K_rgb, K_depth = frame.K_rgb, frame.K_depth  # (3, 3) float32 intrinsics
        pts, colors = frame.to_pointcloud(min_depth=0.2, max_depth=5.0)

        portrait = frame.upright()   # Optional: 90° CW portrait RGB/depth + rotated K

# Offline replay yields identical RGBDFrame objects:
for frame in ilidar.load_recording("./recordings/run_01"):
    pts, colors = frame.to_pointcloud()
```

> **Recording Format (`--record`)**: Saves `session.json` (`device`, `session_id`, `protocol`) plus per-frame `frame_%08d.npz` files (`frame_id`, `timestamp_ns`, `rgb_jpeg` raw JPEG `uint8[]`, `depth_f16` `(240, 320) float16` meters, `K_rgb`, `K_depth`, `depth_smoothed`), which can also be read directly via `np.load()` without installing `ilidar`.

---

## Bandwidth & Preset Guide

Configure **RGB Resolution**, **Frame Rate (`1–30 FPS`)**, **RGB JPEG Quality (`0.20–0.90`)**, and **Depth Smoothing** live in the app under **Config → Stream Encoding**. Live throughput (`FPS · MB/s`) is shown in the top-left HUD.

| Preset / Scenario | RGB Resolution | JPEG Quality | RGB Size | Frame Size (RGB + Depth) | FPS | Sustained Bandwidth | Recommended Link |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Low Bandwidth** (Weak Wi-Fi / telemetry) | `640×480` | `0.35` | ~15 KB | ~70 KB | 10 | **~0.7 MB/s** (~6 Mbps) | 2.4 / 5 GHz Wi-Fi |
| **Balanced (App Default)** | `960×720` | `0.45` | ~25–30 KB | ~80–85 KB | 15 | **~1.2 MB/s** (~10 Mbps) | 5 GHz Wi-Fi / USB |
| **Smooth Tracking** (VIO / real-time SLAM) | `960×720` | `0.45` | ~25–30 KB | ~80–85 KB | 30 | **~2.4 MB/s** (~20 Mbps) | Good 5 GHz Wi-Fi / USB |
| **High-Res Mapping** (3D reconstruction) | `1920×1440` | `0.50` | ~110–130 KB | ~165–185 KB | 15 | **~2.6 MB/s** (~21 Mbps) | 5 GHz Wi-Fi / USB |
| **Full Fidelity** (Dense dataset capture) | `1920×1440` | `0.80` | ~300–350 KB | ~355–405 KB | 30 | **~11 MB/s** (~90 Mbps) | **Wired USB (`iproxy`)** |

- **Lossless Depth Floor**: Native LiDAR depth is always `320×240` `Float16` (`150 KB` raw), compressed losslessly via Delta + Byte-Shuffle + LZ4 to **~50–60 KB/frame** regardless of RGB resolution. Enabling **Smooth** (temporal-spatial depth filtering, ON by default) slightly reduces noise and compressed size.
- **Graceful Backpressure**: At most 2 frames are kept in flight on the socket; if network throughput drops below the target rate, excess frames are dropped at capture time rather than queuing multi-second lag.

---

## Wire Protocol (`ILDR` v2)

All multi-byte header fields are **big-endian**:

| Section | Size | Layout |
| :--- | :--- | :--- |
| **Envelope** | `16 B` | `magic="ILDR"` (`4B`), `version=2` (`u8`), `msg_type` (`u8`: `1`=Session JSON, `2`=RGBD Frame), `flags` (`u16`: bit0=`DEPTH_LZ4` [Delta+Shuffle+LZ4], bit1=`DEPTH_SMOOTHED`), `header_len` (`u32`), `payload_len` (`u32`) |
| **RGBD Header** | `64 B` | `frame_id` (`u64`), `timestamp_ns` (`u64`), `rgb_w, rgb_h, depth_w, depth_h` (`4×u16`), `K_rgb` (`4×f32`: `fx, fy, cx, cy`), `K_depth` (`4×f32`: `fx, fy, cx, cy`), `rgb_size` (`u32`), `depth_size` (`u32`) |
| **RGBD Payload** | Variable | `rgb_jpeg` (`rgb_size` B) + `depth` (`depth_size` B: little-endian `float16` meters, raw or UInt16-Delta + Byte-Shuffle + raw-LZ4 block) |

---

## Reference & License

- Built upon the [Apple Official Depth Camera Example](https://developer.apple.com/documentation/avfoundation/additional_data_capture/capturing_depth_using_the_lidar_camera).
- Released under the [MIT License](LICENSE.txt).
