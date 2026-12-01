# iLiDAR — Real-Time iPhone LiDAR + RGB-D Streaming

**iLiDAR** turns an iPhone Pro / iPad Pro into a low-latency, plug-and-play RGB-D visual sensor. It streams synchronized RGB frames (`960×720` default, selectable `640×480` / `960×720` / `1920×1440`), `320×240` `Float16` LiDAR depth maps (bit-exact lossless Delta + Byte-Shuffle + LZ4 compression at ~1.1 MB/s @ 15 FPS), hardware presentation timestamps, and calibrated camera intrinsics over **USB (`iproxy`)** or **Wi-Fi (Bonjour auto-discovery)** directly into a 5-line Python SDK.

[Project Page](https://galaxywalk.github.io/project/ilidar/) · [MIT License](LICENSE.txt)

---

## Highlights

- **Pure Swift, Zero CocoaPods**: Built directly on Apple's native `AVFoundation`, `Metal`, `Compression` (`LZ4`), and `Network.framework`. Clone and build `iLiDAR.xcodeproj` immediately in Xcode.
- **Compact Atomic Frame Stream (`ILDR` v2)**: Every frame arrives as a single synchronized message containing JPEG RGB, bit-exact lossless Delta+Shuffle+LZ4 `Float16` depth (~2.7× smaller than raw), hardware nanosecond timestamp, and pre-scaled `3×3` intrinsics (`K_rgb`, `K_depth`).
- **USB Wired, Zero-Config Wi-Fi & Saved Servers**:
  - **Listen Mode (Default)**: iPhone listens on `:5678` and advertises `_ilidar._tcp` via Bonjour. Pull full-rate 30 FPS streams over a USB cable (`iproxy 5678 5678`) or auto-discover over Wi-Fi without typing IP addresses.
  - **Connect Mode**: Browse PC listeners via Bonjour or tap any saved server from your connection history.
- **Low-Latency Desktop Viewer (`--preview`)**: Decoupled background receiver thread with OpenCV (`cv2.imshow`) real-time viewer and center-point distance HUD.

---

## Quick Start

### 1. Build the iOS App (Xcode 15+ / iOS 16+)
1. Open `iLiDAR.xcodeproj` in Xcode on macOS (no `pod install` required).
2. Select your Apple Development team under **Signing & Capabilities**.
3. Build and run on a LiDAR-equipped iPhone Pro (iPhone 12 Pro or newer) or iPad Pro, and grant **Camera** and **Local Network** permissions.

### 2. Install the Python SDK
```bash
# Recommended: includes OpenCV for low-latency `--preview`
pip install -e ".[viz]"

# Or minimal headless SDK only:
pip install -e .
```

### 3. Stream Data in Python

```python
import ilidar

# Discovers iPhone via Bonjour on Wi-Fi first, then falls back to USB (127.0.0.1:5678)
with ilidar.stream() as stream:
    for frame in stream:
        rgb = frame.rgb              # (720, 960, 3) uint8 by default
        depth = frame.depth          # (240, 320) float32 in meters
        K_rgb = frame.K_rgb          # (3, 3) float32 intrinsics aligned to rgb
        K_depth = frame.K_depth      # (3, 3) float32 intrinsics aligned to depth
        pts, colors = frame.to_pointcloud(min_depth=0.2, max_depth=5.0)
        print(f"Frame {frame.frame_id} @ {frame.timestamp:.3f}s -> {len(pts)} 3D points")
```

### 4. CLI Usage (USB, Wi-Fi, Preview, Recording & Replay)

```bash
# Option A: Auto-discover iPhone over Wi-Fi (or pass explicit IP: `ilidar connect 192.168.1.42 --preview`)
ilidar connect --preview

# Option B: Ultra-low-latency wired USB streaming (requires libimobiledevice `iproxy`)
iproxy 5678 5678 &
ilidar connect --usb --preview --record ./recordings/run_01

# Option C: Run PC as server (select "Connect to PC" in the iPhone app)
ilidar listen --port 5678 --preview --record ./recordings/run_01

# Replay and inspect a recorded session offline
ilidar replay ./recordings/run_01
```

Offline Python replay yields the exact same `RGBDFrame` objects as live streaming:
```python
for frame in ilidar.load_recording("./recordings/run_01"):
    pts, colors = frame.to_pointcloud()
```

---

## Wire Protocol (`ILDR` v2)

All multi-byte integers and floats in headers are **big-endian**:

| Section | Size | Layout |
| :--- | :--- | :--- |
| **Envelope** | `16 B` | `magic="ILDR"` (`4B`), `version=2` (`u8`), `msg_type` (`u8`: `1`=Session JSON, `2`=RGBD Frame), `flags` (`u16`: bit0=`DEPTH_LZ4`, bit1=`DEPTH_SMOOTHED`), `header_len` (`u32`), `payload_len` (`u32`) |
| **RGBD Header** | `64 B` | `frame_id` (`u64`), `timestamp_ns` (`u64`), `rgb_w, rgb_h, depth_w, depth_h` (`4×u16`), `K_rgb` (`4×f32`: `fx, fy, cx, cy`), `K_depth` (`4×f32`: `fx, fy, cx, cy`), `rgb_size` (`u32`), `depth_size` (`u32`) |
| **RGBD Payload** | Variable | `rgb_jpeg` (`rgb_size` bytes) + `depth` (`depth_size` bytes: little-endian `float16` meters, raw or lossless Delta+Shuffle+LZ4 block) |
