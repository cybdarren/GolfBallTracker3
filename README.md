# GolfBallTracker3

Real-time **golf ball detection and tracking** on a **Raspberry Pi 5** with the
**AI HAT+ 2 (Hailo-10H, 40 TOPS)** and **Camera Module 3**.

The tracker is a **native C++ application** that talks to the Hailo-10H through
the **HailoRT C++ API directly — no GStreamer, no TAPPAS** — for low latency.
A YOLOv8n model is trained on Google Colab and compiled to a Hailo `.hef` with
the Dataflow Compiler. This is a C++ rewrite of an earlier Python project, built
for speed.

> 📖 **Full end-to-end guide:** [MANUAL.md](MANUAL.md) · **Project overview:** [CLAUDE.md](CLAUDE.md)

---

## Features

- Native **libcamera** capture → **HailoRT** inference → tracking → OpenCV draw
- On-device **NMS** (YOLOv8) — the app reads decoded detections, no manual decode
- Lightweight **SORT-style tracker** (constant-velocity + greedy IoU, stable IDs)
- **HDMI display** mode with fading **trajectory trails** and an optional
  **grass-border overlay**
- **TCP H.264 stream** mode (software x264 via `ffmpeg`) → view with `ffplay`
- Trained and compiled with the **latest Hailo 5.5 stack** (installed from the
  Developer Zone, not the Raspberry Pi apt metapackage)

## Pipeline

```
libcamera (RGB888)                 [src/camera.cpp]
  → resize 416, BGR→RGB            [src/main.cpp]
  → HailoRT InferModel + on-device NMS → detections   [src/hailo_infer.cpp]
  → SORT-lite tracker (stable IDs)                     [src/tracker.cpp]
  → draw boxes / IDs / FPS / trails                    [src/drawer.cpp]
  → display window (+optional grass border) | TCP H.264 stream
                                     [src/display_output.cpp | src/stream_output.cpp]
```

## Repository layout

| Path | Purpose | Language |
|------|---------|----------|
| `src/` | the tracker application | **C++** |
| `CMakeLists.txt` | build (OpenCV + libcamera + libhailort) | — |
| `training/` | dataset subset + Colab YOLOv8n training (→ ONNX) | Python |
| `compile/` | Dataflow Compiler flow (ONNX → `.hef`, `hailo10h`) | Python |
| `scripts/` | deploy to Pi, build on Pi, systemd service | bash |
| `ImageSurround/` | grass border PNG for `display --border` | asset |
| `MANUAL.md` | full setup/train/compile/deploy/run guide | docs |

## Quick start

The workflow spans three machines — see **[MANUAL.md](MANUAL.md)** for each step.

```bash
# 1. (dev machine) make the dataset subset, then train on Colab -> best.onnx
python training/make_small_dataset.py

# 2. (WSL2 / x86-64 Linux) compile the model with the Hailo DFC 5.5
python3 compile/make_calib_set.py --images Data/Golf_Ball/Detection/JPEGImages
python3 compile/compile_hef.py --onnx best.onnx --calib compile/calib_set.npy --out best.hef

# 3. (dev machine) deploy + build on the Pi
bash scripts/deploy_to_pi.sh <pi-ip>

# 4. (Pi) run
~/golf_ball_tracker/build/golf_ball_tracker display --trail 5
~/golf_ball_tracker/build/golf_ball_tracker display --border --trail 5
~/golf_ball_tracker/build/golf_ball_tracker stream --port 5000   # ffplay tcp://<pi-ip>:5000
```

## Requirements

- **Raspberry Pi 5** + AI HAT+ 2 (Hailo-10H) + Camera Module 3
- **HailoRT 5.5** + PCIe driver on the Pi (from the Hailo Developer Zone)
- **Hailo Dataflow Compiler 5.5** on x86-64 Linux / WSL2 (x86-only; not the Pi)
- Build deps on the Pi: `cmake g++ libcamera-dev libopencv-dev ffmpeg`

## Notes

- The C++ app builds and runs **only on the aarch64 Pi** (that's where
  `libhailort` and `libcamera` live).
- The Raspberry Pi 5 has **no hardware H.264 encoder**, so stream mode encodes
  in software.
- Two spots to verify on first build (both documented in `MANUAL.md`): the DFC
  end-node names for your ONNX, and the libcamera colour order.
