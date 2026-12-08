# GolfBallTracker3 — Project Guide

Real-time golf ball detection and tracking on a **Raspberry Pi 5 + AI HAT+ 2
(Hailo-10H, 40 TOPS)** with Camera Module 3. A YOLOv8n model is trained on
Colab, compiled to a Hailo `.hef`, and run by a **native C++ tracker** that uses
the **HailoRT C++ API directly (no GStreamer/TAPPAS)** for speed.

This is a C++ reimplementation of the Python project in
`C:\Microchip\GolfBallTracker2`. The full end-to-end procedure (Pi setup →
train → compile → deploy → run) is in **[MANUAL.md](MANUAL.md)**.

## Language split
- **C++** (`src/`): the final tracker only — libcamera capture, HailoRT
  inference, tracking, OpenCV drawing, display/stream output.
- **Python/bash**: dataset prep (`training/`), Colab training (`training/`),
  DFC model compilation (`compile/`), deployment (`scripts/`).

## Hardware / software
| | |
|-|-|
| Hailo chip | Hailo-10H (**5.x** software line; `hailo-h10-all`, not `hailo-all`) |
| HailoRT (Pi) | 5.5.0 — installed from Developer Zone `.deb`s, **not** RPi apt |
| DFC (WSL2, x86-64) | 5.5.0 |
| Model | YOLOv8n, imgsz=416, 1 class (`golf_ball`) |
| Installers | `Hailo Components/` (`hailort_5.5.0_arm64.deb`, PCIe driver, DFC wheel) |

## Repository layout
```
training/golf_ball_train_colab.py   # Colab: train YOLOv8n, export best.onnx
training/make_small_dataset.py      # build the 2500-image subset
compile/make_calib_set.py           # INT8 calibration set (.npy)
compile/compile_hef.py              # DFC: parse -> optimize -> compile (hailo10h)
src/                                # C++ tracker (see data flow below)
CMakeLists.txt                      # OpenCV + libcamera + libhailort
scripts/deploy_to_pi.sh             # scp model+src, build on Pi, install service
scripts/build_on_pi.sh              # cmake build
scripts/systemd/golf-ball-tracker.service
```

## C++ data flow (per frame)
```
camera.cpp (libcamera RGB888 -> BGR Mat)
  -> resize 416, BGR->RGB            [main.cpp]
  -> hailo_infer.cpp (HailoRT InferModel, run(); NMS output -> Detection[])
  -> tracker.cpp (SORT-lite: const-velocity + greedy IoU -> stable Track IDs)
  -> drawer.cpp (rotate, trails, boxes, IDs, FPS)
  -> output: display_output.cpp (OpenCV window, optional --border grass overlay)
             | stream_output.cpp (ffmpeg TCP)
```

`display --border` composites the video into the transparent centre of
`ImageSurround/grass_border_transparent.png` (RGBA), deployed to
`~/golf_ball_model/`. Display-only (not available in stream mode).

## Key facts / gotchas
- HEF is compiled **with on-device NMS** (Ultralytics-style `nms_config.json`);
  `hailo_infer.cpp` reads the HailoRT **NMS float32 output**
  (`[count][y,x,y,x,score]×count` per class) — no manual YOLO decode/NMS.
- Model input is **uint8 416×416×3 RGB**; the DFC `normalization` layer does
  `/255` on-chip (see the `.alls` in `compile_hef.py`).
- libcamera `formats::RGB888` is **B,G,R in memory** → treated as OpenCV BGR for
  display; converted BGR→RGB for inference. If colours look wrong, switch to
  `formats::BGR888` in `src/camera.cpp`.
- Pi 5 has **no hardware H.264 encoder** → `stream` mode spawns `ffmpeg`
  (software libx264, zerolatency).
- The DFC runs **only on x86-64 Linux (WSL2)**, never on the Pi or Colab.

## Common commands
```bash
# Dev machine (WSL2): compile the model
python3 compile/make_calib_set.py --images Data/Golf_Ball/Detection/JPEGImages
python3 compile/compile_hef.py --onnx best.onnx --calib compile/calib_set.npy --out best.hef

# Deploy + build on the Pi
bash scripts/deploy_to_pi.sh <pi-ip>

# Run on the Pi
~/golf_ball_tracker/build/golf_ball_tracker display --trail 5
~/golf_ball_tracker/build/golf_ball_tracker stream --port 5000   # ffplay tcp://<pi-ip>:5000
```
