# GolfBallTracker3 — System Manual

Real-time golf ball detection and tracking on a **Raspberry Pi 5** with the
**AI HAT+ 2 (Hailo-10H, 40 TOPS)** and **Camera Module 3**. The tracker is a
**native C++ application** using the HailoRT C++ API directly (no GStreamer),
for lowest latency. Training, model compilation, and deployment use Python/bash.

This manual is the end-to-end path: set up the Pi → prepare data → train on
Colab → compile to a Hailo `.hef` with the Dataflow Compiler → deploy, build,
and run on the Pi.

---

## Table of Contents

1. [Hardware Overview](#1-hardware-overview)
2. [Raspberry Pi OS Installation](#2-raspberry-pi-os-installation)
3. [Install the Hailo Stack (latest, from the Developer Zone)](#3-install-the-hailo-stack-latest-from-the-developer-zone)
4. [Install Build Dependencies](#4-install-build-dependencies)
5. [Dataset Preparation](#5-dataset-preparation)
6. [Train on Google Colab](#6-train-on-google-colab)
7. [Compile to a Hailo HEF with the DFC](#7-compile-to-a-hailo-hef-with-the-dfc)
8. [Deploy and Build on the Pi](#8-deploy-and-build-on-the-pi)
9. [Running the Tracker](#9-running-the-tracker)
10. [Running as a Boot Service](#10-running-as-a-boot-service)
11. [Troubleshooting](#11-troubleshooting)

Software versions targeted by this manual (from `Hailo Components/`):

| Component | Version | Runs on |
|-----------|---------|---------|
| HailoRT (runtime + C++ API) | 5.5.0 | Raspberry Pi (aarch64) |
| Hailo PCIe driver | 5.5.0 | Raspberry Pi |
| Hailo Dataflow Compiler (DFC) | 5.5.0 | x86-64 Linux (WSL2) |
| Model | YOLOv8n, 416×416, 1 class | — |

> **Generation note:** The Hailo-10H uses the **5.x** software line. The 4.x /
> 3.x lines and the `hailo-all` package are for the **Hailo-8/8L** and will
> reject the `hailo10h` target.

---

## 1. Hardware Overview

| Component | Details |
|-----------|---------|
| SBC | Raspberry Pi 5 |
| AI accelerator | AI HAT+ 2 — Hailo-10H (40 TOPS INT4 / 20 TOPS INT8) |
| Camera | Camera Module 3 (IMX708, autofocus) |
| Display | HDMI monitor (for `display` mode) |
| Dev host | Windows 11 + WSL2 (Ubuntu) for compiling the model |

The Hailo-10H connects over the PCIe HAT interface; the camera over MIPI CSI.

---

## 2. Raspberry Pi OS Installation

### 2.1 Flash the OS
Use Raspberry Pi Imager to flash **Raspberry Pi OS (64-bit)** to an SD card or
NVMe SSD. In the Imager's advanced settings: enable SSH, set a hostname (e.g.
`rpi5-hailo1`), configure Wi-Fi/Ethernet, and enable autologin for the `pi` user
(needed for the display service to start at boot).

### 2.2 First boot & update
```bash
ssh pi@<pi-ip>
sudo apt-get update && sudo apt-get full-upgrade -y
sudo reboot
```

### 2.3 Enable PCIe for the HAT
Ensure PCIe is enabled in `/boot/firmware/config.txt`:
```ini
dtparam=pciex1
# Optional, for Gen 3 link speed:
dtparam=pciex1_gen=3
```
Reboot after editing.

### 2.4 Verify the camera
```bash
rpicam-hello --timeout 3000
```
You should see a short preview. If not, re-seat the ribbon cable.

---

## 3. Install the Hailo Stack (latest, from the Developer Zone)

We install the **latest HailoRT 5.5.0 packages directly** from the files in
`Hailo Components/`, **instead of** the Raspberry Pi apt metapackage
(`sudo apt install hailo-h10-all`). The apt route is simpler but pins you to the
Raspberry Pi-repackaged versions, which lag the Hailo releases. Because we talk
to the device through the HailoRT **C++ API** (not GStreamer/TAPPAS), we only
need the PCIe driver and the HailoRT runtime — no TAPPAS.

### 3.1 Copy the packages to the Pi
From your dev machine:
```bash
scp "Hailo Components/hailort-pcie-driver_5.5.0_all.deb" \
    "Hailo Components/hailort_5.5.0_arm64.deb" \
    pi@<pi-ip>:~/
```

### 3.2 Install the PCIe driver (DKMS)
```bash
sudo apt-get install -y dkms
sudo dpkg -i hailort-pcie-driver_5.5.0_all.deb
sudo reboot
```
DKMS builds the `hailo_pci` kernel module against your running kernel. After
reboot, confirm the module loaded:
```bash
lsmod | grep hailo
```

### 3.3 Install the HailoRT runtime + C++ headers
```bash
sudo dpkg -i hailort_5.5.0_arm64.deb
sudo apt-get install -f -y     # pull any missing dependencies
```
This installs `libhailort.so`, the C++ headers under `/usr/include/hailo/`, and
the `hailortcli` tool — everything the C++ build needs.

### 3.4 Verify the device
```bash
hailortcli fw-control identify
hailortcli scan
```
`fw-control identify` should report a Hailo-10H with firmware **5.5.0**. If the
firmware version does not match the runtime, update it following Hailo's
instructions (`hailortcli fw-update ...`); a runtime/firmware mismatch is a
common cause of device init (“Code 10”) errors.

> The Python wheel `hailort-5.5.0-cp313-...whl` is **not required** for the C++
> tracker. Install it only if you also want the `hailo_platform` Python module.

---

## 4. Install Build Dependencies

The C++ tracker needs a compiler, CMake, libcamera, OpenCV, and ffmpeg
(software H.264 — the Pi 5 has no hardware encoder):
```bash
sudo apt-get install -y cmake g++ pkg-config libcamera-dev libopencv-dev ffmpeg
```
(The deploy script in section 8 installs these for you.)

---

## 5. Dataset Preparation

The full dataset (`Data/Golf_Ball/Detection/`, ~17 k images, Pascal VOC) trains
slowly on free Colab. Create a 2,500-image subset:

```bash
python training/make_small_dataset.py
```
Output: `Data/Golf_Ball_Small/{Annotations,JPEGImages}`.

Zip the two folders into **`Golf_Ball_Small.zip`** so it unpacks to
`Golf_Ball_Small/Annotations` and `Golf_Ball_Small/JPEGImages`
(this repo already ships a prepared `Golf_Ball_Small.zip`).

---

## 6. Train on Google Colab

1. **Runtime → Change runtime type → T4 GPU**.
2. Upload `Golf_Ball_Small.zip` to the **root of your Google Drive**.
3. Upload `training/golf_ball_train_colab.py` via the Colab Files panel.
4. **Mount Drive first, in its own cell** — `drive.mount()` only works from an
   interactive cell, not from inside `!python ...`:
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```
5. Then run:
   ```python
   !python golf_ball_train_colab.py
   ```

The script converts VOC→YOLO labels, splits 85/15, trains **YOLOv8n at
416×416 for 100 epochs**, prints metrics (expect mAP50 ≈ 0.9), and **exports an
ONNX** file (opset 11, static 416×416, no built-in NMS — the DFC adds the Hailo
NMS). It copies `best.pt`, `best.onnx`, and `golf_data.yaml` to
`MyDrive/golf_ball_trained/`.

Download **`best.onnx`** (and `golf_data.yaml`) for the compile step.

---

## 7. Compile to a Hailo HEF with the DFC

The **Dataflow Compiler (DFC 5.5.0)** quantises the float ONNX to INT8 and
compiles it to a `.hef` for the Hailo-10H. The DFC is **x86-64 Linux only** — it
does **not** run on the Pi or on the Colab GPU box. Use **WSL2 (Ubuntu 22.04,
Python 3.10–3.12)**.

### 7.1 Set up the DFC environment (once)

> **Python version matters.** DFC 5.5.0 supports **Python 3.10–3.12 only**. If
> your distro's default `python3` is newer (e.g. 3.13/3.14), pip can't find
> prebuilt wheels for the DFC's pinned deps (`scipy==1.12.0`, `pydantic-core`,
> …) and tries to compile them from source — which fails (the
> `ERROR: Dependency "OpenBLAS" not found` / scipy build error). The cure is to
> build the venv with Python 3.12, **not** to install OpenBLAS.

Check your default first:
```bash
python3 --version        # if this is 3.10, 3.11 or 3.12 you can skip the PPA step
```

Install Python 3.12 if you don't already have it (Ubuntu via the deadsnakes PPA):
```bash
sudo add-apt-repository -y ppa:deadsnakes/ppa
sudo apt-get update
sudo apt-get install -y python3.12 python3.12-venv python3.12-dev
```

Create the venv **with Python 3.12 explicitly**, then install the DFC:
```bash
python3.12 -m venv ~/hailo_dfc
source ~/hailo_dfc/bin/activate
python --version                      # must print Python 3.12.x
pip install --upgrade pip
pip install "Hailo Components/hailo_dataflow_compiler-5.5.0-py3-none-linux_x86_64.whl"
# The DFC pins numpy==1.26.4 (scipy/tensorflow in the wheel need numpy 1.x).
# Pin both here so pip can't pull numpy 2.x and break the DFC. Use the
# headless OpenCV build — make_calib_set.py only reads/resizes images, no GUI.
pip install "numpy==1.26.4" "opencv-python-headless==4.10.0.84"
```
Verify nothing clobbered the numpy pin:
```bash
python -c "import numpy, cv2; print('numpy', numpy.__version__, '| cv2', cv2.__version__)"
# expect: numpy 1.26.4 | cv2 4.10.0
```
If `python --version` inside the venv shows anything other than 3.12.x, delete
it (`rm -rf ~/hailo_dfc`) and recreate it with `python3.12 -m venv` before
installing. If numpy shows 2.x, rerun the pinned `pip install` line above.

### 7.2 Build the calibration set
```bash
python3 compile/make_calib_set.py --images Data/Golf_Ball/Detection/JPEGImages
# -> compile/calib_set.npy   (1024 × 416 × 416 × 3, uint8 RGB)
```

### 7.3 Compile
```bash
python3 compile/compile_hef.py --onnx best.onnx --calib compile/calib_set.npy --out best.hef
```
`compile_hef.py` runs the three DFC stages (equivalent CLI shown for reference):

1. **Parse** ONNX → HAR. Cuts the graph at the six YOLOv8 head convolutions so
   the Hailo NMS postprocess can do the box decode + NMS.
   `hailo parser onnx best.onnx --hw-arch hailo10h --end-node-names <...>`
2. **Optimize/quantize** to INT8 using the calibration set, applying a model
   script that normalises `0–255` on-chip, re-adds `sigmoid` on the three class
   convs (the ONNX is cut before the Detect sigmoid), and runs
   `nms_postprocess(meta_arch=yolov8)`. The script first reads the parsed HAR to
   discover each head conv's real layer name and writes a full `nms_config.json`
   with the `bbox_decoders` block the DFC requires (reg/cls layer per stride).
   `hailo optimize best.har --hw-arch hailo10h --calib-set-path calib_set.npy --model-script nms.alls`
3. **Compile** → HEF.
   `hailo compile best_optimized.har --hw-arch hailo10h --output-hef-path best.hef`

> **Verify the end-node names.** The six head-conv names in
> `compile/compile_hef.py` (`DEFAULT_END_NODES`) come from a standard Ultralytics
> export. If parsing fails, run `hailo parser onnx best.onnx` (or open the ONNX
> in https://netron.app) to read the real names and pass them via
> `--end-nodes`.

Outputs at the repo root: **`best.hef`** and **`nms_config.json`**. Sanity-check
the HEF’s architecture:
```bash
hailortcli parse-hef best.hef     # run on the Pi, or any machine with hailortcli
```

---

## 8. Deploy and Build on the Pi

From the repo root on your dev machine (WSL2/Linux):
```bash
bash scripts/deploy_to_pi.sh <pi-ip>
```
The script:
1. Checks `best.hef`/`nms_config.json` exist and SSH works.
2. Copies the model to `~/golf_ball_model/` and the C++ source to
   `~/golf_ball_tracker/`.
3. Installs build deps (`cmake g++ libcamera-dev libopencv-dev ffmpeg`).
4. Builds on the Pi (`scripts/build_on_pi.sh` → `build/golf_ball_tracker`).
5. Installs the systemd user service and verifies the device + binary.

Pi layout after deploy:
```
/home/pi/
├── golf_ball_model/
│   ├── best.hef
│   ├── nms_config.json
│   ├── golf_ball_labels.json
│   └── grass_border_transparent.png   # used by display --border
├── golf_ball_tracker/
│   ├── CMakeLists.txt
│   ├── src/ ...
│   └── build/golf_ball_tracker        # the binary
└── .config/systemd/user/golf-ball-tracker.service
```

To rebuild manually on the Pi:
```bash
cd ~/golf_ball_tracker && bash scripts/build_on_pi.sh
```

---

## 9. Running the Tracker

SSH into the Pi and run the binary. Two subcommands: `display` and `stream`.

### 9.1 HDMI display
Display mode renders an OpenCV (Qt/**xcb**) window, so it needs a graphical
session on the Pi's HDMI output (boot to desktop). The Qt **wayland** plugin is
not installed, so X11 apps go through **XWayland** at `DISPLAY=:0`. When you run
over SSH you must point the app at that local display:
```bash
DISPLAY=:0 QT_QPA_PLATFORM=xcb ~/golf_ball_tracker/build/golf_ball_tracker display --trail 5
```
Without `DISPLAY=:0` you get `qt.qpa.xcb: could not connect to display`. If it
still can't connect, authorize X once from the Pi's own desktop terminal:
`xhost +SI:localuser:pi`. Other examples (prepend the same `DISPLAY=:0
QT_QPA_PLATFORM=xcb` when over SSH):
```bash
~/golf_ball_tracker/build/golf_ball_tracker display
~/golf_ball_tracker/build/golf_ball_tracker display --rotate      # upside-down camera
~/golf_ball_tracker/build/golf_ball_tracker display --border --trail 5   # grass surround
```
Press **Q** / **Esc** in the window, or **Ctrl+C**, to quit. No monitor on the
Pi? Use **stream** mode (9.2) instead — it needs no display.

**Grass border** (`--border`): the video (`--display-size`, default 1280×720)
is composited into the transparent centre of
`~/golf_ball_model/grass_border_transparent.png` (an RGBA image, default
1920×1080 = `--screen-size`); the grass graphic fills the surround. Supply your
own PNG with `--overlay PATH`. Compositing a full-screen frame costs some CPU,
so expect a few fps less than plain display.

### 9.2 TCP H.264 stream
```bash
~/golf_ball_tracker/build/golf_ball_tracker stream --port 5000
```
On your laptop:
```bash
ffplay tcp://<pi-ip>:5000
```
The tracker waits for the viewer to connect before streaming.

### 9.3 Flags
| Flag | Applies to | Default | Description |
|------|-----------|---------|-------------|
| `--hef PATH` | both | `~/golf_ball_model/best.hef` | HEF model |
| `--labels PATH` | both | `~/golf_ball_model/golf_ball_labels.json` | labels JSON |
| `--conf FLOAT` | both | `0.35` | confidence threshold |
| `--classes INT` | both | `1` | model classes (NMS output groups) |
| `--rotate` | both | off | rotate 180° |
| `--cap-size WxH` | both | `1536x864` | camera capture size |
| `--display-size WxH` | display | `1280x720` | render (video) size |
| `--trail SECS` | display | `0` | fading trail, 0=off, max 10 |
| `--border` | display | off | overlay the grass border PNG |
| `--screen-size WxH` | display | `1920x1080` | window size in border mode |
| `--overlay PATH` | display | `~/golf_ball_model/grass_border_transparent.png` | border RGBA PNG |
| `--stream-size WxH` | stream | `1280x720` | encode size |
| `--port INT` | stream | `5000` | TCP port |

---

## 10. Running as a Boot Service

A systemd **user** service is installed at
`~/.config/systemd/user/golf-ball-tracker.service`.

```bash
# enable + start at boot
systemctl --user enable --now golf-ball-tracker

# status / live logs
systemctl --user status golf-ball-tracker
journalctl --user -u golf-ball-tracker -f

# stop before a manual run (the camera can't be shared)
systemctl --user stop golf-ball-tracker
```

Change the mode/flags by editing the `ExecStart` line:
```bash
nano ~/.config/systemd/user/golf-ball-tracker.service
# e.g. ExecStart=.../golf_ball_tracker stream --port 5000
systemctl --user daemon-reload
systemctl --user restart golf-ball-tracker
```
`Restart=on-failure` respawns only on crashes, so a clean Ctrl+C won’t restart it.

---

## 11. Troubleshooting

**Hailo device not found** — `hailortcli scan` / `fw-control identify` return
nothing:
- `lsmod | grep hailo` — is the `hailo_pci` module loaded? Re-run the DKMS
  install (section 3.2) and reboot.
- Confirm `dtparam=pciex1` in `/boot/firmware/config.txt` and that the HAT is
  seated. Check `dmesg | grep -i hailo` for PCIe errors.
- Runtime/firmware version mismatch → update firmware (`hailortcli fw-update`).

**Build fails: HailoRT not found** — install `hailort_5.5.0_arm64.deb`
(section 3.3); it provides `/usr/include/hailo/hailort.hpp` and `libhailort.so`.

**Build fails: libcamera/OpenCV not found** —
`sudo apt-get install libcamera-dev libopencv-dev pkg-config`.

**“HEF input size … != expected 1x416x416x3”** — the HEF wasn’t compiled at
416×416 uint8. Re-export ONNX at `imgsz=416` and recompile (sections 6–7).

**No detections / empty boxes** — usually the NMS config or node names. Re-check
section 7’s end-node verification; confirm `--classes 1`; lower `--conf`.
If boxes appear but colours look swapped, the camera colour order is reversed —
switch `formats::RGB888` to `formats::BGR888` in `src/camera.cpp` and rebuild.

**Camera not found** — `rpicam-hello` first; check the ribbon cable and that no
other process (or the service) holds the camera.

**Stream has high latency / won’t play** — software x264 on the Pi 5 is
CPU-bound; lower `--stream-size` (e.g. `960x540`). Ensure `ffmpeg` is installed
and the port is open. `ffplay -fflags nobuffer tcp://<pi-ip>:5000` reduces
client-side buffering.

**Low FPS** — reduce `--cap-size`/`--display-size`; `display` is lighter than
`stream`; close other GUI apps.
