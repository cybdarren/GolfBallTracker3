"""
Compile a trained YOLOv8n ONNX model into a Hailo-10H .hef on GOOGLE COLAB,
using the Colab GPU so the Hailo Dataflow Compiler (DFC 5.x) can run its higher
optimization levels (equalization, AdaRound, optional quantization-aware
fine-tuning) instead of the CPU-only level-0 fallback.

WHY THIS EXISTS
    The WSL2 compile (compile/compile_hef.py) has no CUDA GPU, so the DFC drops
    to optimization level 0 (statistics only) + a manual CPU bias-correction
    pass. That badly limits INT8 accuracy, which shows up as weak detection on
    busy backgrounds. The float model is fine (mAP50 ~ 0.93); this recovers the
    accuracy lost in quantization by compiling where a GPU is available.

    This script does NOT replace compile/compile_hef.py (the WSL flow) - it is a
    GPU variant for Colab. It reuses that file's proven NMS-config logic by
    importing it, and only swaps the optimization directives in the model script.

WHERE THIS RUNS
    Google Colab with a GPU runtime (x86-64 Linux, CUDA). T4 is fine for
    optimization levels 2-3; an A100 is better for --finetune. The DFC must be
    installed into a venv and this script run with that venv's Python (Colab's
    preinstalled numpy/TensorFlow otherwise conflict with the DFC).

Usage (inside the venv - see the COLAB INSTRUCTIONS block at the bottom):
    /content/dfc_env/bin/python compile/compile_hef_colab.py \
        --onnx /content/drive/MyDrive/golf_ball_trained/best.onnx \
        --images /content/golf_ball_small/Golf_Ball_Small/JPEGImages \
        --out best.hef --optimization-level 2
"""

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np

# The DFC's compiler reads os.environ['USER']; Colab's container does not set it,
# which raises `KeyError: 'USER'` at the compile() step. Default it so the HEF
# compile works on Colab (harmless on WSL, where USER is already set).
os.environ.setdefault("USER", "hailo")

# Reuse the proven, model-specific NMS-config logic from the WSL compile script
# WITHOUT modifying it. Running `python compile/compile_hef_colab.py` puts this
# file's directory (compile/) on sys.path[0], so `import compile_hef` resolves.
from compile_hef import (
    DEFAULT_END_NODES,
    HW_ARCH,
    IMGSZ,
    build_nms_config,
    map_end_nodes_to_har,
)

DRIVE_ONNX = "/content/drive/MyDrive/golf_ball_trained/best.onnx"
DRIVE_OUT_DIR = "/content/drive/MyDrive/golf_ball_compiled"
DEFAULT_IMAGES = "/content/golf_ball_small/Golf_Ball_Small/JPEGImages"


def build_calib_set(images_dir: str, num: int, seed: int = 42) -> np.ndarray:
    """Build the INT8 calibration array (N, 416, 416, 3) uint8 RGB.

    Same stretch-resize + BGR->RGB as compile/make_calib_set.py and the runtime
    preprocessing in src/main.cpp, so the calibration statistics match what the
    model actually sees on the Pi. Inlined here to keep the Colab flow one file.
    """
    import random
    import cv2

    d = Path(images_dir)
    imgs = sorted(list(d.glob("*.jpg")) + list(d.glob("*.jpeg")) + list(d.glob("*.png")))
    if not imgs:
        raise SystemExit(f"No images found in {d.resolve()} (need .jpg/.jpeg/.png)")
    random.seed(seed)
    sample = random.sample(imgs, min(num, len(imgs)))
    print(f"Calibration: sampling {len(sample)} of {len(imgs)} images -> {IMGSZ}x{IMGSZ} RGB")

    buf = np.zeros((len(sample), IMGSZ, IMGSZ, 3), dtype=np.uint8)
    for i, p in enumerate(sample):
        img = cv2.imread(str(p))                       # BGR
        if img is None:
            continue
        img = cv2.resize(img, (IMGSZ, IMGSZ))          # stretch, matches runtime
        buf[i] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return buf


def build_alls_gpu(nms_json: Path, har_names, opt_level: int, compression_level: int,
                   batch_size: int, finetune: bool, finetune_epochs: int,
                   finetune_lr: float, finetune_dataset_size: int,
                   a16_outputs: bool = False) -> str:
    """Model script for the GPU compile.

    Same preamble as the WSL script - raw uint8 0-255 normalised on-chip, sigmoid
    re-added on the three class convs (the ONNX is cut before the Detect sigmoid),
    YOLOv8 NMS postprocess - but the optimization directive is GPU-capable:

      model_optimization_flavor(optimization_level=N, compression_level=0, ...)

    optimization_level (with a GPU present):
      0  statistics only                 (the no-GPU fallback we are escaping)
      1  + bias correction
      2  + equalization + AdaRound       (default here; big jump, reliable)
      3/4 heavier AdaRound / fine-tuning  (slower, needs more GPU)
    compression_level=0 keeps full INT8 weights (the default, 1, packs ~24% of
    weights to 4 bits and costs accuracy - we do not want that here).

    --finetune adds quantization-aware fine-tuning (QAT). It uses the calibration
    images only (no labels needed) and is NOT combined with AdaRound (the DFC
    skips AdaRound automatically when fine-tuning runs).

    a16_outputs runs the three YOLOv8 class-score convs at 16-bit (a16_w16).
    The Layer Noise Analysis may flag these output layers with very low SNR at
    8-bit; 16-bit output layers cost almost nothing (tiny 1-class convs) and can
    recover detection confidence. Use it if detection is still weak or the
    optimize log prints a low-SNR notice for the class convs.
    """
    # Class-score convs: short names for change_output_activation (no prefix),
    # full HAR names for quantization_param (as the DFC reports them).
    cls_full = [har_names[1], har_names[3], har_names[5]]   # cls8, cls16, cls32
    cls_short = [n.split("/", 1)[-1] for n in cls_full]
    lines = ["normalization1 = normalization([0.0, 0.0, 0.0], [255.0, 255.0, 255.0])"]
    lines += [f"change_output_activation({name}, sigmoid)" for name in cls_short]
    lines.append(
        f"model_optimization_flavor(optimization_level={opt_level}, "
        f"compression_level={compression_level}, batch_size={batch_size})"
    )
    if a16_outputs:
        lines.append(
            f"quantization_param([{', '.join(cls_full)}], precision_mode=a16_w16)"
        )
    if finetune:
        lines.append(
            "post_quantization_optimization(finetune, policy=enabled, "
            f"dataset_size={finetune_dataset_size}, epochs={finetune_epochs}, "
            f"learning_rate={finetune_lr})"
        )
    lines.append(f'nms_postprocess("{nms_json.as_posix()}", meta_arch=yolov8, engine=cpu)')
    return "\n".join(lines) + "\n"


def warn_if_no_gpu():
    """Loud warning if no CUDA GPU is visible - without one the DFC silently
    falls back to optimization level 0 and this whole exercise is pointless."""
    try:
        import tensorflow as tf
        gpus = tf.config.list_physical_devices("GPU")
    except Exception as e:  # noqa: BLE001
        print(f"[warn] Could not query TensorFlow for a GPU ({type(e).__name__}: {e}).")
        return
    if gpus:
        print(f"GPU visible to the DFC: {[g.name for g in gpus]}")
    else:
        print("=" * 72)
        print("WARNING: No GPU detected. The DFC will fall back to optimization")
        print("level 0 and the result will be NO BETTER than the WSL compile.")
        print("Fix: Runtime > Change runtime type > GPU, and run this via the venv")
        print("Python. Aborting is safer than wasting a long compile - re-run once")
        print("a GPU is available, or pass --allow-no-gpu to proceed anyway.")
        print("=" * 72)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default=DRIVE_ONNX,
                    help="trained YOLOv8n ONNX (416x416, opset 11); default reads it from Drive")
    ap.add_argument("--images", default=DEFAULT_IMAGES,
                    help="folder of images to build the calibration set from")
    ap.add_argument("--calib", default=None,
                    help="reuse a prebuilt uint8 NHWC .npy instead of --images")
    ap.add_argument("--out", default="best.hef", help="output HEF path")
    ap.add_argument("--name", default="golf_ball_yolov8n")
    ap.add_argument("--classes", type=int, default=1)
    ap.add_argument("--score-th", type=float, default=0.2)
    ap.add_argument("--iou-th", type=float, default=0.7)
    ap.add_argument("--end-nodes", nargs="*", default=DEFAULT_END_NODES)
    ap.add_argument("--num", type=int, default=1024,
                    help="calibration images to sample (Hailo recommends >=1024)")
    ap.add_argument("--optimization-level", type=int, default=2, choices=[0, 1, 2, 3, 4],
                    help="DFC optimization level (2 is the reliable GPU default)")
    ap.add_argument("--compression-level", type=int, default=0, choices=[0, 1, 2],
                    help="0 keeps full INT8 weights (best accuracy); >0 packs some to 4-bit")
    ap.add_argument("--batch-size", type=int, default=8,
                    help="optimization batch size (lower if the GPU runs out of memory)")
    ap.add_argument("--finetune", action="store_true",
                    help="enable quantization-aware fine-tuning (QAT); slower, needs a strong GPU")
    ap.add_argument("--finetune-epochs", type=int, default=4)
    ap.add_argument("--finetune-lr", type=float, default=1e-5)
    ap.add_argument("--a16-outputs", action="store_true",
                    help="run the 3 class-score convs at 16-bit (a16_w16); try this if "
                         "detection is weak or the optimize log flags low output-layer SNR")
    ap.add_argument("--no-drive-copy", action="store_true",
                    help="do not copy outputs to Google Drive")
    ap.add_argument("--allow-no-gpu", action="store_true",
                    help="proceed even if no GPU is detected (produces a level-0 HEF)")
    args = ap.parse_args()

    onnx_path = Path(args.onnx)
    if not onnx_path.exists():
        raise SystemExit(f"ONNX not found: {onnx_path}\n"
                         "Point --onnx at best.onnx (default looks on Drive at "
                         f"{DRIVE_ONNX}).")

    # ---- GPU check (the whole point of running on Colab) ----
    import tensorflow as tf  # noqa: F401  (import first so the message is early)
    gpus = tf.config.list_physical_devices("GPU")
    warn_if_no_gpu()
    if not gpus and not args.allow_no_gpu:
        raise SystemExit("No GPU - aborting. Enable a GPU runtime or pass --allow-no-gpu.")

    # ---- calibration set ----
    if args.calib:
        calib = np.load(args.calib)
        print(f"Loaded calibration set: {calib.shape} {calib.dtype}")
    else:
        calib = build_calib_set(args.images, args.num)
    assert calib.ndim == 4 and calib.shape[1:] == (IMGSZ, IMGSZ, 3), \
        "calib must be (N, 416, 416, 3) uint8 NHWC"

    nms_json = Path(args.out).with_name("nms_config.json")

    from hailo_sdk_client import ClientRunner
    runner = ClientRunner(hw_arch=HW_ARCH)

    # ---- 1. PARSE: ONNX -> HAR ----
    print("\n[1/3] Parsing ONNX...")
    runner.translate_onnx_model(
        str(onnx_path), args.name,
        start_node_names=["images"],
        end_node_names=args.end_nodes,
        net_input_shapes={"images": [1, 3, IMGSZ, IMGSZ]},
    )

    # Discover the 6 head-conv HAR names (model-specific) and write the full NMS
    # config (with bbox_decoders) - reused verbatim from the WSL script.
    har_names = map_end_nodes_to_har(runner, args.end_nodes)
    print("HAR head layers (reg8,cls8,reg16,cls16,reg32,cls32):")
    for n in har_names:
        print(f"    {n}")
    cfg = build_nms_config(har_names, args.classes, args.score_th, args.iou_th)
    nms_json.write_text(json.dumps(cfg, indent=2))
    print(f"Wrote {nms_json}")

    # ---- 2. OPTIMIZE (quantize to INT8, GPU-accelerated) ----
    print(f"\n[2/3] Optimizing / quantizing to INT8 "
          f"(optimization_level={args.optimization_level}, "
          f"compression_level={args.compression_level}, "
          f"finetune={args.finetune})...")
    alls = build_alls_gpu(
        nms_json, har_names, args.optimization_level, args.compression_level,
        args.batch_size, args.finetune, args.finetune_epochs, args.finetune_lr,
        finetune_dataset_size=len(calib), a16_outputs=args.a16_outputs,
    )
    print("--- model script (.alls) ---\n" + alls + "----------------------------")
    runner.load_model_script(alls)
    runner.optimize(calib)

    # ---- 3. COMPILE -> HEF ----
    print("\n[3/3] Compiling to HEF (this can take 10-60 min)...")
    hef = runner.compile()
    out_path = Path(args.out)
    out_path.write_bytes(hef)

    print(f"\nDone.\n  {out_path}\n  {nms_json}")

    # ---- copy results to Drive so they survive the Colab session ----
    if not args.no_drive_copy:
        drive_root = Path("/content/drive/MyDrive")
        if drive_root.exists() and any(drive_root.iterdir()):
            out_dir = Path(DRIVE_OUT_DIR)
            out_dir.mkdir(parents=True, exist_ok=True)
            for p in (out_path, nms_json):
                shutil.copy(p, out_dir / p.name)
                print(f"Copied to Drive: {out_dir / p.name}")
        else:
            print("Drive not mounted - download best.hef + nms_config.json manually.")

    print("\nNext: download best.hef + nms_config.json, then on the dev machine run")
    print("  bash scripts/deploy_to_pi.sh <pi-ip>")
    print("Verify on the Pi with:  hailortcli parse-hef best.hef")


if __name__ == "__main__":
    main()


# ============================================================
# COLAB INSTRUCTIONS
# ============================================================
# The DFC must run from a venv (NOT the Colab notebook kernel) - Colab's
# preinstalled numpy/TensorFlow otherwise conflict with the DFC wheel.
#
# 1. Runtime > Change runtime type > GPU. A T4 is fine for --optimization-level
#    2-3; pick an A100 if you plan to use --finetune.
#
# 2. Upload the DFC wheel to the root of your Google Drive (it is large, so Drive
#    is easier than the Files panel):
#        Hailo Components/hailo_dataflow_compiler-5.5.0-py3-none-linux_x86_64.whl
#
# 3. Mount Drive FIRST, in its own cell:
#        from google.colab import drive
#        drive.mount('/content/drive')
#
# 4. Get the repo onto the runtime so BOTH compile scripts are present
#    (this script imports compile/compile_hef.py):
#        !git clone https://github.com/cybdarren/GolfBallTracker3.git
#        %cd GolfBallTracker3
#    (or upload compile/compile_hef.py + compile/compile_hef_colab.py by hand).
#
# 5. If you need the images for calibration, unzip the dataset (same as training):
#        !mkdir -p /content/golf_ball_small
#        !unzip -q /content/drive/MyDrive/Golf_Ball_Small.zip -d /content/golf_ball_small
#
# 6. Create the venv and install the DFC into it. Colab's default Python is
#    3.13, which the DFC does NOT support (needs 3.10-3.12; scipy 1.12.0 has no
#    3.13 wheels), so install Python 3.12 from deadsnakes first:
#        !sudo add-apt-repository -y ppa:deadsnakes/ppa
#        !sudo apt-get update -q
#        !sudo apt-get install -y python3.12 python3.12-venv python3.12-dev
#        !python3.12 -m venv /content/dfc_env
#        !/content/dfc_env/bin/pip install -q --upgrade pip
#        !/content/dfc_env/bin/pip install -q \
#            "/content/drive/MyDrive/hailo_dataflow_compiler-5.5.0-py3-none-linux_x86_64.whl" \
#            "numpy==1.26.4" "opencv-python-headless==4.10.0.84"
#        !/content/dfc_env/bin/hailo --version        # sanity check
#
# 7. Run the compile WITH THE VENV PYTHON (from the repo root):
#        !/content/dfc_env/bin/python compile/compile_hef_colab.py \
#            --onnx /content/drive/MyDrive/golf_ball_trained/best.onnx \
#            --images /content/golf_ball_small/Golf_Ball_Small/JPEGImages \
#            --out best.hef --optimization-level 2
#    For the extra accuracy mile (slower, A100 recommended), add:  --finetune
#
# 8. best.hef + nms_config.json are copied to
#    /content/drive/MyDrive/golf_ball_compiled/. Download them, then on the dev
#    machine:  bash scripts/deploy_to_pi.sh <pi-ip>
# ============================================================
