"""
Compile a trained YOLOv8n ONNX model into a Hailo-10H .hef with the
Hailo Dataflow Compiler (DFC 5.x).

WHERE THIS RUNS
    x86-64 Linux only (Ubuntu 22.04 recommended, Python 3.10-3.12), e.g. WSL2.
    The DFC does NOT run on the Raspberry Pi (aarch64) or on the Colab GPU box.

PREREQUISITES
    python3 -m venv ~/hailo_dfc && source ~/hailo_dfc/bin/activate
    pip install "Hailo Components/hailo_dataflow_compiler-5.5.0-py3-none-linux_x86_64.whl"
    pip install numpy opencv-python

PIPELINE (this script performs all three DFC stages)
    1. parse     ONNX -> HAR          (translate_onnx_model)
    2. optimize  HAR  -> quantized HAR (runner.optimize with the calibration set)
    3. compile   HAR  -> HEF           (runner.compile)

The three stages mirror the DFC CLI:
    hailo parser onnx best.onnx --hw-arch hailo10h --end-node-names <...>
    hailo optimize best.har --hw-arch hailo10h --calib-set-path calib_set.npy --model-script nms.alls
    hailo compile  best_optimized.har --hw-arch hailo10h --output-hef-path best.hef

Usage:
    python3 compile/compile_hef.py --onnx best.onnx --calib compile/calib_set.npy
"""

import argparse
import json
from pathlib import Path

import numpy as np

HW_ARCH = "hailo10h"
IMGSZ = 416

# YOLOv8n detection-head conv outputs, in the order the DFC expects for the
# yolov8 NMS postprocess: (reg, cls) for each of the three strides (8, 16, 32).
# These names come from the Ultralytics ONNX export. VERIFY them for your file:
#     hailo parser onnx best.onnx            # prints discovered end nodes
# or open best.onnx in https://netron.app and read the Conv node names feeding
# the final Concat/Detect. Update this list if yours differ.
DEFAULT_END_NODES = [
    "/model.22/cv2.0/cv2.0.2/Conv", "/model.22/cv3.0/cv3.0.2/Conv",
    "/model.22/cv2.1/cv2.1.2/Conv", "/model.22/cv3.1/cv3.1.2/Conv",
    "/model.22/cv2.2/cv2.2.2/Conv", "/model.22/cv3.2/cv3.2.2/Conv",
]


def write_nms_config(path: Path, classes: int, score_th: float, iou_th: float):
    """Write a Hailo YOLOv8 NMS postprocess config (same shape as the file the
    Ultralytics 'hailo' export emits). Deployed to the Pi as nms_config.json."""
    cfg = {
        "nms_scores_th": score_th,
        "nms_iou_th": iou_th,
        "image_dims": [IMGSZ, IMGSZ],
        "max_proposals_per_class": 100,
        "classes": classes,
        "regression_length": 16,
        "background_removal": False,
        "background_removal_index": 0,
    }
    path.write_text(json.dumps(cfg, indent=2))
    print(f"Wrote {path}")
    return cfg


def build_alls(nms_json: Path) -> str:
    """Model script: raw uint8 0-255 input normalised on-chip, plus the YOLOv8
    NMS postprocess. The normalization lets the C++ app feed raw uint8 frames."""
    return (
        f"normalization1 = normalization([0.0, 0.0, 0.0], [255.0, 255.0, 255.0])\n"
        f'nms_postprocess("{nms_json.as_posix()}", meta_arch=yolov8, engine=cpu)\n'
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True, help="trained YOLOv8n ONNX (416x416, opset 11)")
    ap.add_argument("--calib", default="compile/calib_set.npy",
                    help="uint8 NHWC calibration array from make_calib_set.py")
    ap.add_argument("--out", default="best.hef", help="output HEF path")
    ap.add_argument("--name", default="golf_ball_yolov8n")
    ap.add_argument("--classes", type=int, default=1)
    ap.add_argument("--score-th", type=float, default=0.2)
    ap.add_argument("--iou-th", type=float, default=0.7)
    ap.add_argument("--end-nodes", nargs="*", default=DEFAULT_END_NODES)
    args = ap.parse_args()

    # Imported here so --help works without the DFC installed.
    from hailo_sdk_client import ClientRunner

    onnx_path = Path(args.onnx)
    calib = np.load(args.calib)
    print(f"Calibration set: {calib.shape} {calib.dtype}")
    assert calib.ndim == 4 and calib.shape[1:] == (IMGSZ, IMGSZ, 3), \
        "calib must be (N, 416, 416, 3) uint8 NHWC"

    nms_json = Path(args.out).with_name("nms_config.json")
    write_nms_config(nms_json, args.classes, args.score_th, args.iou_th)

    runner = ClientRunner(hw_arch=HW_ARCH)

    # ---- 1. PARSE: ONNX -> HAR ----
    print("\n[1/3] Parsing ONNX...")
    runner.translate_onnx_model(
        str(onnx_path), args.name,
        start_node_names=["images"],
        end_node_names=args.end_nodes,
        net_input_shapes={"images": [1, 3, IMGSZ, IMGSZ]},
    )

    # ---- 2. OPTIMIZE (quantize to INT8) ----
    print("\n[2/3] Optimizing / quantizing to INT8 (uses the calibration set)...")
    runner.load_model_script(build_alls(nms_json))
    runner.optimize(calib)

    # ---- 3. COMPILE -> HEF ----
    print("\n[3/3] Compiling to HEF (this can take 10-60 min)...")
    hef = runner.compile()
    Path(args.out).write_bytes(hef)

    print(f"\nDone.\n  {args.out}\n  {nms_json}")
    print("Copy both to the Pi (deploy script does this). Verify on the Pi with:")
    print(f"  hailortcli parse-hef {Path(args.out).name}")


if __name__ == "__main__":
    main()
