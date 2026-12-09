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


def _hn_layers(runner) -> dict:
    """Return the parsed network's layer dict ({har_layer_name: {...}})."""
    hn = None
    for attr in ("get_hn_dict", "get_hn"):
        fn = getattr(runner, attr, None)
        if fn is not None:
            hn = fn()
            break
    if hn is None:
        raise SystemExit("Could not read the parsed network (no get_hn/get_hn_dict).")
    if isinstance(hn, str):
        hn = json.loads(hn)
    if not isinstance(hn, dict) or "layers" not in hn:
        raise SystemExit(f"Unexpected HN format from runner: {type(hn)}")
    return hn["layers"]


def map_end_nodes_to_har(runner, onnx_end_nodes):
    """Map each ONNX end-node (conv) to its HAR layer name via `original_names`.

    YOLOv8 head, in the order we pass end nodes:
        cv2.0 cv3.0  cv2.1 cv3.1  cv2.2 cv3.2
      = reg8  cls8   reg16 cls16  reg32 cls32
    cv2.* = box regression (DFL, 64ch), cv3.* = class scores; the .0/.1/.2
    feature levels are strides 8/16/32. Returns the six HAR names in that order.
    """
    layers = _hn_layers(runner)
    onnx_to_har = {}
    for har_name, spec in layers.items():
        for orig in (spec.get("original_names") or []):
            onnx_to_har[orig] = har_name
    har = []
    for node in onnx_end_nodes:
        if node not in onnx_to_har:
            raise SystemExit(
                f"ONNX end-node '{node}' has no HAR layer. Discovered HAR output "
                f"layers: {sorted(onnx_to_har)}\n"
                "Check --end-nodes order: cv2.0 cv3.0 cv2.1 cv3.1 cv2.2 cv3.2."
            )
        har.append(onnx_to_har[node])
    return har  # [reg8, cls8, reg16, cls16, reg32, cls32]


def build_nms_config(har_names, classes: int, score_th: float, iou_th: float):
    """Full Hailo YOLOv8 NMS config, including the bbox_decoders block the DFC
    requires (reg_layer/cls_layer are HAR layer names, discovered per-model)."""
    strides = [8, 16, 32]
    decoders = []
    for i, stride in enumerate(strides):
        reg_full, cls_full = har_names[2 * i], har_names[2 * i + 1]
        num = "".join(ch for ch in reg_full.rsplit("/", 1)[-1] if ch.isdigit())
        decoders.append({
            "name": f"{reg_full.rsplit('/', 1)[0]}/bbox_decoder{num}",
            "stride": stride,
            "reg_layer": reg_full,
            "cls_layer": cls_full,
        })
    return {
        "nms_scores_th": score_th,
        "nms_iou_th": iou_th,
        "image_dims": [IMGSZ, IMGSZ],
        "max_proposals_per_class": 100,
        "classes": classes,
        "regression_length": 16,
        "background_removal": False,
        "background_removal_index": 0,
        "bbox_decoders": decoders,
    }


def build_alls(nms_json: Path, har_names, calibset_size: int, bias_correction: bool) -> str:
    """Model script: raw uint8 0-255 normalised on-chip; sigmoid re-added on the
    three class convs (the ONNX was cut before the Detect sigmoid); YOLOv8 NMS.
    change_output_activation uses the SHORT layer name (no network prefix).

    Without a CUDA GPU the DFC drops to optimization level 0 (statistics only,
    64 calib images, NO bias correction) - which badly hurts INT8 detection
    accuracy. Iterative Bias Correction (IBC) runs on CPU, so we enable it
    explicitly and widen the calibration set; only fine-tuning/AdaRound (levels
    3-4) truly need a GPU."""
    cls_short = [har_names[1].split("/", 1)[-1],   # cls8
                 har_names[3].split("/", 1)[-1],   # cls16
                 har_names[5].split("/", 1)[-1]]   # cls32
    lines = ["normalization1 = normalization([0.0, 0.0, 0.0], [255.0, 255.0, 255.0])"]
    lines += [f"change_output_activation({name}, sigmoid)" for name in cls_short]
    # Use more calibration images for better INT8 range estimation (CPU-friendly).
    lines.append(f"model_optimization_config(calibration, batch_size=4, calibset_size={calibset_size})")
    if bias_correction:
        # IBC: corrects the systematic error INT8 quantization introduces.
        # Runs on CPU (slower, but the single biggest no-GPU accuracy win).
        lines.append("post_quantization_optimization(bias_correction, policy=enabled)")
    # If optimize fails on the output range, add (per Hailo community):
    #   quantization_param([<cls convs>], force_range_out=[0.0, 1.0])
    lines.append(f'nms_postprocess("{nms_json.as_posix()}", meta_arch=yolov8, engine=cpu)')
    return "\n".join(lines) + "\n"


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
    ap.add_argument("--calibset-size", type=int, default=256,
                    help="calibration images used for INT8 stats (CPU-friendly; 64 is Hailo's low-effort default)")
    ap.add_argument("--no-bias-correction", action="store_true",
                    help="disable IBC (not recommended without a GPU; IBC is the main no-GPU accuracy win)")
    args = ap.parse_args()

    # Imported here so --help works without the DFC installed.
    from hailo_sdk_client import ClientRunner

    onnx_path = Path(args.onnx)
    calib = np.load(args.calib)
    print(f"Calibration set: {calib.shape} {calib.dtype}")
    assert calib.ndim == 4 and calib.shape[1:] == (IMGSZ, IMGSZ, 3), \
        "calib must be (N, 416, 416, 3) uint8 NHWC"

    nms_json = Path(args.out).with_name("nms_config.json")

    runner = ClientRunner(hw_arch=HW_ARCH)

    # ---- 1. PARSE: ONNX -> HAR ----
    print("\n[1/3] Parsing ONNX...")
    runner.translate_onnx_model(
        str(onnx_path), args.name,
        start_node_names=["images"],
        end_node_names=args.end_nodes,
        net_input_shapes={"images": [1, 3, IMGSZ, IMGSZ]},
    )

    # Discover the HAR layer names for the 6 head convs (model-specific) and
    # write the full NMS config (with bbox_decoders) + the model script.
    har_names = map_end_nodes_to_har(runner, args.end_nodes)
    print("HAR head layers (reg8,cls8,reg16,cls16,reg32,cls32):")
    for n in har_names:
        print(f"    {n}")
    cfg = build_nms_config(har_names, args.classes, args.score_th, args.iou_th)
    nms_json.write_text(json.dumps(cfg, indent=2))
    print(f"Wrote {nms_json}")

    # ---- 2. OPTIMIZE (quantize to INT8) ----
    print("\n[2/3] Optimizing / quantizing to INT8 (uses the calibration set)...")
    runner.load_model_script(
        build_alls(nms_json, har_names, args.calibset_size, not args.no_bias_correction))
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
