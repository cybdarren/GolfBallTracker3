"""
Build the INT8 calibration set for the Hailo Dataflow Compiler.

The DFC quantises the float model to INT8 using a few hundred representative
images. This script samples images from the dataset, resizes them to the model
input size (416x416), and saves them as a single uint8 NHWC .npy array that
compile_hef.py feeds to runner.optimize().

Run in WSL2 (x86-64) from the repository root:
    python3 compile/make_calib_set.py --images Data/Golf_Ball/Detection/JPEGImages
"""

import argparse
import random
from pathlib import Path

import numpy as np
import cv2

IMGSZ = 416


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="Data/Golf_Ball/Detection/JPEGImages",
                    help="folder of source .jpg images")
    ap.add_argument("--out", default="compile/calib_set.npy",
                    help="output .npy path (uint8 NHWC, RGB)")
    ap.add_argument("-n", "--num", type=int, default=1024,
                    help="number of calibration images (Hailo recommends >=1024)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    images_dir = Path(args.images)
    all_images = sorted(list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.jpeg")))
    if not all_images:
        raise SystemExit(f"No images found in {images_dir.resolve()}")

    random.seed(args.seed)
    sample = random.sample(all_images, min(args.num, len(all_images)))
    print(f"Sampling {len(sample)} of {len(all_images)} images -> {IMGSZ}x{IMGSZ} RGB")

    buf = np.zeros((len(sample), IMGSZ, IMGSZ, 3), dtype=np.uint8)
    for i, p in enumerate(sample):
        img = cv2.imread(str(p))                 # BGR
        if img is None:
            continue
        img = cv2.resize(img, (IMGSZ, IMGSZ))    # stretch, matches training/runtime
        buf[i] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, buf)
    print(f"Wrote {out}  shape={buf.shape} dtype={buf.dtype}")


if __name__ == "__main__":
    main()
