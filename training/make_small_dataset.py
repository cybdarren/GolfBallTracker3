"""
Create a random subset of the full golf ball Detection dataset.

The full dataset (~17 k images, Pascal VOC) trains slowly on free Colab tiers.
A 2500-image subset reaches almost the same accuracy in a fraction of the time.

Source:  Data/Golf_Ball/Detection/  (Annotations/ + JPEGImages/)
Output:  Data/Golf_Ball_Small/      (Annotations/ + JPEGImages/)

Run from the repository root on Windows or Linux:
    python training/make_small_dataset.py
"""

import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

# ---- CONFIG ----
SRC_ANNOTATIONS = Path("Data/Golf_Ball/Detection/Annotations")
SRC_IMAGES      = Path("Data/Golf_Ball/Detection/JPEGImages")
DST_ROOT        = Path("Data/Golf_Ball_Small")
N_SAMPLES       = 2500
RANDOM_SEED     = 42
# ----------------

DST_ANNOTATIONS = DST_ROOT / "Annotations"
DST_IMAGES      = DST_ROOT / "JPEGImages"


def main():
    all_xmls = sorted(SRC_ANNOTATIONS.glob("*.xml"))
    print(f"Found {len(all_xmls)} annotations in source.")
    if not all_xmls:
        raise SystemExit(f"No annotations found in {SRC_ANNOTATIONS.resolve()}")

    n = min(N_SAMPLES, len(all_xmls))
    if n < N_SAMPLES:
        print(f"WARNING: only {len(all_xmls)} available, sampling all of them.")

    random.seed(RANDOM_SEED)
    selected = random.sample(all_xmls, n)
    print(f"Selected {len(selected)} annotations.")

    DST_ANNOTATIONS.mkdir(parents=True, exist_ok=True)
    DST_IMAGES.mkdir(parents=True, exist_ok=True)

    copied_images = 0
    missing = []
    for xml_path in selected:
        shutil.copy(xml_path, DST_ANNOTATIONS / xml_path.name)
        try:
            root = ET.parse(xml_path).getroot()
            tag = root.find("filename")
            if tag is None:
                missing.append(f"{xml_path.name} (no <filename> tag)")
                continue
            img_name = tag.text.strip()
        except ET.ParseError as e:
            missing.append(f"{xml_path.name} (XML parse error: {e})")
            continue

        src_img = SRC_IMAGES / img_name
        if src_img.exists():
            shutil.copy(src_img, DST_IMAGES / img_name)
            copied_images += 1
        else:
            missing.append(f"{img_name} (image not found)")

    print("\nDone.")
    print(f"  Annotations copied : {len(selected)}")
    print(f"  Images copied      : {copied_images}")
    print(f"  Missing            : {len(missing)}")
    for m in missing:
        print(f"    {m}")
    print(f"\nOutput written to: {DST_ROOT.resolve()}")
    print("Next: zip the Annotations/ and JPEGImages/ folders into Golf_Ball_Small.zip")


if __name__ == "__main__":
    main()
