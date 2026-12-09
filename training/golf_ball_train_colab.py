"""
Golf Ball Detector - Google Colab Training (GolfBallTracker3)
=============================================================

Trains a YOLOv8n golf-ball detector on Google Colab (GPU runtime), then exports
an ONNX file that the Hailo Dataflow Compiler (DFC) turns into a Hailo-10H .hef.

Run on Colab with a GPU runtime:
    !python golf_ball_train_colab.py

See the COLAB INSTRUCTIONS block at the bottom of this file.

Outputs (download these before the session ends, or let the script copy them to
Drive automatically):
    best.pt     - trained PyTorch weights
    best.onnx   - ONNX export (opset 11, static 416x416) -> input to the DFC
    golf_data.yaml
"""

# ---- install dependencies (Colab doesn't have these by default) ----
import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                       "ultralytics", "onnx", "onnxruntime", "matplotlib", "pillow"])

import os, random, shutil, glob, time, xml.etree.ElementTree as ET
from pathlib import Path
import torch
from ultralytics import YOLO

# ============================================================
# CONFIG - only section you usually need to edit
# ============================================================
DRIVE_ZIP     = "/content/drive/MyDrive/Golf_Ball_Small.zip"
DATASET_ROOT  = "/content/golf_ball_small/Golf_Ball_Small"
VOC_XML_DIR   = f"{DATASET_ROOT}/Annotations"
VOC_IMAGES_DIR = f"{DATASET_ROOT}/JPEGImages"
WORK_DIR      = Path("/content/golf_ball_work")

VAL_FRACTION = 0.15
EPOCHS       = 100
IMGSZ        = 416   # golf ball images are 416x416; keep this consistent everywhere
BATCH        = 32
PATIENCE     = 20
ONNX_OPSET   = 11    # DFC-friendly opset
# ============================================================


def drive_mounted() -> bool:
    """True if Drive is mounted AND populated (an empty /content/drive doesn't count)."""
    mydrive = Path("/content/drive/MyDrive")
    return mydrive.exists() and any(mydrive.iterdir())


def setup_dataset():
    global VOC_XML_DIR, VOC_IMAGES_DIR
    if drive_mounted():
        print("Google Drive already mounted.")
    else:
        # drive.mount() only works from an interactive notebook cell. When this
        # file is launched with `!python golf_ball_train_colab.py` there is no
        # IPython kernel, so the mount fails with a confusing AttributeError.
        print("Mounting Google Drive...")
        try:
            from google.colab import drive
            drive.mount("/content/drive")
        except Exception as e:  # noqa: BLE001 - want a clear message for any failure
            raise SystemExit(
                "\nCould not mount Google Drive automatically.\n"
                f"  ({type(e).__name__}: {e})\n\n"
                "This happens when the script is launched with "
                "`!python golf_ball_train_colab.py`, because drive.mount() needs an\n"
                "interactive notebook cell. Fix: run this in a cell FIRST, then run "
                "the script:\n\n"
                "    from google.colab import drive\n"
                "    drive.mount('/content/drive')\n\n"
                "Then re-run:  !python golf_ball_train_colab.py\n"
            )

    if not Path(DRIVE_ZIP).exists():
        raise SystemExit(
            f"Zip not found: {DRIVE_ZIP}\n"
            "Upload Golf_Ball_Small.zip to the root of your Google Drive and re-run."
        )
    if Path(VOC_XML_DIR).exists():
        n = len(list(Path(VOC_XML_DIR).glob("*.xml")))
        print(f"Dataset already unpacked ({n} annotations). Skipping unzip.")
        return
    # Extract into the PARENT dir. The zip unpacks to Golf_Ball_Small/{Annotations,
    # JPEGImages}, so extracting into /content/golf_ball_small yields
    # /content/golf_ball_small/Golf_Ball_Small/... == DATASET_ROOT. Extracting
    # into DATASET_ROOT itself would double-nest (and unzip -d can't create
    # missing parent dirs, which is the "No such file or directory" error).
    extract_dir = Path(DATASET_ROOT).parent
    extract_dir.mkdir(parents=True, exist_ok=True)
    print(f"Unzipping {DRIVE_ZIP} -> {extract_dir} ...")
    subprocess.check_call(["unzip", "-q", DRIVE_ZIP, "-d", str(extract_dir)])

    # Be robust to a zip with or without the Golf_Ball_Small/ wrapper folder:
    # locate the real Annotations dir and repoint the paths at it.
    if not Path(VOC_XML_DIR).exists():
        found = next((p for p in extract_dir.rglob("Annotations") if p.is_dir()), None)
        if found is None:
            raise SystemExit(
                f"Could not find an 'Annotations' folder under {extract_dir} after "
                "unzip. Check that Golf_Ball_Small.zip contains Annotations/ and "
                "JPEGImages/."
            )
        VOC_XML_DIR = str(found)
        VOC_IMAGES_DIR = str(found.parent / "JPEGImages")
        print(f"Found dataset at: {found.parent}")
    n = len(list(Path(VOC_XML_DIR).glob("*.xml")))
    print(f"Unzipped OK - {n} annotations found.")


def check_device():
    print("=" * 60)
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"GPU: {name}  ({vram:.1f} GB VRAM) - training will use it.")
    else:
        print("WARNING: No GPU found. Runtime > Change runtime type > GPU.")
    print("=" * 60)


def convert_voc():
    out_dir = WORK_DIR / "yolo_labels_from_voc"
    out_dir.mkdir(parents=True, exist_ok=True)
    n, missing_size = 0, 0
    for xml_path in glob.glob(f"{VOC_XML_DIR}/*.xml"):
        root = ET.parse(xml_path).getroot()
        size = root.find("size")
        if size is None:
            missing_size += 1
            continue
        img_w = float(size.find("width").text)
        img_h = float(size.find("height").text)
        lines = []
        for obj in root.findall("object"):
            box = obj.find("bndbox")
            xmin = float(box.find("xmin").text); ymin = float(box.find("ymin").text)
            xmax = float(box.find("xmax").text); ymax = float(box.find("ymax").text)
            xc = ((xmin + xmax) / 2) / img_w
            yc = ((ymin + ymax) / 2) / img_h
            w  = (xmax - xmin) / img_w
            h  = (ymax - ymin) / img_h
            lines.append(f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
        stem = os.path.splitext(os.path.basename(xml_path))[0]
        (out_dir / f"{stem}.txt").write_text("\n".join(lines))
        n += 1
    print(f"Converted {n} VOC XML files -> {out_dir}")
    if missing_size:
        print(f"WARNING: {missing_size} XMLs had no <size> tag and were skipped.")
    return VOC_IMAGES_DIR, str(out_dir)


def split_dataset(images_dir, labels_dir):
    images_dir, labels_dir = Path(images_dir), Path(labels_dir)
    split_dir = WORK_DIR / "split"
    image_files = sorted(p for p in images_dir.glob("*")
                         if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not image_files:
        raise SystemExit(f"No images found in {images_dir}")
    random.seed(42)
    random.shuffle(image_files)
    n_val = max(1, int(len(image_files) * VAL_FRACTION))
    val_set = set(image_files[:n_val])
    for split in ("train", "val"):
        (split_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (split_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
    missing = 0
    for img in image_files:
        split = "val" if img in val_set else "train"
        label = labels_dir / (img.stem + ".txt")
        shutil.copy(img, split_dir / "images" / split / img.name)
        if label.exists():
            shutil.copy(label, split_dir / "labels" / split / label.name)
        else:
            missing += 1
    print(f"{len(image_files)} images -> {len(image_files) - n_val} train / {n_val} val")
    if missing:
        print(f"WARNING: {missing} images had no matching .txt label.")
    return split_dir


def write_data_yaml(split_dir):
    yaml_path = WORK_DIR / "golf_data.yaml"
    yaml_path.write_text(
        f"path: {split_dir.resolve()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n"
        f"  0: golf_ball\n"
    )
    print(f"Wrote {yaml_path}")
    return yaml_path


def copy_outputs_to_drive(best_pt: Path, best_onnx: Path, yaml: Path):
    sentinel = Path("/content/drive/MyDrive")
    mounted = sentinel.exists() and any(sentinel.iterdir())
    if not mounted:
        print("\nDrive not mounted - download these manually before the session ends:")
        for p in (best_pt, best_onnx, yaml):
            print(f"  {p}")
        return
    out = Path("/content/drive/MyDrive/golf_ball_trained")
    out.mkdir(parents=True, exist_ok=True)
    for p in (best_pt, best_onnx, yaml):
        if p and p.exists():
            shutil.copy(p, out / p.name)
            print(f"Copied to Drive: {out / p.name}")


def main():
    WORK_DIR.mkdir(exist_ok=True)
    check_device()
    setup_dataset()

    images_dir, labels_dir = convert_voc()
    split_dir = split_dataset(images_dir, labels_dir)
    data_yaml = write_data_yaml(split_dir)

    print("\nStarting training in 5 seconds...")
    time.sleep(5)

    model = YOLO("yolov8n.pt")
    model.train(
        data=str(data_yaml), epochs=EPOCHS, imgsz=IMGSZ, batch=BATCH,
        patience=PATIENCE, device=0 if torch.cuda.is_available() else "cpu",
        project="/content/golf_ball_runs", name="yolov8n_golfball",
    )
    best_pt = Path(model.trainer.best)

    metrics = model.val()
    print("\n" + "=" * 60)
    print(f"mAP50:    {metrics.box.map50:.3f}")
    print(f"mAP50-95: {metrics.box.map:.3f}")
    print(f"Precision:{metrics.box.mp:.3f}   Recall:{metrics.box.mr:.3f}")
    print("=" * 60)

    # ---- ONNX export for the Hailo DFC ----
    # Static 416x416, no built-in NMS: the DFC adds the Hailo NMS postprocess.
    print("\nExporting ONNX (opset %d, static %dx%d)..." % (ONNX_OPSET, IMGSZ, IMGSZ))
    onnx_path = YOLO(str(best_pt)).export(
        format="onnx", imgsz=IMGSZ, opset=ONNX_OPSET, dynamic=False, simplify=True,
    )
    best_onnx = Path(onnx_path)
    print(f"ONNX written: {best_onnx}")

    copy_outputs_to_drive(best_pt, best_onnx, data_yaml)

    print(f"""
Done. Files to carry to the DFC machine (WSL2 / x86-64 Linux):
    {best_onnx}      <- compile this to best.hef
    {data_yaml}

Next step: compile/compile_hef.py  (see MANUAL.md section 7)
""")


if __name__ == "__main__":
    main()


# ============================================================
# COLAB INSTRUCTIONS
# ============================================================
# 1. Runtime > Change runtime type > Hardware accelerator > T4 GPU > Save.
# 2. Upload Golf_Ball_Small.zip to the root of your Google Drive. The zip must
#    unpack to Golf_Ball_Small/{Annotations,JPEGImages}.
# 3. Upload this script (training/golf_ball_train_colab.py) via the Files panel.
# 4. Mount Drive FIRST, in its own cell (drive.mount only works in a cell, not
#    inside `!python ...`):
#        from google.colab import drive
#        drive.mount('/content/drive')
# 5. Then run:  !python golf_ball_train_colab.py
# 6. The script copies best.pt + best.onnx + golf_data.yaml to
#    /content/drive/MyDrive/golf_ball_trained/ when training finishes.
# 7. Download best.onnx (and golf_data.yaml) for the DFC compile step.
# ============================================================
