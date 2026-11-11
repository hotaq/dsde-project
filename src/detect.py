"""Count vehicles/people in every CCTV image with YOLO. Built to run on a GPU (Kaggle / Colab).

Reads JPEGs straight from cctv_images.zip (no extraction, so Thai filenames can't break paths).
Dark frames (after sunset or brightness < DARK_BRIGHTNESS) get CLAHE contrast enhancement before
detection; for those frames the counts on the raw image are kept too (`raw_*`) to measure the effect.

Writes one parquet per camera to --out, so a dropped Colab session resumes where it stopped.
Join key with the local tables: (camera_id, stamp) where stamp = "YYYYMMDD_HHMMSS" from the filename.

Kaggle:  pushed by kaggle/kernel-metadata.json (downloads the zip from the course Drive itself)
Colab:   !python detect.py --zip /content/cctv_images.zip --out /content/drive/MyDrive/detections
"""
import argparse
import re
import subprocess
import sys
import zipfile
from pathlib import Path

try:
    import cv2, numpy as np, pandas as pd
    from ultralytics import YOLO
except ImportError:  # fresh Kaggle/Colab runtime
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ultralytics", "gdown"])
    import cv2, numpy as np, pandas as pd
    from ultralytics import YOLO

ZIP_DRIVE_ID = "1mHP-N0qtbBy5IxhjZVovP_8g1Hw2H7dO"  # cctv_images.zip in the course Drive folder
NAME_RE = re.compile(r"(\d+)/\1_.*_(\d{8}_\d{6})\.jpg$")
CLASSES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
MIN_BYTES = 5_000            # offline cameras serve a ~1.4 KB blank frame (see ingest.py)
DARK_BRIGHTNESS = 90         # ~6% of frames; daytime shade + most night frames
SUNSET_MINUTE = 18 * 60 + 40  # Bangkok sunset, late Aug 2026 ≈ 18:37
CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def enhance(img: np.ndarray) -> np.ndarray:
    """CLAHE on the lightness channel only, so colours (taxi pink/green, bus red) are kept."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = CLAHE.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def is_dark(img: np.ndarray, stamp: str) -> bool:
    minute = int(stamp[9:11]) * 60 + int(stamp[11:13])
    return minute >= SUNSET_MINUTE or cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean() < DARK_BRIGHTNESS


def counts(result, prefix="") -> dict:
    ids = result.boxes.cls.int().tolist()
    out = {prefix + name: ids.count(c) for c, name in CLASSES.items()}
    out[prefix + "conf_mean"] = float(result.boxes.conf.mean()) if ids else np.nan
    return out


def main(zip_path: Path, out: Path, model: str, conf: float, batch: int) -> None:
    if not zip_path.exists():
        import gdown
        gdown.download(id=ZIP_DRIVE_ID, output=str(zip_path), quiet=False)
    out.mkdir(parents=True, exist_ok=True)
    yolo = YOLO(model)
    predict = lambda imgs: yolo.predict(imgs, conf=conf, classes=list(CLASSES), verbose=False)

    with zipfile.ZipFile(zip_path) as zf:
        by_cam: dict[int, list] = {}
        for info in zf.infolist():
            m = NAME_RE.search(info.filename)
            if m and info.file_size >= MIN_BYTES:
                by_cam.setdefault(int(m[1]), []).append((m[2], info))

        for cam, items in sorted(by_cam.items()):
            dest = out / f"{cam}.parquet"
            if dest.exists():
                continue
            rows = []
            for i in range(0, len(items), batch):
                chunk = items[i:i + batch]
                imgs = [cv2.imdecode(np.frombuffer(zf.read(info), np.uint8), cv2.IMREAD_COLOR) for _, info in chunk]
                keep = [(s, im) for (s, _), im in zip(chunk, imgs) if im is not None]
                dark = [is_dark(im, s) for s, im in keep]
                main_res = predict([enhance(im) if d else im for (_, im), d in zip(keep, dark)])
                raw_idx = [k for k, d in enumerate(dark) if d]
                raw_res = dict(zip(raw_idx, predict([keep[k][1] for k in raw_idx]))) if raw_idx else {}
                for k, ((stamp, _), d, r) in enumerate(zip(keep, dark, main_res)):
                    row = {"camera_id": cam, "stamp": stamp, "dark": d, **counts(r)}
                    if d:
                        row.update(counts(raw_res[k], "raw_"))
                    rows.append(row)
            pd.DataFrame(rows).to_parquet(dest, index=False)
            print(f"camera {cam}: {len(rows)} images, {sum(r['dark'] for r in rows)} dark", flush=True)


if __name__ == "__main__":
    kaggle = Path("/kaggle/working").exists()
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=Path, default=Path("/kaggle/temp/cctv_images.zip" if kaggle else "data/raw/cctv_images.zip"))
    ap.add_argument("--out", type=Path, default=Path("/kaggle/working/detections" if kaggle else "data/processed/detections"))
    ap.add_argument("--model", default="yolo11m.pt")  # GPU run: m is the size/accuracy sweet spot for small night vehicles
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()
    a.zip.parent.mkdir(parents=True, exist_ok=True)
    main(a.zip, a.out, a.model, a.conf, a.batch)
