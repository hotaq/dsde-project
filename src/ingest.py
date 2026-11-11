"""Build the image index: one row per CCTV image, joined with camera info.

Output: data/processed/images.parquet
"""
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
OUT = ROOT / "data/processed/images.parquet"

# {camera_id}_{location}_{detail}_{YYYYMMDD}_{HHMMSS}.jpg — location may contain "_"
NAME_RE = re.compile(r"^(\d+)_.*_(\d{8})_(\d{6})\.jpg$")
MIN_BYTES = 5_000  # offline cameras serve a ~1.4 KB blank white JPEG; real frames are ≥ ~15 KB


def parse(path: Path) -> dict | None:
    m = NAME_RE.match(path.name)
    if not m:
        return None
    cam, date, time = m.groups()
    return {
        "camera_id": int(cam),
        "ts": pd.to_datetime(date + time, format="%Y%m%d%H%M%S"),
        "path": str(path.relative_to(ROOT)),
        "bytes": path.stat().st_size,
    }


def build() -> pd.DataFrame:
    files = sorted((RAW / "cctv_images").rglob("*.jpg"))
    rows = [r for f in files if (r := parse(f))]
    print(f"parsed {len(rows)}/{len(files)} filenames")

    df = pd.DataFrame(rows).drop_duplicates(["camera_id", "ts"])
    df["ts"] = df["ts"].dt.tz_localize("Asia/Bangkok")
    df["date"] = df["ts"].dt.date
    df["hour"] = df["ts"].dt.hour
    df["weekday"] = df["ts"].dt.day_name()
    df["suspect"] = df["bytes"] < MIN_BYTES

    info = pd.read_csv(RAW / "cctv_info.csv").drop(columns=["ip_address", "image_count"])
    df = df.merge(info, on="camera_id", how="left", validate="many_to_one")
    assert df["latitude"].notna().all(), "image from a camera missing in cctv_info.csv"
    return df


if __name__ == "__main__":
    df = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    print(f"{len(df)} images, {df.camera_id.nunique()} cameras, "
          f"{df.ts.min()} → {df.ts.max()}, {df.suspect.sum()} suspect → {OUT.relative_to(ROOT)}")
