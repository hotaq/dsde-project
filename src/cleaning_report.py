"""Charts of what preprocessing found and removed. Run after ingest.py + detect.py.

Output: docs/figures/{cleaning_funnel,cleaning_issues,clahe_effect}.png, counts printed.
"""
import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/figures"
TEAL, GREY = "#0F766E", "#A6A6A6"
VEHICLES = ["car", "motorcycle", "bus", "truck"]
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    files = sum(1 for _ in (ROOT / "data/raw/cctv_images").rglob("*.jpg"))
    im = pd.read_parquet(ROOT / "data/processed/images.parquet")
    det = pd.concat(map(pd.read_parquet, glob.glob(str(ROOT / "data/processed/detections/*.parquet"))))
    # ingest drops unparsable names and (camera, ts) duplicates; suspect = blank frame from an offline camera
    steps = {"Raw JPEG files": files, "Parsed + de-duplicated": len(im),
             "Minus blank / offline frames": int((~im.suspect).sum()), "Detected (YOLO)": len(det)}
    print(steps, "blank:", int(im.suspect.sum()), "dark share:", round(det.dark.mean(), 3))

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.barh(list(steps)[::-1], list(steps.values())[::-1], color=[TEAL, GREY, GREY, GREY])
    for i, v in enumerate(list(steps.values())[::-1]):
        ax.text(v, i, f" {v:,}", va="center")
    ax.set_xlim(55_000, 63_500)
    ax.set_title(f"Cleaning funnel: {files - len(det):,} frames removed")
    fig.tight_layout(); fig.savefig(OUT / "cleaning_funnel.png", dpi=110)

    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(13, 4.5))
    im.groupby("hour").suspect.sum().plot.bar(ax=a1, color=TEAL, title="Blank frames by hour", xlabel="hour")
    (det.assign(hour=det.stamp.str[9:11].astype(int)).groupby("hour").dark.mean() * 100).plot.bar(
        ax=a2, color=TEAL, title=f"Dark frames by hour (all: {det.dark.mean():.0%})", xlabel="hour", ylabel="%")
    per_cam = im.groupby("camera_id").size()
    a3.hist(per_cam, bins=15, color=GREY)
    a3.set(title=f"Images per camera ({per_cam.min()}–{per_cam.max()})", xlabel="images", ylabel="cameras")
    fig.tight_layout(); fig.savefig(OUT / "cleaning_issues.png", dpi=110)

    dark = det[det.dark & det.clahe_car.notna()]
    before = dark[VEHICLES].mean()  # final counts: raw image
    after = dark[[f"clahe_{v}" for v in VEHICLES]].mean().set_axis(VEHICLES)
    print("CLAHE frames:", len(dark), "vehicles/frame before→after:", round(before.sum(), 2), round(after.sum(), 2))
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = range(len(VEHICLES))
    ax.bar([i - 0.2 for i in x], before, 0.4, color=GREY, label="raw image")
    ax.bar([i + 0.2 for i in x], after, 0.4, color=TEAL, label="after CLAHE")
    ax.set_xticks(list(x), VEHICLES); ax.legend(frameon=False)
    ax.set(ylabel="detections per frame",
           title=f"CLAHE on {len(dark):,} dark frames: {before.sum():.2f} → {after.sum():.2f} vehicles/frame")
    fig.tight_layout(); fig.savefig(OUT / "clahe_effect.png", dpi=110)


if __name__ == "__main__":
    main()
