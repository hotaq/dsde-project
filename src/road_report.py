"""Traffic by nearest OSM road class / distance (camera level). Run after features.py + detections.

Output: docs/figures/road_class.png, table printed. 100 cameras only: small groups (motorway, trunk) are anecdotes.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dashboard"))
from common import load  # noqa: E402

TEAL, GREY = "#0F766E", "#A6A6A6"
ORDER = ["motorway", "trunk", "primary", "other"]
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})


def main() -> None:
    d = load()
    cam = d.groupby(["camera_id", "road_class"], as_index=False).agg(
        dist=("road_dist_m", "first"), veh=("vehicles", "mean"), cong=("congestion", "mean"))
    by = cam.groupby("road_class").agg(cams=("camera_id", "size"), veh=("veh", "mean"), cong=("cong", "mean")).reindex(ORDER)
    near = cam.dist <= 150
    rho = cam.dist.rank().corr(cam.veh.rank())  # Spearman without scipy
    print(by.round(2), f"\nnear major road: {near.sum()} cams {cam.veh[near].mean():.2f} veh/frame; "
          f"off: {(~near).sum()} cams {cam.veh[~near].mean():.2f}; spearman(dist, veh) = {rho:.2f}")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    a1.bar(ORDER, by.veh, color=[GREY if n < 10 else TEAL for n in by.cams])
    for i, (v, n) in enumerate(zip(by.veh, by.cams)):
        a1.text(i, v, f"{v:.1f}\nn={n}", ha="center", va="bottom")
    a1.set(title="Vehicles per frame by nearest road class", ylabel="vehicles / frame", ylim=(0, by.veh.max() * 1.3))
    a2.scatter(cam.dist + 1, cam.veh, color=TEAL, alpha=0.7)
    a2.axvline(151, color=GREY, ls="--")
    a2.set(xscale="log", xlabel="distance to nearest major road (m, log)", ylabel="vehicles / frame",
           title=f"Each dot = 1 camera (Spearman ρ = {rho:.2f})")
    fig.tight_layout(); fig.savefig(ROOT / "docs/figures/road_class.png", dpi=110)


if __name__ == "__main__":
    main()
