"""Aggregate per-image data to camera × date × hour for the BI dashboard (Looker Studio via Google Sheets).

Output: data/processed/bi_hourly.csv  (~11k rows, one per camera-hour)
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed"
VEHICLES = ["car", "motorcycle", "bus", "truck"]
PCU = {"car": 1.0, "motorcycle": 0.5, "bus": 2.0, "truck": 2.0}  # passenger-car units


def build() -> pd.DataFrame:
    df = pd.read_parquet(PROC / "features.parquet")
    det = pd.concat(map(pd.read_parquet, (PROC / "detections").glob("*.parquet")))
    det["ts"] = pd.to_datetime(det.pop("stamp"), format="%Y%m%d_%H%M%S").dt.tz_localize("Asia/Bangkok")
    df = df.merge(det, on=["camera_id", "ts"], validate="one_to_one")
    df["vehicles"] = df[VEHICLES].sum(axis=1)
    df["pcu"] = sum(df[v] * w for v, w in PCU.items())
    # each camera sees a different road area: compare a frame with its own camera's typical level
    df["congestion"] = df.pcu / df.groupby("camera_id").pcu.transform("median").clip(lower=1)

    keys = ["camera_id", "location", "location_detail", "latitude", "longitude", "date", "hour", "is_weekend"]
    out = df.groupby(keys, as_index=False).agg(
        images=("path", "size"),
        vehicles=("vehicles", "mean"), car=("car", "mean"), motorcycle=("motorcycle", "mean"),
        bus=("bus", "mean"), truck=("truck", "mean"), person=("person", "mean"),
        pcu=("pcu", "mean"), congestion=("congestion", "mean"),
        dark_share=("dark", "mean"), precipitation=("precipitation", "mean"),
        temperature=("temperature_2m", "mean"), brightness=("brightness", "mean"),
    )
    out["lat_lon"] = out.latitude.astype(str) + "," + out.longitude.astype(str)  # Looker Studio geo field
    out["weekday"] = pd.to_datetime(out.date).dt.day_name()
    out["day_type"] = out.is_weekend.map({True: "Weekend", False: "Weekday"})
    out["is_raining"] = out.precipitation >= 0.1
    return out.drop(columns=["latitude", "longitude", "is_weekend"]).round(3)


def dashboard_json(out: pd.DataFrame) -> dict:
    """Compact camera × slot matrices for the three.js dashboard (dashboard/web)."""
    out = out.assign(slot=out.date.astype(str) + " " + out.hour.astype(str).str.zfill(2))
    slots = sorted(out.slot.unique())
    cams = out.drop_duplicates("camera_id").sort_values("camera_id")
    lat, lon = (cams.lat_lon.str.split(",", expand=True).astype(float)[i] for i in (0, 1))

    def matrix(col):
        m = out.pivot_table(index="camera_id", columns="slot", values=col).reindex(index=cams.camera_id, columns=slots)
        return [[None if pd.isna(v) else round(float(v), 2) for v in row] for row in m.to_numpy()]

    per_slot = out.groupby("slot")
    return {
        "slots": slots,
        "cams": [{"id": int(c), "name": n, "detail": d, "lat": la, "lon": lo}
                 for c, n, d, la, lo in zip(cams.camera_id, cams.location, cams.location_detail, lat, lon)],
        "congestion": matrix("congestion"),
        "vehicles": matrix("vehicles"),
        "classes": {v: per_slot[v].mean().reindex(slots).round(2).tolist() for v in VEHICLES},
        "rain": per_slot.precipitation.mean().reindex(slots).round(2).tolist(),
        "dark": per_slot.dark_share.mean().reindex(slots).round(2).tolist(),
        "images": int(out.images.sum()),
    }


if __name__ == "__main__":
    import json
    out = build()
    path = PROC / "bi_hourly.csv"
    out.to_csv(path, index=False)
    print(f"{len(out)} rows × {out.shape[1]} cols → {path.relative_to(ROOT)} ({path.stat().st_size/1e6:.1f} MB)")
    (PROC / "dashboard.json").write_text(json.dumps(dashboard_json(out), ensure_ascii=False, separators=(",", ":")))
    print(f"→ data/processed/dashboard.json ({(PROC / 'dashboard.json').stat().st_size/1e3:.0f} KB)")
