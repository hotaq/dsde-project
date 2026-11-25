"""Feature engineering that needs no object detector.

1. Image features (per frame, OpenCV): lighting, colour, blur, clutter, motion vs previous frame.
   Cached in data/processed/image_features.parquet (~1 min on 10 cores).
2. Joined feature table: image features + time + weather (with lags) + camera-level.
   Output: data/processed/features.parquet
"""
import json
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed"
IMG_CACHE = PROC / "image_features.parquet"
OUT = PROC / "features.parquet"

MOTION_SIZE = (88, 72)   # frames are 352x288; quarter size is enough for frame differencing
MAX_GAP = pd.Timedelta("30min")  # longer gaps make the previous frame meaningless for motion
CITY_CENTER = (13.7456, 100.5341)  # Siam
ROAD_NEAR_M = 150  # farther than this from every motorway/trunk/primary -> road_class "other"


def frame_features(gray: np.ndarray, hsv: np.ndarray) -> dict:
    return {
        "brightness": gray.mean(),                                # night / dusk / glare
        "contrast": gray.std(),                                   # fog, haze, rain on lens
        "saturation": hsv[..., 1].mean(),                         # overcast/rain washes out colour
        "sharpness": cv2.Laplacian(gray, cv2.CV_64F).var(),       # blur, droplets on lens
        "edge_density": (cv2.Canny(gray, 100, 200) > 0).mean(),   # scene clutter ~ vehicles
    }


def camera_features(group: pd.DataFrame) -> list[dict]:
    """Process one camera's frames in time order (needed for the motion feature)."""
    rows, prev, prev_ts = [], None, None
    for path, ts in zip(group["path"], group["ts"]):
        img = cv2.imread(str(ROOT / path))
        if img is None:
            rows.append({"path": path, "readable": False})
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, MOTION_SIZE, interpolation=cv2.INTER_AREA).astype(np.int16)
        motion = np.abs(small - prev).mean() if prev is not None and ts - prev_ts <= MAX_GAP else np.nan
        rows.append({"path": path, "readable": True, "motion": motion,
                     **frame_features(gray, cv2.cvtColor(img, cv2.COLOR_BGR2HSV))})
        prev, prev_ts = small, ts
    return rows


def image_features(index: pd.DataFrame) -> pd.DataFrame:
    if IMG_CACHE.exists():
        return pd.read_parquet(IMG_CACHE)
    groups = [g.sort_values("ts") for _, g in index.query("~suspect").groupby("camera_id")]
    with Pool() as pool:
        rows = [r for cam in pool.map(camera_features, groups) for r in cam]
    df = pd.DataFrame(rows)
    df.to_parquet(IMG_CACHE, index=False)
    return df


def haversine_km(lat, lon, lat0, lon0):
    lat, lon, lat0, lon0 = map(np.radians, (lat, lon, lat0, lon0))
    a = np.sin((lat - lat0) / 2) ** 2 + np.cos(lat) * np.cos(lat0) * np.sin((lon - lon0) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def nearest_road(lat, lon) -> pd.DataFrame:
    """Distance (m) to the nearest OSM motorway/trunk/primary segment (scrape_roads.py) and its class."""
    roads = json.loads((ROOT / "data/external/roads.json").read_text())["roads"]
    seg = [(p, q, r["type"]) for r in roads for p, q in zip(r["pts"], r["pts"][1:])]
    kind = np.array([k for *_, k in seg])
    kx, ky = 111_320 * np.cos(np.radians(np.mean(lat))), 110_570  # metres per degree (flat-earth, city scale)
    xy = lambda ll: np.c_[ll[:, 1] * kx, ll[:, 0] * ky]
    a, b = xy(np.array([p for p, *_ in seg]))[None], xy(np.array([q for _, q, _ in seg]))[None]
    pt = xy(np.c_[lat, lon])[:, None]
    ab = b - a
    t = np.clip(((pt - a) * ab).sum(-1) / np.maximum((ab ** 2).sum(-1), 1e-9), 0, 1)
    d = np.linalg.norm(pt - (a + t[..., None] * ab), axis=-1)  # cameras x segments
    i = d.argmin(1)
    dist = d[np.arange(len(i)), i]
    return pd.DataFrame({"road_dist_m": dist.round(1), "road_class": np.where(dist <= ROAD_NEAR_M, kind[i], "other")})


def build() -> pd.DataFrame:
    index = pd.read_parquet(PROC / "images.parquet")

    # camera-level: uptime is computed before dropping offline frames
    cam = index.groupby("camera_id").agg(uptime=("suspect", lambda s: 1 - s.mean()),
                                         latitude=("latitude", "first"), longitude=("longitude", "first"))
    cam["dist_center_km"] = haversine_km(cam.latitude, cam.longitude, *CITY_CENTER)
    cam[["road_dist_m", "road_class"]] = nearest_road(cam.latitude.to_numpy(), cam.longitude.to_numpy()).to_numpy()

    df = index.query("~suspect").merge(image_features(index), on="path", validate="one_to_one")
    df = df[df.readable].drop(columns="readable")

    # time
    df["minute_of_day"] = df.ts.dt.hour * 60 + df.ts.dt.minute
    df["is_weekend"] = df.ts.dt.day_of_week >= 5
    df["is_rush_hour"] = df.hour.isin([7, 8, 9, 16, 17, 18, 19])
    # lighting relative to the camera's own daytime level, so cameras with different exposure compare
    df["rel_brightness"] = df.brightness / df.groupby("camera_id").brightness.transform("median")

    # weather: current hour + lags (rain effect on traffic is often delayed)
    w = pd.read_parquet(ROOT / "data/external/weather.parquet").sort_values(["camera_id", "ts"])
    g = w.groupby("camera_id").precipitation
    w["precip_lag1h"] = g.shift(1)
    w["precip_3h"] = g.transform(lambda s: s.rolling(3, min_periods=1).sum())
    w["is_raining"] = w.precipitation >= 0.1
    df["ts_hour"] = df.ts.dt.floor("h")
    df = df.merge(w.rename(columns={"ts": "ts_hour"}), on=["camera_id", "ts_hour"], how="left",
                  validate="many_to_one")
    # observed rain at Don Mueang (METAR): any rain report within the hour
    m = pd.read_parquet(ROOT / "data/external/metar.parquet").query("station == 'VTBD'")
    obs = m.groupby(m.ts.dt.floor("h")).rain.any().rename("metar_rain")
    df = df.merge(obs, left_on="ts_hour", right_index=True, how="left")

    df = df.merge(cam[["uptime", "dist_center_km", "road_dist_m", "road_class"]], left_on="camera_id", right_index=True)
    return df


if __name__ == "__main__":
    la, lo = json.loads((ROOT / "data/external/roads.json").read_text())["roads"][0]["pts"][0]
    assert nearest_road(np.array([la]), np.array([lo])).road_dist_m[0] < 1  # a point on a road is 0 m away
    df = build()
    df.to_parquet(OUT, index=False)
    print(f"{len(df)} rows × {df.shape[1]} cols → {OUT.relative_to(ROOT)}")
