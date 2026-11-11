"""Hourly weather at every camera location from the Open-Meteo archive API (free, no key).

Output: data/external/weather.parquet (camera_id, ts, precipitation, ...)
"""
import json
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/external/weather.parquet"
VARS = "temperature_2m,precipitation,rain,cloud_cover,relative_humidity_2m"


def fetch(cams: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    # one request for all locations: Open-Meteo accepts comma-separated coordinates
    q = urllib.parse.urlencode({
        "latitude": ",".join(cams.latitude.astype(str)),
        "longitude": ",".join(cams.longitude.astype(str)),
        "start_date": start, "end_date": end,
        "hourly": VARS, "timezone": "Asia/Bangkok",
    })
    with urllib.request.urlopen(f"https://archive-api.open-meteo.com/v1/archive?{q}", timeout=60) as r:
        data = json.load(r)
    data = data if isinstance(data, list) else [data]

    frames = []
    for cam, loc in zip(cams.camera_id, data):
        df = pd.DataFrame(loc["hourly"])
        df["ts"] = pd.to_datetime(df.pop("time")).dt.tz_localize("Asia/Bangkok")
        df["camera_id"] = cam
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    images = pd.read_parquet(ROOT / "data/processed/images.parquet")
    cams = images.drop_duplicates("camera_id")[["camera_id", "latitude", "longitude"]]
    weather = fetch(cams, str(images.date.min()), str(images.date.max()))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    weather.to_parquet(OUT, index=False)
    print(f"{len(weather)} hourly rows for {weather.camera_id.nunique()} cameras → {OUT.relative_to(ROOT)}")
