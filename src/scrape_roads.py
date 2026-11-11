"""Major roads + Chao Phraya river around the cameras, from the OpenStreetMap Overpass API (free, no key).

Used as the base map of the 3D dashboard. Output: data/external/roads.json
  {"bbox": [s, w, n, e], "roads": [{"type": "primary", "pts": [[lat, lon], ...]}], "river": [[[lat, lon], ...], ...]}
"""
import json
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/external/roads.json"
PAD = 0.02  # degrees (~2 km) around the outermost cameras


def overpass(query: str) -> dict:
    data = urllib.parse.urlencode({"data": query}).encode()
    req = urllib.request.Request("https://overpass-api.de/api/interpreter", data=data,
                                 headers={"User-Agent": "dsde-course-project/1.0"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.load(r)


def main() -> None:
    cams = pd.read_csv(ROOT / "data/raw/cctv_info.csv")
    s, w = cams.latitude.min() - PAD, cams.longitude.min() - PAD
    n, e = cams.latitude.max() + PAD, cams.longitude.max() + PAD
    bbox = f"{s},{w},{n},{e}"
    res = overpass(f"""[out:json][timeout:120];
        (way["highway"~"^(motorway|trunk|primary)$"]({bbox});
         way["waterway"="river"]["name:en"~"Chao Phraya"]({bbox}););
        out geom;""")

    roads, river = [], []
    for el in res["elements"]:
        pts = [[round(p["lat"], 5), round(p["lon"], 5)] for p in el.get("geometry", [])]
        if len(pts) < 2:
            continue
        tags = el.get("tags", {})
        if "waterway" in tags:
            river.append(pts)
        else:
            roads.append({"type": tags["highway"], "pts": pts})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"bbox": [s, w, n, e], "roads": roads, "river": river}, separators=(",", ":")))
    print(f"{len(roads)} road ways, {len(river)} river ways → {OUT.relative_to(ROOT)} ({OUT.stat().st_size/1e3:.0f} KB)")


if __name__ == "__main__":
    main()
