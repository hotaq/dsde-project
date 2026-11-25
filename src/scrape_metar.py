"""Observed weather at Bangkok's two airports (METAR, via Iowa Environmental Mesonet; free, no key).

Ground truth for rain: Open-Meteo is a model reanalysis, METAR is what the observer reported (-RA, TSRA, ...).
VTBD = Don Mueang (~10 km north of the cameras), VTBS = Suvarnabhumi (~25 km east).
Output: data/external/metar.parquet (station, ts, p01m, wxcodes, rain)
"""
import urllib.parse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/external/metar.parquet"


def fetch(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    q = urllib.parse.urlencode([("station", "VTBD"), ("station", "VTBS"), ("data", "p01m"), ("data", "wxcodes"),
                                ("year1", start.year), ("month1", start.month), ("day1", start.day),
                                ("year2", end.year), ("month2", end.month), ("day2", end.day),
                                ("tz", "Asia/Bangkok"), ("format", "onlycomma"), ("missing", "empty")])
    df = pd.read_csv(f"https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?{q}")
    df["ts"] = pd.to_datetime(df.pop("valid")).dt.tz_localize("Asia/Bangkok")
    df["rain"] = df.wxcodes.fillna("").str.contains("RA")  # RA, -RA, TSRA, SHRA ... (DZ/VCSH not counted)
    return df


if __name__ == "__main__":
    images = pd.read_parquet(ROOT / "data/processed/images.parquet")
    metar = fetch(pd.Timestamp(images.date.min()), pd.Timestamp(images.date.max()) + pd.Timedelta(days=1))
    metar.to_parquet(OUT, index=False)
    print(f"{len(metar)} reports from {metar.station.nunique()} stations, {metar.rain.sum()} with rain → "
          f"{OUT.relative_to(ROOT)}")
