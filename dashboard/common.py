"""Data loading shared by the Streamlit pages."""
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed"
VEHICLES = ["car", "motorcycle", "bus", "truck"]
# passenger-car units: how much road a vehicle takes relative to a car (standard traffic-engineering weights)
PCU = {"car": 1.0, "motorcycle": 0.5, "bus": 2.0, "truck": 2.0}
ACCENT = "#0F766E"


@st.cache_data
def load() -> pd.DataFrame:
    df = pd.read_parquet(PROC / "features.parquet")
    det_files = list((PROC / "detections").glob("*.parquet"))
    if not det_files:
        return df
    det = pd.concat(map(pd.read_parquet, det_files))
    det["ts"] = pd.to_datetime(det.pop("stamp"), format="%Y%m%d_%H%M%S").dt.tz_localize("Asia/Bangkok")
    df = df.merge(det, on=["camera_id", "ts"])
    df["vehicles"] = df[VEHICLES].sum(axis=1)
    df["pcu"] = sum(df[v] * w for v, w in PCU.items())
    # cameras see different road areas, so compare each frame with its own camera's typical level
    df["congestion"] = df.pcu / df.groupby("camera_id").pcu.transform("median").clip(lower=1)
    df["day_type"] = df.is_weekend.map({True: "เสาร์–อาทิตย์", False: "จันทร์–ศุกร์"})
    df["day"] = df.ts.dt.strftime("%a %d %b")
    return df
