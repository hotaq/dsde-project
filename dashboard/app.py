"""Streamlit dashboard. Run: streamlit run dashboard/app.py"""
from pathlib import Path

import altair as alt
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


st.set_page_config(page_title="Bangkok CCTV Traffic", layout="wide")
st.title("Bangkok CCTV Traffic")
df = load()

if "vehicles" not in df:
    st.warning("No detections yet — run YOLO on Kaggle (see README) and download to data/processed/detections/.")
    st.bar_chart(df.groupby("hour").size())
    st.stop()

cams = ["ทุกกล้อง"] + sorted(df.location.unique())
cam = st.sidebar.selectbox("กล้อง", cams)
view = df if cam == "ทุกกล้อง" else df[df.location == cam]

c1, c2, c3 = st.columns(3)
c1.metric("Images", f"{len(view):,}")
c2.metric("Cameras", view.camera_id.nunique())
c3.metric("Avg vehicles / frame", f"{view.vehicles.mean():.1f}")

st.caption("ความหนาแน่น = PCU ของภาพ ÷ ค่ากลางของกล้องนั้น (1.0 = ปกติของกล้องนั้น, 2.0 = รถมากเป็น 2 เท่า)")

st.subheader("ความหนาแน่นเฉลี่ย รายวัน × รายชั่วโมง")
grid = view.groupby(["day", "date", "hour"], as_index=False).congestion.mean()
st.altair_chart(alt.Chart(grid).mark_rect().encode(
    x=alt.X("hour:O", title="ชั่วโมง"),
    y=alt.Y("day:N", title=None, sort=alt.EncodingSortField("date")),
    color=alt.Color("congestion:Q", title="ความหนาแน่น", scale=alt.Scale(scheme="teals")),
    tooltip=["day", "hour", alt.Tooltip("congestion:Q", format=".2f")],
), use_container_width=True)

st.subheader("การกระจายของความหนาแน่น รายชั่วโมง")
st.altair_chart(alt.Chart(view).mark_boxplot(extent="min-max", size=14).encode(
    x=alt.X("hour:O", title="ชั่วโมง"),
    xOffset="day_type:N",
    y=alt.Y("congestion:Q", title="ความหนาแน่น", scale=alt.Scale(zero=False)),
    color=alt.Color("day_type:N", title=None, scale=alt.Scale(range=[ACCENT, "#A6A6A6"])),
), use_container_width=True)

st.subheader("แผนที่ความหนาแน่น ตามวันและเวลา")
m1, m2 = st.columns([1, 3])
day = m1.selectbox("วัน", sorted(df.day.unique(), key=lambda d: df.loc[df.day == d, "date"].iloc[0]))
hour = m2.slider("ชั่วโมง", int(df.hour.min()), int(df.hour.max()), 18)
snap = df[(df.day == day) & (df.hour == hour)].groupby(
    ["camera_id", "location", "latitude", "longitude"], as_index=False).congestion.mean()
# colour: grey at normal level, accent when the camera is busier than usual
snap["color"] = snap.congestion.map(lambda c: ACCENT if c >= 1.5 else "#A6A6A6")
st.map(snap, latitude="latitude", longitude="longitude", size=snap.congestion.clip(upper=4) * 60, color="color")
st.caption("สีเขียว = รถมากกว่าปกติของกล้องนั้น ≥ 1.5 เท่า")

if "precipitation" in view:
    st.subheader("ฝน กับ ปริมาณรถ")
    st.scatter_chart(view.groupby(["camera_id", "ts_hour"])[["precipitation", "congestion"]].mean(),
                     x="precipitation", y="congestion")

st.subheader("กล้องที่หนาแน่นที่สุด (ค่าเฉลี่ยรถต่อภาพ)")
by_cam = df.groupby(["camera_id", "location"], as_index=False).vehicles.mean()
st.dataframe(by_cam.sort_values("vehicles", ascending=False).head(15), hide_index=True)
