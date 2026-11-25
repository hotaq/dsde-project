"""Geospatial view: cameras on a Bangkok basemap, coloured by a traffic metric, per day/hour or averaged."""
import base64
import io
import json

import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st
from PIL import Image

from common import ROOT, load
from kde import kde

METRICS = {
    "ความหนาแน่น (เทียบปกติของกล้อง)": "congestion",
    "รถต่อภาพ": "vehicles",
    "PCU ต่อภาพ": "pcu",
    "รถยนต์ต่อภาพ": "car",
    "มอเตอร์ไซค์ต่อภาพ": "motorcycle",
    "รถบัสต่อภาพ": "bus",
    "รถบรรทุกต่อภาพ": "truck",
    "ฝน (มม./ชม.)": "precipitation",
}
RAMP = np.array([[217, 217, 217], [94, 182, 168], [15, 118, 110], [8, 60, 56]])  # grey → teal, low → high
# pydeck turns plain strings into data accessors; literal string props (units, aggregation) need inner quotes

ROAD_CLASSES = ["motorway", "trunk", "primary", "other"]
ROAD_WIDTH = {"motorway": 5, "trunk": 4, "primary": 2}
VIEW = pdk.ViewState(latitude=13.76, longitude=100.52, zoom=10.6)

st.set_page_config(page_title="Map · Bangkok CCTV Traffic", layout="wide")
st.title("แผนที่จราจร Bangkok CCTV")


@st.cache_data
def hourly() -> pd.DataFrame:
    df = load()
    keys = ["camera_id", "location", "location_detail", "latitude", "longitude", "dist_center_km",
            "road_class", "date", "day", "hour", "day_type"]
    return df.groupby(keys, as_index=False)[list(METRICS.values())].mean()


@st.cache_data
def roads() -> tuple[list, list]:
    path = ROOT / "data/external/roads.json"
    if not path.exists():  # produced by src/scrape_roads.py
        return [], []
    r = json.loads(path.read_text())
    flip = lambda pts: [[lon, lat] for lat, lon in pts]  # roads.json is [lat, lon]; deck.gl wants [lon, lat]
    return ([{"path": flip(x["pts"]), "w": ROAD_WIDTH[x["type"]]} for x in r["roads"]],
            [{"path": flip(p)} for p in r["river"]])


def ramp(t: np.ndarray) -> np.ndarray:
    """0..1 → RGB along RAMP."""
    t = np.clip(t, 0, 1) * (len(RAMP) - 1)
    stops = np.arange(len(RAMP))
    return np.stack([np.interp(t, stops, RAMP[:, c]) for c in range(3)], axis=-1)


def colours(v: pd.Series, lo: float, hi: float) -> list:
    return ramp(((v - lo) / (hi - lo or 1)).to_numpy()).astype(int).tolist()


def png_uri(t: np.ndarray, alpha: np.ndarray) -> str:
    rgba = np.dstack([ramp(t), np.clip(alpha, 0, 1) * 210]).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


h = hourly()
if "vehicles" not in h:
    st.warning("No detections yet — run YOLO first (see README).")
    st.stop()

sb = st.sidebar
label = sb.selectbox("ตัวชี้วัด", list(METRICS))
metric = METRICS[label]
period = sb.radio("ช่วงเวลา", ["วันและชั่วโมง", "เฉลี่ยหลายวัน"], horizontal=True)
if period == "วันและชั่วโมง":
    days = h.drop_duplicates("day").sort_values("date").day.tolist()
    day = sb.selectbox("วัน", days)
    hour = sb.slider("ชั่วโมง", int(h.hour.min()), int(h.hour.max()), 18)
    sel = h[(h.day == day) & (h.hour == hour)]
    when = f"{day} {hour:02d}:00"
else:
    day_types = sb.multiselect("ประเภทวัน", sorted(h.day_type.unique()), sorted(h.day_type.unique()))
    h0, h1 = sb.slider("ช่วงชั่วโมง", int(h.hour.min()), int(h.hour.max()), (7, 9))
    sel = h[h.day_type.isin(day_types) & h.hour.between(h0, h1)]
    when = f"เฉลี่ย {h0:02d}:00–{h1:02d}:59 · {', '.join(day_types)}"
layer_kind = sb.radio("รูปแบบแผนที่", ["จุดกล้อง", "หกเหลี่ยม 3D", "Heatmap", "KDE"])
if layer_kind == "KDE":
    bw = sb.slider("Bandwidth (กม.)", 0.3, 5.0, 1.5, 0.1, help="ความกว้างของ kernel: เล็ก = เห็นรายจุด, ใหญ่ = เห็นภาพรวมเขต")
    kde_mode = sb.radio("พื้นผิว KDE", ["ความหนาแน่นถ่วงน้ำหนัก", "ค่าเฉลี่ยเชิงพื้นที่"],
                        help="ถ่วงน้ำหนัก = KDE ของตำแหน่งกล้อง × ค่า (ที่ที่กล้องถี่จะเด่นด้วย); "
                             "ค่าเฉลี่ยเชิงพื้นที่ = KDE ถ่วงน้ำหนัก ÷ KDE ของกล้อง (ตัดผลความถี่ของกล้องออก)")
show_roads = sb.checkbox("แสดงถนนสายหลัก (OSM)", True)
road_classes = sb.multiselect("ถนนที่ใกล้กล้องที่สุด (OSM)", ROAD_CLASSES, ROAD_CLASSES,
                              help="other = ห่างถนน motorway/trunk/primary เกิน 150 ม.")
sel = sel[sel.road_class.isin(road_classes)]

cams = sel.groupby(["camera_id", "location", "location_detail", "latitude", "longitude", "dist_center_km", "road_class"],
                   as_index=False)[metric].mean().dropna(subset=[metric])
if cams.empty:
    st.info("ไม่มีข้อมูลในช่วงเวลาที่เลือก")
    st.stop()

# fixed colour bounds over the whole week, so colours mean the same thing at every hour
lo, hi = h[metric].quantile([0.05, 0.95])
cams["color"] = colours(cams[metric], lo, hi)
cams["radius"] = 120 + 380 * ((cams[metric] - lo) / (hi - lo or 1)).clip(0, 1)
cams["value"] = cams[metric].round(2).astype(str)

layers = []
if show_roads:
    road_paths, river = roads()
    layers += [
        pdk.Layer("PathLayer", river, get_path="path", get_color=[150, 190, 220], get_width=60, width_min_pixels=2),
        pdk.Layer("PathLayer", road_paths, get_path="path", get_color=[120, 120, 120, 140], get_width="w",
                  width_units="'pixels'"),
    ]
if layer_kind == "จุดกล้อง":
    layers.append(pdk.Layer("ScatterplotLayer", cams, get_position=["longitude", "latitude"], get_fill_color="color",
                            get_radius="radius", get_line_color=[40, 40, 40], line_width_min_pixels=1, stroked=True,
                            pickable=True, opacity=0.85))
    tooltip = {"html": f"<b>{{location}}</b><br/>{{location_detail}}<br/>{label}: <b>{{value}}</b>"}
elif layer_kind == "หกเหลี่ยม 3D":
    # ponytail: hexagons average the cameras inside them; 100 cameras → sparse cells, best read as a district overview
    layers.append(pdk.Layer("HexagonLayer", cams, get_position=["longitude", "latitude"], get_color_weight=metric,
                            get_elevation_weight=metric, color_aggregation="'MEAN'", elevation_aggregation="'MEAN'",
                            radius=1200, extruded=True, elevation_scale=3, color_domain=[float(lo), float(hi)], elevation_domain=[0, float(hi)], coverage=0.9, pickable=True,
                            color_range=RAMP.tolist()))
    tooltip = {"html": f"{label} (เฉลี่ยในช่อง): <b>{{elevationValue}}</b><br/>กล้อง: {{count}}"}
    VIEW = pdk.ViewState(latitude=13.74, longitude=100.52, zoom=10.6, pitch=45, bearing=-15)
elif layer_kind == "KDE":
    v = cams[metric].clip(lower=0).to_numpy()
    if v.sum() <= 0:
        st.info("ค่าเป็นศูนย์ทุกกล้องในช่วงนี้ — ไม่มีอะไรให้ประมาณความหนาแน่น")
        st.stop()
    dens, bounds = kde(cams.latitude, cams.longitude, v, bw)
    cover, _ = kde(cams.latitude, cams.longitude, np.ones(len(v)), bw)  # where cameras actually are
    seen = cover / cover.max()
    if kde_mode == "ค่าเฉลี่ยเชิงพื้นที่":
        # Nadaraya–Watson: Σ vᵢK / Σ K, on the same fixed colour scale as the points
        surface = dens * v.sum() / (cover * len(v))
        img = png_uri((surface - lo) / (hi - lo or 1), np.clip(seen * 8, 0, 1))  # fade out far from any camera
        kde_note = f"ค่าเฉลี่ยถ่วงด้วย kernel (สี = {lo:.2f} → {hi:.2f})"
    else:
        img = png_uri(dens / dens.max(), np.sqrt(dens / dens.max()) * 1.3)
        kde_note = "ความหนาแน่นถ่วงน้ำหนัก (สีปรับตามค่าสูงสุดของภาพนี้)"
    layers += [
        pdk.Layer("BitmapLayer", image=f"'{img}'", bounds=bounds, opacity=0.85),
        pdk.Layer("ScatterplotLayer", cams, get_position=["longitude", "latitude"], get_fill_color=[30, 30, 30],
                  get_radius=60, radius_min_pixels=2, pickable=True),
    ]
    tooltip = {"html": f"<b>{{location}}</b><br/>{{location_detail}}<br/>{label}: <b>{{value}}</b>"}
else:
    layers.append(pdk.Layer("HeatmapLayer", cams, get_position=["longitude", "latitude"], get_weight=metric,
                            radius_pixels=60, color_range=RAMP[1:].tolist()))
    tooltip = None

if layer_kind == "KDE":
    st.caption(f"KDE · {kde_note} · bandwidth {bw:.1f} กม. · Gaussian kernel · จุดดำ = กล้อง")
st.caption(f"{label} · {when} · {len(cams)} กล้อง · สีเทา → เขียวเข้ม = {lo:.2f} → {hi:.2f} (ช่วง 5–95% ทั้งสัปดาห์)")
st.pydeck_chart(pdk.Deck(layers=layers, initial_view_state=VIEW, map_style="light", tooltip=tooltip), height=620)

c1, c2 = st.columns(2)
c1.subheader("กล้องที่ค่าสูงสุดในช่วงที่เลือก")
c1.dataframe(cams.nlargest(10, metric)[["location", "location_detail", metric]], hide_index=True,
             column_config={metric: st.column_config.NumberColumn(label, format="%.2f")})
c2.subheader("ค่า เทียบระยะห่างจากใจกลางเมือง")
c2.scatter_chart(cams, x="dist_center_km", y=metric, color="#0F766E", x_label="ระยะจากใจกลาง (กม.)", y_label=label)

st.subheader("ตามประเภทถนนที่ใกล้กล้องที่สุด (OSM)")
by_road = cams.groupby("road_class")[metric].agg(["size", "mean"]).reindex(ROAD_CLASSES).dropna()
by_road.columns = ["กล้อง", label]
st.dataframe(by_road.round(2))
st.caption("ตัวอย่างมีแค่ 100 กล้อง: motorway (2) และ trunk (4) น้อยเกินกว่าจะสรุปได้")
