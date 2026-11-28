# Bangkok CCTV Image Analysis (2110403 DSDE-CEDT, 2026/1)

Raw BMA CCTV images → vehicle counts → joined with external data → dashboard + insights.

**Data:** 100 cameras, 61,319 images, 25–31 Aug 2026 (~90 images/camera/day), plus `cctv_info.csv` (location, lat/lon).

## Pipeline

```
data/raw/cctv_images/*.jpg ─┐
data/raw/cctv_info.csv ─────┴─ src/ingest.py ─→ data/processed/images.parquet
                                                   │
                         src/detect.py (YOLO) ─────┼─→ data/processed/detections/{camera}.parquet
                  src/scrape_weather.py ───────────┼─→ data/external/weather.parquet
                                                   ▼
                                     dashboard/app.py (Streamlit)
```

| Component | Where |
|---|---|
| 1. Data Engineering | `ingest.py` (parse/clean/join/flag suspect frames), `features.py` (feature engineering), `detect.py` (resumable per-camera extraction) |
| 2. Data Science | `notebooks/` — hourly/spatial patterns, rain effect, clustering cameras |
| 3. BI Dashboard | `dashboard/app.py` |
| 4. Insights | slides + video |
| Web scraping (3 sources) | `scrape_weather.py` (Open-Meteo hourly weather per camera), `scrape_roads.py` (OSM Overpass roads/river), `scrape_metar.py` (IEM airport METAR: observed rain at Don Mueang/Suvarnabhumi) |

## Run

One command runs the whole pipeline (steps whose output already exists are skipped):

```bash
uv venv && uv pip install -r requirements.txt
./run_all.sh                 # ingest → scrape → features → detect → reports → BI export
./run_all.sh --skip-detect   # reuse YOLO detections (e.g. from the Kaggle GPU run)
./run_all.sh --force --serve # re-run everything, then open the dashboard
```

Or step by step:

```bash
python src/ingest.py
python src/scrape_weather.py
python src/scrape_roads.py
python src/scrape_metar.py
python src/features.py          # ~30 s; image features cached in image_features.parquet
kaggle kernels push -p kaggle --accelerator NvidiaTeslaT4   # YOLO on Kaggle GPU (or run src/detect.py on Colab)
kaggle kernels output chinnaphatkhun/bangkok-cctv-yolo -p data/processed
streamlit run dashboard/app.py
```

## Status / TODO

- [x] `ingest.py` run — 61,319 images, 504 blank frames (offline camera) flagged `suspect`
- [x] `scrape_weather.py` run — 16,800 hourly rows
- [x] `features.py` run — 60,815 rows × 35 cols (image lighting/colour/blur/clutter/motion + time + weather lags + camera uptime/distance)
- [ ] **Full `detect.py` run — postponed (FE first).** Smoke-tested: ~53 ms/img on CPU → ~54 min for all images
- [x] 3/3 scraping sources. METAR (Don Mueang) reports rain in 21% of 06–21h hours vs 66% of camera-hours for Open-Meteo `precipitation ≥ 0.1` → use `metar_rain` as the observed-rain flag
- [ ] `notebooks/` analysis

`data/` is not committed — download `cctv_images.zip` + `cctv_info.csv` from the course Drive into `data/raw/`.
