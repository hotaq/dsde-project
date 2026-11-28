#!/usr/bin/env bash
# End-to-end pipeline: raw CCTV images -> features + detections -> reports -> BI export -> dashboard.
#
# Usage:
#   ./run_all.sh                 # run every step; steps whose output already exists are skipped
#   ./run_all.sh --force         # re-run every step, even if its output exists
#   ./run_all.sh --skip-scrape   # reuse data/external/* (no network calls)
#   ./run_all.sh --skip-detect   # reuse data/processed/detections/* (YOLO is slow on CPU)
#   ./run_all.sh --serve         # open the Streamlit dashboard at the end
#
# Needs: data/raw/cctv_images/ and data/raw/cctv_info.csv (course Drive, see README).
# YOLO on a laptop CPU takes ~1 h; on a GPU use Kaggle instead:
#   kaggle kernels push -p kaggle --accelerator NvidiaTeslaT4
#   kaggle kernels output chinnaphatkhun/bangkok-cctv-yolo -p data/processed
set -euo pipefail
cd "$(dirname "$0")"

FORCE=0; SKIP_SCRAPE=0; SKIP_DETECT=0; SERVE=0
for arg in "$@"; do
  case "$arg" in
    --force) FORCE=1 ;;
    --skip-scrape) SKIP_SCRAPE=1 ;;
    --skip-detect) SKIP_DETECT=1 ;;
    --serve) SERVE=1 ;;
    -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
    *) echo "Unknown option: $arg (see --help)"; exit 2 ;;
  esac
done

PY=python3
[ -x .venv/bin/python ] && PY=.venv/bin/python

START=$(date +%s)
step() { echo; echo "=== [$1] $2"; }
# run_if_missing <output> <label> <command...>: skip when the output exists (unless --force)
run_if_missing() {
  local out="$1" label="$2"; shift 2
  if [ "$FORCE" = 0 ] && [ -e "$out" ]; then
    echo "skip: $out exists ($label). Use --force to re-run."
  else
    "$@"
  fi
}

# 0. Inputs
step 0 "Check inputs"
for f in data/raw/cctv_info.csv data/raw/cctv_images; do
  [ -e "$f" ] || { echo "Missing $f. Download it from the course Drive into data/raw/ (see README)."; exit 1; }
done
echo "ok: raw images and camera info found"

# 1. Data engineering: image index + cleaning flags
step 1 "Ingest (parse, dedupe, flag blank frames)"
run_if_missing data/processed/images.parquet ingest "$PY" src/ingest.py

# 2. Required task: web scraping (3 sources)
if [ "$SKIP_SCRAPE" = 1 ]; then
  step 2 "Scraping skipped (--skip-scrape)"
else
  step 2 "Scrape external data"
  run_if_missing data/external/weather.parquet "Open-Meteo weather" "$PY" src/scrape_weather.py
  run_if_missing data/external/roads.json      "OSM roads"          "$PY" src/scrape_roads.py
  run_if_missing data/external/metar.parquet   "IEM METAR rain"     "$PY" src/scrape_metar.py
fi

# 3. Feature engineering + joins
step 3 "Features (image + time + weather + rain + roads)"
run_if_missing data/processed/features.parquet features "$PY" src/features.py

# 4. Vehicle detection (YOLO, resumable per camera)
if [ "$SKIP_DETECT" = 1 ]; then
  step 4 "Detection skipped (--skip-detect)"
else
  step 4 "Detect vehicles (YOLO)"
  n=$(ls data/processed/detections/*.parquet 2>/dev/null | wc -l | tr -d ' ')
  cams=$(($(wc -l < data/raw/cctv_info.csv) - 1))
  if [ "$FORCE" = 0 ] && [ "$n" -ge "$cams" ]; then
    echo "skip: $n/$cams cameras already detected"
  else
    echo "$n/$cams cameras done; detect.py resumes from the rest"
    "$PY" src/detect.py
  fi
fi

# 5. Reports for the slides
step 5 "Reports (cleaning + road figures in docs/figures)"
mkdir -p docs/figures
"$PY" src/cleaning_report.py
"$PY" src/road_report.py

# 6. BI export
step 6 "Export BI table + dashboard JSON"
"$PY" src/export_bi.py

echo; echo "Done in $(( $(date +%s) - START )) s."

# 7. Dashboard
if [ "$SERVE" = 1 ]; then
  step 7 "Dashboard: http://localhost:8501"
  exec "$PY" -m streamlit run dashboard/app.py
else
  echo "Open the dashboard with: $PY -m streamlit run dashboard/app.py  (or ./run_all.sh --serve)"
fi
