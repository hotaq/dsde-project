# Slides outline (Bangkok CCTV Image Analysis)

Numbers come from `data/processed/*` and `src/*` (25–31 Aug 2026, 06–21h).

1. **Title**: Bangkok CCTV Traffic, from 61k raw images to traffic insight. Team names are a placeholder.
2. **Data**: 100 BMA cameras, 61,319 images, plus 3 scraped sources: Open-Meteo (hourly weather per camera), OSM Overpass (roads/river), IEM METAR (observed rain at Don Mueang/Suvarnabhumi, 672 reports). Figure: none (table).
3. **Pipeline**: diagram of ingest → detect (YOLO11m) → features + joins → dashboards. Covers DE: 504 blank frames flagged, dark frames counted on the raw image (CLAHE tested, lowered detections 6%), resumable per-camera detection, 60,815 × 36 feature table.
4. **Method + time** (slides 4–5 merged): 6.78 vehicles per frame; PCU weights; congestion = frame PCU ÷ the camera's own median (comparable across cameras). Figure: `docs/screenshots/home.png` (day × hour heatmap).
   - time:: weekday congestion 1.20 vs weekend 0.91; weekday peaks at 07h (1.37) and 17h (1.56), drops to 0.52 by 20h.
6. **Finding, rain**: Open-Meteo says rain in 66% of camera-hours, METAR in 21% of hours. With hour of day held fixed, observed rain → congestion −0.06. Table.
7. **Geospatial**: map + KDE (Nadaraya–Watson kernel mean) shows where congestion concentrates. Figures: `map_points.png`, `kde_spatial_mean.png`.
8. **Dashboard demo**: Streamlit (overview + Map page: points/hexagon/heatmap/KDE) + 3D web dashboard. Figures: `map_tooltip.png`, `map_hexagon.png`.
9. **Insights & limits**: recommendations, limits (1 week, 100 points, no camera clustering yet, airport rain ≠ street rain), next steps.

Built: 8 slides (method and time merged). Images are placeholders: Slides needs a public image URL and nothing was made public.
Update: images inserted (shared publicly only while inserting, now owner-only); 3 cleaning slides added after Pipeline (docs/figures/*, src/cleaning_report.py) → 11 slides.
