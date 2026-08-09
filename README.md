# MAGP — AVHRR → MODIS Image Registration

Registers RAW AVHRR (MetOp AVHRR-LAC) granules to a MODIS 1 km reference and
compares two cloud-masking strategies. One entry point (`main.py`) driven by
one configuration file (`config.txt`); two interchangeable registration engines.

## Quick start

```bash
conda activate geo                 # env with gdal, numpy, cv2, scipy, h5py, ...
cd MAGP
# 1. put your RAW AVHRR .h5 granule(s) in ./input
# 2. choose the engine + options in config.txt   ([run].engines = custom | arosics)
# 3. run:
python main.py
# results appear in ./output  (per-granule folders + summary.csv + report.html)
```

## What it does

For each input granule:

| Stage | What | Where |
|------|------|-------|
| 0 | (`.h5` only) convert RAW HDF5 → GeoTIFF granule with **embedded GCPs** sampled from the file's full-resolution lon/lat geolocation arrays | `core/utils.py` |
| 1 | build a full-resolution per-pixel lon/lat geolocation array from the GCPs | `core/utils.py` |
| 2 | orthorectify **every** band onto a common 0.01°/px grid phase-aligned with MODIS (GDAL `GEOLOC_ARRAY` warp) | `core/utils.py` |
| masks | detect **cloud + snow** on the ortho grid (snow kept usable, cloud excluded from matching) | `core/processing.py` |
| 3 | find residual tie points — **custom** gradient-NCC seed-and-grow, or **AROSICS** COREG_LOCAL | `core/custom` / `core/arosics` |
| 4 | fit a thin-plate-spline field from the tie points and apply it to every band → one registered GeoTIFF per band | `core/utils.py` |

Outputs per run: registered GeoTIFFs, cloud/snow/classification PNGs, a per-granule
`panel.png`, cross-granule bar charts, `summary.csv`, and a single `report.html`.

## Layout

```
MAGP/
├── main.py              # single entry point — reads config, runs the selected engine(s)
├── config.txt           # ALL tunables (paths, engine choice, H5 layout, thresholds)
├── requirements.txt
├── README.md
├── core/
│   ├── utils.py         # shared Stage 0/1/2/4 + metrics + write_geotiff (used by both engines)
│   ├── processing.py    # cloud + snow detection on the ortho grid
│   ├── custom/          # custom gradient-NCC engine (Stage 3 only)
│   │   └── pipeline_custom.py
│   └── arosics/         # AROSICS COREG_LOCAL engine (Stage 3 + sign-aware warp)
│       └── pipeline_arosics.py
├── scripts/             # standalone utilities (not part of the main run)
│   ├── rgb_viz.py           # RGB composite viewer (R=b2, G=b1, B=b1)
│   └── gcp_shift_analysis.py# clean ERDAS GCP reports + shift-analysis plots
├── documentation/       # STRUCTURE.md and notes
├── input/               # drop RAW AVHRR .h5 granules here
└── output/              # results (created on first run)
```

## Engines

- **custom** (default) — gradient-structure NCC seed-and-grow tie points, then a
  TPS correction field. Needs only `gdal`, `numpy`, `opencv`, `scipy`.
- **arosics** — AROSICS `COREG_LOCAL` (masked phase correlation + SSIM/RANSAC).
  Needs the extra `arosics` + `geoarray` packages; imported only when selected.

Both share the same Stage 0/1/2/4 code (in `core/utils.py`), so their outputs are
directly comparable file-to-file.

## Cloud + snow detection

`core/processing.py` detects **cloud** and **snow** only (fire / water / sun-glint
were removed). Snow is detected first (bright, cold, high-NDSI, non-vegetated land)
and is deliberately kept OUT of the cloud mask so snowy terrain stays usable for
matching; cloud (bright multi-band + small split-window + cold top) is the only
class excluded from tie-point matching. Thresholds live in `config.txt` under
`[snow]` and `[cloud]`.

> An earlier "old" cloud rule (single fixed threshold on Ch4) was removed: on
> these granules Ch4 is brightness temperature in Kelvin, so that threshold
> masked 0% and detected no snow — it was a dead no-op, not a real detector.

## Notes

- `config.txt` paths may be relative (resolved against this folder) or absolute.
  The default `modis_tif` points at the project MODIS reference — edit it if yours
  lives elsewhere.
