# MAGP structure & provenance

Where each file came from and what it does. Original source folders:
`final_pipeline/` (FP) and `harshey/pipeline_custom.py` (H).

## Module map

| MAGP path | Role | Source |
|-----------|------|--------|
| `main.py` | Single entry point. Reads `config.txt`, runs Stage 0→4 + cloud/snow detection for the selected engine(s), writes `summary.csv` / `report.html`. | FP `cloud_compare.py` (adapted: H5 Stage 0, relative paths, single cloud+snow mask) |
| `config.txt` | All tunables (paths, engine choice, H5 layout, cloud/snow thresholds). | FP `config.txt` (extended; old-cloud section removed) |
| `core/utils.py` | **Shared** Stage 0 (`h5_to_granule_with_gcps`), Stage 1 (`build_geolocation_arrays`), Stage 2 (`orthorectify_band`, `compute_common_grid`), Stage 4 (`fit_tps_field`, `apply_field`), plus `gradient_structure`, `loo_errors`, `build_confidence_band`, `overall_gncc`, `gncc_tiles`, `write_geotiff`. | Extracted from **H** `pipeline_custom.py` (was duplicated in both engines) |
| `core/processing.py` | **Cloud + snow detection** on the ortho grid: `calculate_indices`, `snow_mask`, `cloud_mask`, `build_classification`, `compute_masks`. | FP `cloud_masks.py` (old method removed, cfg keys renamed to `[snow]`/`[cloud]`) |
| `core/custom/pipeline_custom.py` | **Custom engine, Stage 3 only**: gradient-NCC seed-and-grow (`dense_finetune_match`, `grow_match`, `corroboration_filter`, `iterative_loo_prune`, `custom_tiepoints`). Imports shared code from `core.utils`. | **H** `pipeline_custom.py` (shared stages moved to utils) |
| `core/arosics/pipeline_arosics.py` | **AROSICS engine, Stage 3 + warp**: `arosics_tiepoints`, `warp_and_pick`, `apply_field_signed`. Imports shared code from `core.utils`. | FP `pipeline_arosics.py` (shared stages moved to utils; Windows paths + `main()` removed) |
| `scripts/rgb_viz.py` | RGB composite viewer (R=band2, G=band1, B=band1). | created earlier |
| `scripts/gcp_shift_analysis.py` | Clean ERDAS GCP/tie-point `.xlsx` reports + shift-analysis plots. Standalone. | FP `plotting/trial.py` (verbatim) |

## What was removed and why

- **Fire / water / sun-glint detection** — the old `core/common/processing.py`
  (from FP `processing.py`) carried a full mask+fire suite. Removed; the pipeline
  only needs cloud + snow, which now live in `core/processing.py`.
- **The "old" cloud method** and the whole old-vs-new comparison — the old rule
  was `band4 > 600` on Kelvin data (max ~306 K), i.e. it masked 0% and had no snow
  concept. It was a degenerate no-op, so only the working detector was kept. This
  also removed the `mask_variants` loop, `[cloud_old]`, and `[bands].cloud_mask_band`.
- **`core/common/`** — replaced by `core/utils.py` (shared) + `core/processing.py`
  (masks) directly under `core/`.
- **Duplicated Stage 0/1/2/4 code** — both engines used to carry their own copy.
  It now exists once in `core/utils.py`; the engines are Stage-3 only.

## How config drives the code

`main.py` reads `config.txt` and pushes values onto `core.utils` before running
(the `utils.GRID_RES = ...` pattern):

- `utils.GRID_RES` ← `[run].grid_res`; `utils.BAND_NAMES` ← `[bands].band_names`
- `utils.H5_IMAGE_PATHS`, `H5_LON_PATH`, `H5_LAT_PATH`, `H5_LONLAT_SCALE`,
  `H5_LONLAT_FILL`, `H5_IMAGE_SCALE`, `GCP_LINE_STEP`, `GCP_PIXEL_STEP` ← `[h5]`
- cloud/snow thresholds ← `[snow]`, `[cloud]` (passed as the `cfg` dict into
  `processing.compute_masks`)
- `arosics.GRID_RES` ← `[run].grid_res` (only when the arosics engine is selected)

So no paths or thresholds live in the `.py` files — everything tunable is in `config.txt`.
