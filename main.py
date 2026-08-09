"""
main.py  --  MAGP AVHRR -> MODIS registration pipeline (single entry point)
===========================================================================

Reads every setting from config.txt and registers all input granules to a MODIS
1 km reference, using whichever engine(s) you selected in `[run].engines`
(custom and/or arosics). This is the ONLY script you run:

    conda activate geo
    cd MAGP
    python main.py

For each input granule:
  Stage 0  (.h5 only) convert the RAW AVHRR HDF5 granule to a multi-band GeoTIFF
           with a REGULAR grid of embedded GCPs sampled from its full-resolution
           lon/lat geolocation arrays.                        [core/utils]
  Stage 1  build a full-resolution per-pixel lon/lat geolocation array.  [core/utils]
  Stage 2  orthorectify EVERY band onto a common 0.01 deg/px grid phase-aligned
           with MODIS via GDAL's GEOLOC_ARRAY warp.           [core/utils]
  masks    detect cloud + snow on that grid (snow kept usable, cloud excluded
           from matching).                                    [core/processing]
  Stage 3  find residual tie points with the chosen engine
           (custom gradient-NCC seed-and-grow, or AROSICS COREG_LOCAL).
  Stage 4  fit a thin-plate-spline field from the tie points and apply it to
           every band -> one registered GeoTIFF per band.     [core/utils]

Outputs (under [paths].output_dir):
  <granule>/  registered GeoTIFFs, cloud/snow/classification PNGs, panel.png
  summary.csv, summary_*.png, report.html, run_log.txt

Run in the `geo` conda env (gdal, numpy, cv2, scipy, h5py, global_land_mask;
plus arosics + geoarray only if you select the arosics engine).
"""

import os
import sys
import time
import logging
import configparser
import datetime as dt
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from osgeo import gdal
from global_land_mask import globe

from core import utils as u             # shared Stage 0/1/2/4 + metrics
from core import processing as proc     # cloud + snow detection
from core import report                 # tie-point CSV -> PNG/PDF report
from core.custom import pipeline_custom as pc   # custom Stage 3

gdal.UseExceptions()
HERE = os.path.dirname(os.path.abspath(__file__))
pa = None   # arosics engine module, imported in main() only if selected


# ===========================================================================
# Config
# ===========================================================================
def _resolve(path):
    """Relative paths in config are relative to the MAGP root (HERE)."""
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(HERE, path))


def load_config(path):
    cp = configparser.ConfigParser(inline_comment_prefixes=("#", ";"))
    cp.read(path)
    band_names = {}
    for pair in cp["bands"]["band_names"].split(","):
        i, name = pair.split(":")
        band_names[int(i)] = name.strip()
    cfg = {
        "paths": {
            "input_dir": _resolve(cp["paths"]["input_dir"].strip()),
            "modis_tif": _resolve(cp["paths"]["modis_tif"].strip()),
            "output_dir": _resolve(cp["paths"]["output_dir"].strip()),
        },
        "run": {
            "engines": [e.strip() for e in cp["run"]["engines"].split(",") if e.strip()],
            "input_ext": tuple(e.strip().lower() for e in cp["run"]["input_ext"].split(",") if e.strip()),
            "grid_res": cp["run"].getfloat("grid_res"),
            "write_all_bands": cp["run"].getboolean("write_all_bands"),
            "max_granules": cp["run"].getint("max_granules"),
            "cloud_flag_pct": cp["run"].getfloat("cloud_flag_pct", fallback=20.0),
            "stage2_threads": cp["run"].getint("stage2_threads", fallback=0),
            "skip_existing": cp["run"].getboolean("skip_existing", fallback=True),
        },
        "h5": {
            "image_path_template": cp["h5"]["image_path_template"].strip(),
            "n_bands": cp["h5"].getint("n_bands"),
            "lon_path": cp["h5"]["lon_path"].strip(),
            "lat_path": cp["h5"]["lat_path"].strip(),
            "lonlat_scale": cp["h5"].getfloat("lonlat_scale"),
            "lonlat_fill": cp["h5"].getint("lonlat_fill"),
            "image_scale": cp["h5"].getfloat("image_scale"),
            "gcp_line_step": cp["h5"].getint("gcp_line_step"),
            "gcp_pixel_step": cp["h5"].getint("gcp_pixel_step"),
        },
        "bands": {
            "match_band": cp["bands"].getint("match_band"),
            "band_names": band_names,
        },
        "snow": {
            "ndsi_min": cp["snow"].getfloat("ndsi_min"),
            "ndvi_max": cp["snow"].getfloat("ndvi_max"),
            "band4_max": cp["snow"].getfloat("band4_max"),
            "band1_min": cp["snow"].getfloat("band1_min"),
            "lat_min": cp["snow"].getfloat("lat_min"),
            "land_only": cp["snow"].getboolean("land_only"),
        },
        "cloud": {
            "band1_min": cp["cloud"].getfloat("band1_min"),
            "bandsum_min": cp["cloud"].getfloat("bandsum_min"),
            "btd_max": cp["cloud"].getfloat("btd_max"),
            "band4_max": cp["cloud"].getfloat("band4_max"),
            "closing_iters": cp["cloud"].getint("closing_iters"),
        },
    }
    return cfg


def apply_config_to_utils(cfg):
    """Push the [h5] layout + grid_res + band names from config onto core.utils
    (which owns Stage 0's h5_to_granule_with_gcps and write_geotiff). Keeps all
    tunables in config.txt rather than in the library."""
    h = cfg["h5"]
    u.H5_IMAGE_PATHS = [h["image_path_template"].format(i=i)
                        for i in range(1, h["n_bands"] + 1)]
    u.H5_LON_PATH = h["lon_path"]
    u.H5_LAT_PATH = h["lat_path"]
    u.H5_LONLAT_SCALE = h["lonlat_scale"]
    u.H5_LONLAT_FILL = h["lonlat_fill"]
    u.H5_IMAGE_SCALE = h["image_scale"]
    u.GCP_LINE_STEP = h["gcp_line_step"]
    u.GCP_PIXEL_STEP = h["gcp_pixel_step"]
    u.GRID_RES = cfg["run"]["grid_res"]
    u.BAND_NAMES = cfg["bands"]["band_names"]


def scene_meta(gran):
    """One-line scene label for report titles, parsed from the granule name
    (e.g. MTB_AVHR_LAC_08JUN2026_0317_71197_... -> 'MetOp-B | 08 June 2026 |
    03:17 UTC'). Falls back to the raw name if the pattern doesn't match."""
    sat_map = {"MTB": "MetOp-B", "MTC": "MetOp-C", "MTA": "MetOp-A"}
    parts = gran.split("_")
    sat = sat_map.get(parts[0], parts[0])
    try:
        d = dt.datetime.strptime(parts[3].title(), "%d%b%Y")
        hhmm = parts[4]
        return f"{sat} | {d:%d %B %Y} | {hhmm[:2]}:{hhmm[2:]} UTC"
    except Exception:
        return f"{sat} | {gran}"


def prepare_granule(input_path, gran, gdir):
    """Return a path to a GeoTIFF granule WITH embedded GCPs.
    .h5 -> run Stage 0 (h5_to_granule_with_gcps). .tif -> assumed ready as-is."""
    ext = os.path.splitext(input_path)[1].lower()
    if ext == ".h5":
        gpath = os.path.join(gdir, f"{gran}_granule_gcp.tif")
        u.h5_to_granule_with_gcps(input_path, gpath)
        return gpath
    return input_path


# ===========================================================================
# Small helpers
# ===========================================================================
def ortho_data_dict(all_bands, left, top, W, H, res):
    """Assemble the band/lat/lon/valid/is_land dict the masks expect, on grid."""
    lon = left + (np.arange(W) + 0.5) * res
    lat = top - (np.arange(H) + 0.5) * res
    lon2d, lat2d = np.meshgrid(lon, lat)
    data = {f"band{b}": all_bands[b].astype(np.float64) for b in all_bands}
    valid = np.ones((H, W), dtype=bool)
    for b in all_bands:
        valid &= all_bands[b] > 0
    data["lat"], data["lon"] = lat2d, lon2d
    data["valid"] = valid
    data["is_land"] = globe.is_land(np.clip(lat2d, -90, 90),
                                    np.clip(lon2d, -180, 180))
    return data


def pct(mask, valid):
    v = int(valid.sum())
    return 100.0 * int(mask.sum()) / v if v else 0.0


def stretch(a, valid=None, p=(2, 98)):
    """Percentile stretch to 0..1 for display; nodata/invalid -> nan."""
    a = a.astype(np.float32).copy()
    m = (a > 0) if valid is None else valid
    if m.sum() < 10:
        return np.zeros_like(a)
    lo, hi = np.percentile(a[m], p)
    out = np.clip((a - lo) / (hi - lo + 1e-9), 0, 1)
    out[~m] = np.nan
    return out


# ===========================================================================
# Per-engine registration
# ===========================================================================
def register(engine, avhrr_match, cloud, modis_arr, m_valid, m_st,
             geotransform, projection, W, H):
    """Return (final_match, ta, off, sign) for the chosen engine.
    Cloud pixels are excluded from matching."""
    a_valid = (avhrr_match > 0) & ~cloud
    if engine == "custom":
        a_st = u.gradient_structure(avhrr_match, a_valid)
        ta, off = pc.custom_tiepoints(avhrr_match, cloud, m_valid, a_st, m_st)
        dxf, dyf = u.fit_tps_field(ta, off, W, H)
        final = u.apply_field(avhrr_match, dxf, dyf)
        return final, ta, off, "+off"
    elif engine == "arosics":
        # exclude cloud from the target so phase correlation ignores it
        masked = np.where(cloud, 0.0, avhrr_match).astype(np.float32)
        ta, off = pa.arosics_tiepoints(masked, modis_arr, geotransform, projection)
        final, dxf, dyf, sign = pa.warp_and_pick(avhrr_match, ta, off, W, H,
                                                 m_st, m_valid)
        return final, ta, off, sign
    raise ValueError(engine)


# ===========================================================================
# Plotting
# ===========================================================================
_CLS_CMAP = ListedColormap(["dimgray", "white", "cyan", "black"])
_CLS_NORM = BoundaryNorm([0, 1, 2, 3, 6], _CLS_CMAP.N)  # 0 clear,1 cloud,2 snow,5 nodata


def save_mask_png(mask, path, title):
    plt.figure(figsize=(6, 6))
    plt.imshow(mask, cmap="gray")
    plt.title(title, fontsize=10)
    plt.axis("off")
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()


def save_classification_png(cls, path, title):
    disp = cls.copy()
    disp[disp == 5] = 3   # map nodata(5) into the 4-colour cmap slot
    plt.figure(figsize=(6, 6))
    plt.imshow(disp, cmap=_CLS_CMAP, norm=_CLS_NORM)
    cbar = plt.colorbar(ticks=[0.5, 1.5, 2.5, 3.5], shrink=0.7)
    cbar.set_ticklabels(["Clear", "Cloud", "Snow", "NoData"])
    plt.title(title, fontsize=10)
    plt.axis("off")
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()


def save_panel(gran, data, modis_arr, results, out_png):
    """Report-ready per-granule panel: reference, baseline, registered, cloud,
    snow, classification."""
    valid = data["valid"]
    match = data[f"band{results['match_band']}"]
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))

    axes[0, 0].imshow(stretch(modis_arr), cmap="gray")
    axes[0, 0].set_title("MODIS reference", fontsize=10)
    axes[0, 1].imshow(stretch(match, valid), cmap="gray")
    axes[0, 1].set_title("AVHRR match band (baseline)", fontsize=10)

    reg_key = next(iter(results["reg"]), None)
    reg_img = results["reg"].get(reg_key) if reg_key else None
    axes[0, 2].imshow(stretch(reg_img, valid) if reg_img is not None
                      else np.zeros_like(match), cmap="gray")
    axes[0, 2].set_title(f"Registered ({reg_key})" if reg_key else "Registered (n/a)",
                         fontsize=10)

    axes[1, 0].imshow(results["cloud"], cmap="gray")
    axes[1, 0].set_title(f"Cloud mask ({results['cov']['cloud']:.1f}%)", fontsize=10)
    axes[1, 1].imshow(results["snow"], cmap="gray")
    axes[1, 1].set_title(f"Snow mask ({results['cov']['snow']:.1f}%)", fontsize=10)
    disp = results["cls"].copy(); disp[disp == 5] = 3
    im = axes[1, 2].imshow(disp, cmap=_CLS_CMAP, norm=_CLS_NORM)
    axes[1, 2].set_title("Classification (clear / cloud / snow)", fontsize=10)
    cbar = fig.colorbar(im, ax=axes[1, 2], ticks=[0.5, 1.5, 2.5, 3.5], shrink=0.7)
    cbar.set_ticklabels(["Clear", "Cloud", "Snow", "NoData"])

    for ax in axes.flat:
        ax.axis("off")
    fig.suptitle(f"{gran}   --   registration + cloud/snow detection",
                 fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


# ===========================================================================
# Summary charts + HTML
# ===========================================================================
def _grouped_bar(grans, series, ylabel, title, out_png, colors):
    x = np.arange(len(grans))
    k = len(series)
    w = 0.8 / max(k, 1)
    fig, ax = plt.subplots(figsize=(max(9, 1.1 * len(grans)), 5.5))
    for i, (label, vals) in enumerate(series.items()):
        ax.bar(x + (i - (k - 1) / 2) * w, [vals.get(g, np.nan) for g in grans],
               w, label=label, color=colors[i % len(colors)])
    ax.set_xticks(x)
    ax.set_xticklabels(grans, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.axhline(0, color="0.5", lw=0.8)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    return os.path.basename(out_png)


def summary_charts(rows, out_dir):
    """Cross-granule bar charts: registered gNCC + LOO RMSE per engine, and
    cloud/snow coverage (engine-independent)."""
    grans = sorted({r["granule"] for r in rows})
    engines = sorted({r["engine"] for r in rows})
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
    charts = []

    charts.append(_grouped_bar(
        grans,
        {e: {r["granule"]: r["gncc_registered"] for r in rows if r["engine"] == e}
         for e in engines},
        "gradient-NCC vs MODIS", "Registered gNCC (per engine)",
        os.path.join(out_dir, "summary_gncc.png"), colors))
    charts.append(_grouped_bar(
        grans,
        {e: {r["granule"]: r["loo_rmse_px"] for r in rows if r["engine"] == e}
         for e in engines},
        "LOO RMSE (px)", "Tie-point LOO RMSE (per engine)",
        os.path.join(out_dir, "summary_rmse.png"), colors))

    # cloud/snow coverage is engine-independent -> take any engine's rows
    any_e = engines[0]
    cov = {
        "cloud %": {r["granule"]: r["cloud_pct"] for r in rows if r["engine"] == any_e},
        "snow %": {r["granule"]: r["snow_pct"] for r in rows if r["engine"] == any_e},
    }
    charts.append(_grouped_bar(
        grans, cov, "coverage (% of valid pixels)", "Cloud / snow coverage",
        os.path.join(out_dir, "summary_coverage.png"), colors))
    return charts


def write_html(rows, charts, granule_panels, out_dir, cfg):
    css = ("body{font-family:system-ui,Arial,sans-serif;margin:24px;"
           "background:#fafafa;color:#222}h1{margin-bottom:0}"
           "table{border-collapse:collapse;margin:16px 0;font-size:13px}"
           "th,td{border:1px solid #ccc;padding:4px 8px;text-align:right}"
           "th{background:#eee}td.l,th.l{text-align:left}"
           "img{max-width:100%;border:1px solid #ddd;margin:8px 0}"
           ".card{background:#fff;border:1px solid #ddd;border-radius:8px;"
           "padding:16px;margin:16px 0}")
    h = [f"<html><head><meta charset='utf-8'><style>{css}</style>",
         "<title>AVHRR->MODIS registration</title></head><body>",
         "<h1>AVHRR&rarr;MODIS registration + cloud/snow detection</h1>",
         f"<p>Generated {dt.datetime.now():%Y-%m-%d %H:%M}. "
         f"Engines: {', '.join(cfg['run']['engines'])}. "
         "Cloud detection: dynamic multi-band, snow-aware.</p>"]

    h.append("<div class='card'><h2>Summary table</h2><table>")
    h.append("<tr><th class='l'>granule</th><th class='l'>engine</th>"
             "<th>tie pts</th><th>LOO RMSE px</th>"
             "<th>gNCC base</th><th>gNCC reg</th><th>&Delta;gNCC</th>"
             "<th>cloud %</th><th>snow %</th><th class='l'>flag</th><th>sec</th></tr>")
    for r in sorted(rows, key=lambda r: (r["granule"], r["engine"])):
        flag = "&#9888; HIGH" if r.get("cloud_flag") == "HIGH" else ""
        flag_cell = f"<td class='l' style='color:#c0392b;font-weight:bold'>{flag}</td>" \
            if flag else "<td class='l'></td>"
        h.append(
            f"<tr><td class='l'>{r['granule']}</td><td class='l'>{r['engine']}</td>"
            f"<td>{r['n_tiepoints']}</td>"
            f"<td>{r['loo_rmse_px']:.2f}</td><td>{r['gncc_baseline']:+.4f}</td>"
            f"<td>{r['gncc_registered']:+.4f}</td><td>{r['gncc_gain']:+.4f}</td>"
            f"<td>{r['cloud_pct']:.2f}</td><td>{r['snow_pct']:.2f}</td>"
            f"{flag_cell}<td>{r['seconds']:.0f}</td></tr>")
    h.append("</table></div>")

    h.append("<div class='card'><h2>Cross-granule charts</h2>")
    for c in charts:
        h.append(f"<img src='{c}'>")
    h.append("</div>")

    h.append("<div class='card'><h2>Per-granule panels</h2>")
    for gran, panel in granule_panels:
        h.append(f"<h3>{gran}</h3><img src='{panel}'>")
    h.append("</div></body></html>")

    path = os.path.join(out_dir, "report.html")
    with open(path, "w") as f:
        f.write("\n".join(h))
    return path


# ===========================================================================
# Main
# ===========================================================================
def main(output_dir=None):
    """Run the pipeline. `output_dir` overrides [paths].output_dir from config
    (used e.g. by scripts/compare_runs.py to re-run into a separate folder).
    Relative overrides are resolved against the MAGP root."""
    global pa
    cfg = load_config(os.path.join(HERE, "config.txt"))
    if output_dir is not None:
        cfg["paths"]["output_dir"] = _resolve(output_dir)
    res = cfg["run"]["grid_res"]
    apply_config_to_utils(cfg)

    # Import (and configure) the AROSICS engine only if it was actually selected.
    if "arosics" in cfg["run"]["engines"]:
        from core.arosics import pipeline_arosics as _pa
        pa = _pa
        pa.GRID_RES = res

    match_band = cfg["bands"]["match_band"]
    out_dir = cfg["paths"]["output_dir"]
    os.makedirs(out_dir, exist_ok=True)

    # ---- logging (single log file) ----
    log = logging.getLogger("magp")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s  %(message)s", "%H:%M:%S")
    fh = logging.FileHandler(os.path.join(out_dir, "run_log.txt"), mode="w")
    fh.setFormatter(fmt); log.addHandler(fh)
    sh = logging.StreamHandler(sys.stdout); sh.setFormatter(fmt); log.addHandler(sh)

    modis_tif = cfg["paths"]["modis_tif"]
    input_dir = cfg["paths"]["input_dir"]
    exts = cfg["run"]["input_ext"]
    if not os.path.isdir(input_dir):
        log.info(f"Input dir does not exist: {input_dir}")
        return
    # Find granules directly in input_dir OR one level down in per-granule
    # subfolders (e.g. input/<gran>/<gran>.h5, as delivered), recursively.
    granules = sorted(
        os.path.join(root, f)
        for root, _dirs, files in os.walk(input_dir)
        for f in files if f.lower().endswith(exts))
    if cfg["run"]["max_granules"] > 0:
        granules = granules[:cfg["run"]["max_granules"]]
    if not granules:
        log.info(f"No input granules ({', '.join(exts)}) found under {input_dir}")
        return

    # A granule is "already processed" if a report PDF exists in its output dir.
    def _is_done(gran):
        gdir = os.path.join(out_dir, gran)
        return os.path.isdir(gdir) and any(
            f.endswith("_report.pdf") for f in os.listdir(gdir))

    if cfg["run"]["skip_existing"]:
        todo = [p for p in granules
                if not _is_done(os.path.splitext(os.path.basename(p))[0])]
    else:
        todo = granules
    n_skip = len(granules) - len(todo)
    log.info(f"START run: {len(granules)} granule(s) found, {n_skip} already processed, "
             f"{len(todo)} to run. engines={cfg['run']['engines']}, res={res}")
    if not todo:
        log.info("Nothing new to process. (Set skip_existing=false to reprocess.)")
        return
    for p in todo:
        log.info(f"  to run: {os.path.splitext(os.path.basename(p))[0]}")

    rows = []
    timing_rows = []
    granule_panels = []
    t_run = time.time()

    for gi, input_path in enumerate(todo, 1):
        gran = os.path.splitext(os.path.basename(input_path))[0]
        gdir = os.path.join(out_dir, gran)
        os.makedirs(gdir, exist_ok=True)
        log.info(f"[{gi}/{len(todo)}] === {gran} ===")
        try:
            fsize_mb = os.path.getsize(input_path) / 1e6
        except OSError:
            fsize_mb = float("nan")
        log.info(f"  input: {os.path.basename(input_path)}  ({fsize_mb:.1f} MB)")
        t_gran = time.time()
        timings = {}

        try:
            # ---- Stage 0: (.h5 only) HDF5 -> GCP-bearing granule GeoTIFF ----
            t0 = time.time()
            gpath = prepare_granule(input_path, gran, gdir)
            timings["stage0_granule"] = time.time() - t0
            graw_ds = gdal.Open(gpath)
            Wn, Hn, nb = graw_ds.RasterXSize, graw_ds.RasterYSize, graw_ds.RasterCount
            graw_ds = None
            log.info(f"  granule: {Wn}x{Hn} sensor px, {nb} bands  "
                     f"(stage0 {timings['stage0_granule']:.0f}s)")

            # ---- Stage 1: full-res geolocation arrays from the embedded GCPs ----
            t1 = time.time()
            lon_path, lat_path, _ = u.build_geolocation_arrays(gpath, gdir)
            lon_ds = gdal.Open(lon_path); lat_ds = gdal.Open(lat_path)
            lon_full = lon_ds.GetRasterBand(1).ReadAsArray()
            lat_full = lat_ds.GetRasterBand(1).ReadAsArray()
            raw_bounds = (lon_full.min(), lon_full.max(),
                          lat_full.min(), lat_full.max())
            left, top, W, H = u.compute_common_grid(modis_tif, raw_bounds, res)
            timings["stage1_geoloc"] = time.time() - t1

            # ---- Stage 2: orthorectify every band (threaded) + MODIS reference --
            # Each band is an independent GDAL warp writing its own temp files,
            # so they run in parallel threads (GDAL releases the GIL while warping).
            t2 = time.time()
            n_workers = cfg["run"]["stage2_threads"] or min(nb, os.cpu_count() or 1)

            def _ortho(b):
                return b, u.orthorectify_band(gpath, b, lon_path, lat_path, gdir,
                                              (left, top, W, H), res)

            all_bands = {}
            if n_workers > 1:
                with ThreadPoolExecutor(max_workers=n_workers) as ex:
                    for b, arr in ex.map(_ortho, range(1, nb + 1)):
                        all_bands[b] = arr
            else:
                for b in range(1, nb + 1):
                    all_bands[b] = _ortho(b)[1]
            data = ortho_data_dict(all_bands, left, top, W, H, res)
            avhrr_match = all_bands[match_band]

            modis_ds = gdal.Warp("", modis_tif, options=gdal.WarpOptions(
                format="MEM",
                outputBounds=(left, top - H * res, left + W * res, top),
                xRes=res, yRes=res, resampleAlg="bilinear"))
            modis_arr = modis_ds.GetRasterBand(1).ReadAsArray().astype("float64")
            geotransform = (left, res, 0.0, top, 0.0, -res)
            projection = gdal.Open(modis_tif).GetProjection()
            m_valid = np.isfinite(modis_arr) & (modis_arr > 0)
            m_st = u.gradient_structure(modis_arr, m_valid)
            gncc_base = u.overall_gncc(avhrr_match, m_st, m_valid)
            timings["stage2_ortho"] = time.time() - t2
            log.info(f"  stage1 {timings['stage1_geoloc']:.0f}s + stage2 "
                     f"{timings['stage2_ortho']:.0f}s (x{n_workers} threads): "
                     f"grid {W}x{H}, baseline gNCC={gncc_base:+.4f}")

            # ---- cloud + snow detection (once per granule) ----
            tmask = time.time()
            cloud, snow, cls = proc.compute_masks(data, cfg)
            cov = {"cloud": pct(cloud, data["valid"]),
                   "snow": pct(snow, data["valid"])}
            save_mask_png(cloud, os.path.join(gdir, "cloud_mask.png"),
                          f"{gran}\ncloud mask {cov['cloud']:.1f}%")
            save_mask_png(snow, os.path.join(gdir, "snow_mask.png"),
                          f"{gran}\nsnow mask {cov['snow']:.1f}%")
            save_classification_png(cls, os.path.join(gdir, "classification.png"),
                                    f"{gran}\nclassification")
            cloud_flag = cov["cloud"] >= cfg["run"]["cloud_flag_pct"]
            timings["masks"] = time.time() - tmask
            log.info(f"  masks: cloud={cov['cloud']:.2f}% snow={cov['snow']:.2f}%"
                     f"{'  [HIGH CLOUD]' if cloud_flag else ''}"
                     f"  ({timings['masks']:.0f}s)")

            # ---- tie-point report prerequisites (built once per granule) ----
            rgb_bands = (all_bands.get(2), all_bands.get(1))
            meta = scene_meta(gran)

            # ---- registration per engine ----
            reg_imgs = {}   # engine -> registered match band
            for engine in cfg["run"]["engines"]:
                te = time.time()
                try:
                    final, ta, off, sign = register(
                        engine, avhrr_match, cloud, modis_arr, m_valid, m_st,
                        geotransform, projection, W, H)
                except Exception as ex:
                    log.info(f"  {engine}: FAILED ({ex})")
                    continue
                ta_a, off_a = np.asarray(ta), np.asarray(off)
                g_reg = u.overall_gncc(final, m_st, m_valid)
                secs = time.time() - te
                timings[f"register_{engine}"] = secs
                reg_imgs[engine] = final

                # save registered bands
                name = cfg["bands"]["band_names"].get(match_band, f"b{match_band}")
                u.write_geotiff(final, left, top, W, H, projection,
                                os.path.join(gdir, f"{gran}_registered_{engine}_{name}.tif"),
                                band_desc=f"registered {engine}")
                if cfg["run"]["write_all_bands"]:
                    dxf, dyf = u.fit_tps_field(ta_a, off_a, W, H)
                    for b, arr in all_bands.items():
                        if b == match_band:
                            continue
                        bn = cfg["bands"]["band_names"].get(b, f"b{b}")
                        warped = pa.apply_field_signed(arr, dxf, dyf, sign) \
                            if engine == "arosics" else u.apply_field(arr, dxf, dyf)
                        u.write_geotiff(warped, left, top, W, H, projection,
                                        os.path.join(gdir,
                                        f"{gran}_registered_{engine}_{bn}.tif"))

                # ---- tie-point CSV + PDF report ----
                trep = time.time()
                if len(ta_a) >= 8:
                    res_xy, err = u.loo_residuals(ta_a, off_a)
                    rmse = float(np.sqrt(np.mean(err ** 2)))
                else:
                    res_xy = np.zeros((len(ta_a), 2))
                    err = np.full(len(ta_a), np.nan)
                    rmse = float("nan")
                tp = pd.DataFrame({
                    "pixel": ta_a[:, 0], "line": ta_a[:, 1],
                    "across_track_error": res_xy[:, 0],
                    "along_track_error": res_xy[:, 1],
                    "registration_error": err,
                })
                tp.to_csv(os.path.join(gdir, f"{gran}_{engine}_tiepoints.csv"), index=False)
                try:
                    report.build_report(
                        tp, os.path.join(gdir, f"{gran}_{engine}_report.pdf"), meta,
                        ortho_match=avhrr_match, rgb_bands=rgb_bands,
                        cloud_pct=cov["cloud"], cloud_flag=cloud_flag,
                        also_png_dir=gdir)
                    log.info(f"  {engine}: wrote tiepoints CSV + PDF report")
                except Exception as ex:
                    log.info(f"  {engine}: report FAILED ({ex})")
                timings[f"report_{engine}"] = time.time() - trep

                rows.append({
                    "granule": gran, "engine": engine,
                    "n_tiepoints": len(ta), "loo_rmse_px": rmse,
                    "gncc_baseline": gncc_base, "gncc_registered": g_reg,
                    "gncc_gain": g_reg - gncc_base,
                    "cloud_pct": cov["cloud"], "snow_pct": cov["snow"],
                    "cloud_flag": "HIGH" if cloud_flag else "",
                    "seconds": secs,
                })
                log.info(f"  {engine}: {len(ta)} tie pts, LOO RMSE={rmse:.2f}px, "
                         f"gNCC {gncc_base:+.4f}->{g_reg:+.4f} ({secs:.0f}s)")

            # ---- per-granule panel ----
            tpn = time.time()
            panel_info = {
                "match_band": match_band, "reg": reg_imgs,
                "cloud": cloud, "snow": snow, "cls": cls, "cov": cov,
            }
            ppath = os.path.join(gdir, "panel.png")
            save_panel(gran, data, modis_arr, panel_info, ppath)
            granule_panels.append((gran, os.path.relpath(ppath, out_dir)))
            timings["panel"] = time.time() - tpn

            # ---- per-file timing breakdown + progress ----
            total = time.time() - t_gran
            log.info("  timings: " + "  ".join(f"{k}={v:.1f}s"
                     for k, v in timings.items()))
            elapsed = time.time() - t_run
            eta = elapsed / gi * (len(todo) - gi)
            log.info(f"  granule done in {total:.0f}s  |  batch {gi}/{len(todo)}, "
                     f"elapsed {elapsed:.0f}s, ~{eta:.0f}s remaining")
            timing_rows.append({
                "granule": gran, "input_mb": round(fsize_mb, 1),
                "sensor_w": Wn, "sensor_h": Hn, "grid_w": W, "grid_h": H,
                **{k: round(v, 1) for k, v in timings.items()},
                "total_s": round(total, 1),
            })

        except Exception as ex:
            log.info(f"  GRANULE FAILED after {time.time()-t_gran:.0f}s: {ex}")
            import traceback
            log.info(traceback.format_exc())
            continue

    # ---- summary CSV, charts, HTML (merge this run with previously-done ones) --
    def _merge(new_records, path, key_cols):
        """Combine this run's rows with any existing CSV on disk (so skipped,
        previously-processed granules stay in the aggregate), newest winning."""
        new_df = pd.DataFrame(new_records) if new_records else pd.DataFrame()
        if os.path.exists(path) and cfg["run"]["skip_existing"]:
            old_df = pd.read_csv(path)
            combined = pd.concat([old_df, new_df], ignore_index=True) \
                if not new_df.empty else old_df
        else:
            combined = new_df
        if combined.empty:
            return combined
        combined = (combined.drop_duplicates(subset=key_cols, keep="last")
                    .sort_values(key_cols).reset_index(drop=True))
        combined.to_csv(path, index=False)
        return combined

    combined = _merge(rows, os.path.join(out_dir, "summary.csv"), ["granule", "engine"])
    if not combined.empty:
        all_rows = combined.to_dict("records")
        # rebuild panels for every granule that has one on disk
        panels = []
        for g in combined["granule"].unique():
            p = os.path.join(out_dir, str(g), "panel.png")
            if os.path.exists(p):
                panels.append((str(g), os.path.relpath(p, out_dir)))
        charts = [os.path.basename(c) for c in summary_charts(all_rows, out_dir)]
        write_html(all_rows, charts, panels, out_dir, cfg)
        log.info(f"summary.csv now {len(all_rows)} rows "
                 f"(+{len(rows)} this run); rebuilt {len(charts)} charts + report.html")

    tcombined = _merge(timing_rows, os.path.join(out_dir, "timings.csv"), ["granule"])
    if not tcombined.empty:
        tot = tcombined["total_s"]
        log.info(f"timings.csv now {len(tcombined)} granules. Per-file total: "
                 f"min {tot.min():.0f}s, max {tot.max():.0f}s, mean {tot.mean():.0f}s")
    log.info(f"ALL DONE in {time.time()-t_run:.0f}s  ({len(todo)} run, "
             f"{len(granules)} total)")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="MAGP AVHRR->MODIS registration pipeline")
    ap.add_argument("--output-dir", default=None,
                    help="override [paths].output_dir (relative to MAGP root or absolute)")
    args = ap.parse_args()
    main(output_dir=args.output_dir)
