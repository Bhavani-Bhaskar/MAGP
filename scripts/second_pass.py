"""
second_pass.py  --  run the registration a SECOND time on the first run's output.

The first pipeline pass turns each raw H5 into 5 corrected/registered band
GeoTIFFs on the MODIS-aligned 0.01 deg grid (output/<gran>/*_registered_custom_*.tif).
Those are already orthorectified and gridded (no GCPs), so Stages 0-2 don't
re-apply. This script re-runs the CORRECTION part of the pipeline on them:

    cloud+snow mask -> Stage 3 (tie points vs MODIS) -> Stage 4 (TPS warp)

and measures whether a second pass improves alignment further, or whether the
pipeline already converged in one pass. Results are written to a separate folder
(default: "re-runned outputs/") and a pass-1-vs-pass-2 comparison.html.

    conda activate geo
    cd MAGP
    python scripts/second_pass.py
"""

import os
import sys
import csv
import glob
import argparse
import datetime as dt

import numpy as np
from osgeo import gdal

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import main as pipeline                       # noqa: E402
from core import utils as u                   # noqa: E402
from core import processing as proc           # noqa: E402
from core.custom import pipeline_custom as pc  # noqa: E402

gdal.UseExceptions()


def load_prev_summary(prev_dir):
    """First-run metrics keyed by granule (custom engine rows)."""
    out = {}
    path = os.path.join(prev_dir, "summary.csv")
    if os.path.exists(path):
        with open(path) as f:
            for r in csv.DictReader(f):
                if r.get("engine", "custom") == "custom":
                    out[r["granule"]] = r
    return out


def read_registered_bands(gdir, band_names, match_band):
    """Load the first-run registered bands for a granule. Returns
    (all_bands dict, left, top, res, W, H, projection) or None if incomplete."""
    all_bands = {}
    ref = None
    for b, name in band_names.items():
        matches = glob.glob(os.path.join(gdir, f"*_registered_custom_{name}.tif"))
        if not matches:
            continue
        ds = gdal.Open(matches[0])
        all_bands[b] = ds.GetRasterBand(1).ReadAsArray().astype("float32")
        if b == match_band:
            ref = ds
    if match_band not in all_bands or ref is None:
        return None
    gt = ref.GetGeoTransform()
    left, res, top = gt[0], gt[1], gt[3]
    W, H = ref.RasterXSize, ref.RasterYSize
    projection = ref.GetProjection()
    return all_bands, left, top, res, W, H, projection


def second_pass_granule(gdir, out_gdir, cfg, modis_tif, band_names, match_band):
    """Re-run cloud/snow + Stage 3 + Stage 4 on the first-run registered bands.
    Returns a metrics dict, or None if the granule can't be loaded."""
    loaded = read_registered_bands(gdir, band_names, match_band)
    if loaded is None:
        return None
    all_bands, left, top, res, W, H, projection = loaded
    os.makedirs(out_gdir, exist_ok=True)

    # MODIS reference on the same grid
    modis_ds = gdal.Warp("", modis_tif, options=gdal.WarpOptions(
        format="MEM", outputBounds=(left, top - H * res, left + W * res, top),
        xRes=res, yRes=res, resampleAlg="bilinear"))
    modis_arr = modis_ds.GetRasterBand(1).ReadAsArray().astype("float64")
    m_valid = np.isfinite(modis_arr) & (modis_arr > 0)
    m_st = u.gradient_structure(modis_arr, m_valid)

    # cloud + snow on the (already corrected) bands
    data = pipeline.ortho_data_dict(all_bands, left, top, W, H, res)
    cloud, snow, cls = proc.compute_masks(data, cfg)

    avhrr_match = all_bands[match_band]
    gncc_in = u.overall_gncc(avhrr_match, m_st, m_valid)   # == pass-1 registered gNCC

    a_valid = (avhrr_match > 0) & ~cloud
    a_st = u.gradient_structure(avhrr_match, a_valid)
    ta, off = pc.custom_tiepoints(avhrr_match, cloud, m_valid, a_st, m_st)
    ta_a, off_a = np.asarray(ta), np.asarray(off)

    if len(ta_a) >= 8:
        dxf, dyf = u.fit_tps_field(ta_a, off_a, W, H)
        final = u.apply_field(avhrr_match, dxf, dyf)
        _res_xy, err = u.loo_residuals(ta_a, off_a)
        rmse2 = float(np.sqrt(np.mean(err ** 2)))
        med_off = float(np.median(np.hypot(off_a[:, 0], off_a[:, 1])))
        # apply the same field to every band and save the second-pass result
        for b, arr in all_bands.items():
            warped = final if b == match_band else u.apply_field(arr, dxf, dyf)
            name = band_names.get(b, f"b{b}")
            u.write_geotiff(warped, left, top, W, H, projection,
                            os.path.join(out_gdir, f"{os.path.basename(gdir)}_pass2_{name}.tif"),
                            band_desc=f"second-pass registered {name}")
    else:
        final = avhrr_match
        rmse2 = float("nan")
        med_off = float("nan")

    gncc_out = u.overall_gncc(final, m_st, m_valid)
    return {
        "granule": os.path.basename(gdir),
        "gncc_input_p2": gncc_in,            # pass-2 input == pass-1 registered
        "gncc_registered_p2": gncc_out,
        "improvement_p2": gncc_out - gncc_in,
        "tiepoints_p2": int(len(ta_a)),
        "median_offset_p2_px": med_off,
        "loo_rmse_p2": rmse2,
    }


# ---------------------------------------------------------------------------
def build_html(rows, prev, out_html, prev_dir, rerun_dir):
    """pass-1 vs pass-2 comparison HTML."""
    def f(x, fmt="{:+.4f}"):
        try:
            return fmt.format(float(x))
        except (TypeError, ValueError):
            return "—"

    imps = [r["improvement_p2"] for r in rows if np.isfinite(r["improvement_p2"])]
    med_offs = [r["median_offset_p2_px"] for r in rows
                if np.isfinite(r["median_offset_p2_px"])]
    mean_imp = float(np.mean(imps)) if imps else float("nan")
    mean_moff = float(np.mean(med_offs)) if med_offs else float("nan")
    converged = (abs(mean_imp) < 0.005) and (mean_moff < 1.0)

    banner_cls = "ok" if converged else "warn"
    if converged:
        banner = (f"&#10003; The pipeline effectively CONVERGES in one pass. "
                  f"A second pass changed gNCC by only {mean_imp:+.4f} on average "
                  f"(mean residual shift {mean_moff:.2f}px) &mdash; negligible.")
    else:
        banner = (f"&#9888; A second pass changed gNCC by {mean_imp:+.4f} on average "
                  f"(mean residual shift {mean_moff:.2f}px). See per-granule rows.")

    css = """
    body{font-family:system-ui,Arial,sans-serif;margin:24px;background:#fafafa;color:#222}
    h1{margin-bottom:2px}.sub{color:#666;font-size:13px;margin-top:0}
    .banner{padding:12px 16px;border-radius:8px;font-weight:600;margin:16px 0}
    .banner.ok{background:#e6f4ea;color:#137333;border:1px solid #b7e1c4}
    .banner.warn{background:#fef7e0;color:#b06000;border:1px solid #f6d888}
    table{border-collapse:collapse;margin:10px 0 24px;font-size:13px;background:#fff}
    th,td{border:1px solid #ddd;padding:5px 9px;text-align:right}
    th{background:#eee}td.l,th.l{text-align:left}
    .up{color:#188038;font-weight:600}.down{color:#c5221f;font-weight:600}.flat{color:#777}
    .card{background:#fff;border:1px solid #ddd;border-radius:8px;padding:8px 16px;margin:16px 0}
    .note{color:#666;font-size:12px}
    """
    h = [f"<html><head><meta charset='utf-8'><title>Second-pass comparison</title>",
         f"<style>{css}</style></head><body>",
         "<h1>First vs second pipeline pass</h1>",
         f"<p class='sub'>Generated {dt.datetime.now():%Y-%m-%d %H:%M}. "
         f"Pass 1: <code>{os.path.relpath(prev_dir, ROOT)}</code>; "
         f"Pass 2 (re-run on pass-1 corrected bands): "
         f"<code>{os.path.relpath(rerun_dir, ROOT)}</code>.</p>",
         f"<div class='banner {banner_cls}'>{banner}</div>",
         "<div class='card'><h2>Per-granule: does a 2nd pass improve alignment?</h2>",
         "<p class='note'>gNCC = gradient-NCC vs MODIS (higher = better aligned). "
         "Pass-2 input gNCC equals pass-1's registered gNCC. "
         "<b>Median shift</b> is how far the 2nd pass moved pixels &mdash; near 0 "
         "means the first pass already aligned the scene.</p>",
         "<table><tr>"
         "<th class='l'>granule</th>"
         "<th>gNCC baseline<br>(pass 1 in)</th>"
         "<th>gNCC after<br>pass 1</th>"
         "<th>gNCC after<br>pass 2</th>"
         "<th>2nd-pass<br>&Delta;gNCC</th>"
         "<th>2nd-pass<br>tie pts</th>"
         "<th>2nd-pass median<br>shift (px)</th>"
         "<th>2nd-pass<br>LOO RMSE (px)</th></tr>"]
    for r in sorted(rows, key=lambda r: r["granule"]):
        p = prev.get(r["granule"], {})
        imp = r["improvement_p2"]
        cls = "up" if imp > 1e-4 else ("down" if imp < -1e-4 else "flat")
        h.append(
            f"<tr><td class='l'>{r['granule']}</td>"
            f"<td>{f(p.get('gncc_baseline'))}</td>"
            f"<td>{f(p.get('gncc_registered'))}</td>"
            f"<td>{f(r['gncc_registered_p2'])}</td>"
            f"<td class='{cls}'>{f(imp)}</td>"
            f"<td>{r['tiepoints_p2']}</td>"
            f"<td>{f(r['median_offset_p2_px'], '{:.2f}')}</td>"
            f"<td>{f(r['loo_rmse_p2'], '{:.2f}')}</td></tr>")
    h.append("</table></div>")
    h.append("<div class='card'><h3>How to read this</h3><p class='note'>"
             "The pipeline aligns AVHRR to MODIS in a single pass (Stages 3&ndash;4). "
             "Feeding the corrected bands back in and registering again should find "
             "only tiny residual offsets if the first pass worked. A large 2nd-pass "
             "&Delta;gNCC would indicate the first pass left systematic error on the "
             "table; a near-zero &Delta;gNCC with sub-pixel median shift indicates "
             "convergence &mdash; iterating does not help.</p></div>")
    h.append("</body></html>")
    with open(out_html, "w") as fp:
        fp.write("\n".join(h))
    return out_html, mean_imp, converged


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prev-dir", default=os.path.join(ROOT, "output"))
    ap.add_argument("--rerun-dir", default=os.path.join(ROOT, "re-runned outputs"))
    args = ap.parse_args()
    prev_dir = args.prev_dir if os.path.isabs(args.prev_dir) else os.path.join(ROOT, args.prev_dir)
    rerun_dir = args.rerun_dir if os.path.isabs(args.rerun_dir) else os.path.join(ROOT, args.rerun_dir)
    os.makedirs(rerun_dir, exist_ok=True)

    cfg = pipeline.load_config(os.path.join(ROOT, "config.txt"))
    pipeline.apply_config_to_utils(cfg)
    modis_tif = cfg["paths"]["modis_tif"]
    band_names = cfg["bands"]["band_names"]
    match_band = cfg["bands"]["match_band"]

    prev = load_prev_summary(prev_dir)
    granule_dirs = sorted(d for d in glob.glob(os.path.join(prev_dir, "*"))
                          if os.path.isdir(d)
                          and glob.glob(os.path.join(d, "*_registered_custom_*.tif")))
    print(f"Second pass on {len(granule_dirs)} granule(s) from {prev_dir}")

    rows = []
    for i, gdir in enumerate(granule_dirs, 1):
        gran = os.path.basename(gdir)
        print(f"[{i}/{len(granule_dirs)}] {gran}")
        out_gdir = os.path.join(rerun_dir, gran)
        row = second_pass_granule(gdir, out_gdir, cfg, modis_tif, band_names, match_band)
        if row is None:
            print(f"    skipped (no registered bands)")
            continue
        rows.append(row)
        print(f"    gNCC {row['gncc_input_p2']:+.4f} -> {row['gncc_registered_p2']:+.4f} "
              f"(Δ {row['improvement_p2']:+.4f}), {row['tiepoints_p2']} pts, "
              f"median shift {row['median_offset_p2_px']:.2f}px")

    if not rows:
        raise SystemExit("No granules with registered bands found under " + prev_dir)

    # metrics CSV
    csv_path = os.path.join(rerun_dir, "second_pass_metrics.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)

    out_html, mean_imp, converged = build_html(
        rows, prev, os.path.join(rerun_dir, "comparison.html"), prev_dir, rerun_dir)
    print(f"\nWrote {csv_path}")
    print(f"Wrote {out_html}")
    print(f"Mean 2nd-pass ΔgNCC = {mean_imp:+.4f}  -> "
          f"{'CONVERGED (no meaningful improvement)' if converged else 'improvement observed'}")


if __name__ == "__main__":
    main()
