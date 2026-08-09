"""
compare_runs.py  --  re-run reproducibility comparison.

Compares the metrics of a re-run of the pipeline (default: "re-runned outputs/")
against the first run (default: "output/") and writes a comparative HTML report
into the re-run folder.

The custom engine is deterministic, so a faithful re-run should reproduce every
"result" metric (tie-point count, LOO RMSE, gNCC, cloud/snow %) exactly; only the
wall-clock timings are expected to differ run-to-run. This report makes any drift
obvious.

Usage
-----
    conda activate geo
    cd MAGP
    # (A) re-run the pipeline into "re-runned outputs/" then compare:
    python scripts/compare_runs.py --run
    # (B) just compare two already-populated run folders:
    python scripts/compare_runs.py
    # custom folders:
    python scripts/compare_runs.py --prev-dir output --rerun-dir "re-runned outputs"

Outputs:  <rerun-dir>/comparison.html
"""

import os
import sys
import csv
import argparse
import datetime as dt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# Metrics that MUST reproduce (label, csv column, abs tolerance, format).
REPRO_METRICS = [
    ("Tie points",       "n_tiepoints",     0.0,   "{:.0f}"),
    ("LOO RMSE (px)",    "loo_rmse_px",     1e-6,  "{:.3f}"),
    ("gNCC baseline",    "gncc_baseline",   1e-6,  "{:+.4f}"),
    ("gNCC registered",  "gncc_registered", 1e-6,  "{:+.4f}"),
    ("ΔgNCC",            "gncc_gain",       1e-6,  "{:+.4f}"),
    ("Cloud %",          "cloud_pct",       1e-6,  "{:.2f}"),
    ("Snow %",           "snow_pct",        1e-6,  "{:.2f}"),
]
# Timing columns (informational; expected to differ). (label, source, column, fmt)
TIMING_METRICS = [
    ("Total (s)",     "timings", "total_s",         "{:.0f}"),
    ("Stage 2 (s)",   "timings", "stage2_ortho",    "{:.1f}"),
    ("Register (s)",  "timings", "register_custom", "{:.1f}"),
    ("Report (s)",    "timings", "report_custom",   "{:.1f}"),
]


def load_csv(path, key_cols):
    """Load a CSV into {key_tuple: row_dict}. Missing file -> {}."""
    out = {}
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for r in csv.DictReader(f):
            out[tuple(r[k] for k in key_cols)] = r
    return out


def _f(row, col):
    """Parse a float from a CSV cell; '' / missing -> None."""
    if row is None or col not in row or row[col] in ("", None):
        return None
    try:
        return float(row[col])
    except ValueError:
        return None


def build_html(prev_dir, rerun_dir, out_html):
    prev = load_csv(os.path.join(prev_dir, "summary.csv"), ["granule", "engine"])
    new = load_csv(os.path.join(rerun_dir, "summary.csv"), ["granule", "engine"])
    prev_t = load_csv(os.path.join(prev_dir, "timings.csv"), ["granule"])
    new_t = load_csv(os.path.join(rerun_dir, "timings.csv"), ["granule"])

    keys = sorted(set(prev) | set(new))
    if not keys:
        raise SystemExit(f"No summary.csv found in either {prev_dir} or {rerun_dir}")

    # ---- per-granule reproducibility check ----
    n_ident = n_total = 0
    body_rows = []
    for gran, eng in keys:
        p, nrow = prev.get((gran, eng)), new.get((gran, eng))
        present = p is not None and nrow is not None
        n_total += 1
        diffs = 0
        cells = []
        for label, col, tol, fmt in REPRO_METRICS:
            pv, nv = _f(p, col), _f(nrow, col)
            if pv is None or nv is None:
                cells.append(("na", "—", "—", ""))
                continue
            delta = nv - pv
            same = abs(delta) <= tol
            if not same:
                diffs += 1
            dtxt = "0" if same else fmt.format(delta)
            cells.append(("same" if same else "diff",
                          fmt.format(pv), fmt.format(nv), dtxt))
        reproduced = present and diffs == 0
        if reproduced:
            n_ident += 1
        body_rows.append((gran, eng, present, reproduced, diffs, cells))

    all_ok = n_ident == n_total
    banner_cls = "ok" if all_ok else "warn"
    banner = (f"&#10003; All {n_total} granule(s) reproduced identically "
              f"on every result metric." if all_ok else
              f"&#9888; {n_ident}/{n_total} granule(s) reproduced identically; "
              f"{n_total - n_ident} show differences (see red cells).")

    # ---- HTML ----
    css = """
    body{font-family:system-ui,Arial,sans-serif;margin:24px;background:#fafafa;color:#222}
    h1{margin-bottom:2px} .sub{color:#666;font-size:13px;margin-top:0}
    .banner{padding:12px 16px;border-radius:8px;font-weight:600;margin:16px 0}
    .banner.ok{background:#e6f4ea;color:#137333;border:1px solid #b7e1c4}
    .banner.warn{background:#fef7e0;color:#b06000;border:1px solid #f6d888}
    table{border-collapse:collapse;margin:10px 0 26px;font-size:13px;background:#fff}
    th,td{border:1px solid #ddd;padding:5px 9px;text-align:right}
    th{background:#eee} td.l,th.l{text-align:left}
    td.same{color:#188038} td.diff{background:#fce8e6;color:#c5221f;font-weight:600}
    td.na{color:#999} .pair{color:#555;font-size:12px}
    .metric{font-weight:600}
    .card{background:#fff;border:1px solid #ddd;border-radius:8px;padding:8px 16px;margin:16px 0}
    .note{color:#666;font-size:12px;margin-top:4px}
    """
    h = [f"<html><head><meta charset='utf-8'><title>Re-run comparison</title>",
         f"<style>{css}</style></head><body>",
         "<h1>Pipeline re-run comparison</h1>",
         f"<p class='sub'>Generated {dt.datetime.now():%Y-%m-%d %H:%M}. "
         f"Previous: <code>{os.path.relpath(prev_dir, ROOT)}</code> &nbsp;vs&nbsp; "
         f"Re-run: <code>{os.path.relpath(rerun_dir, ROOT)}</code>.</p>",
         f"<div class='banner {banner_cls}'>{banner}</div>"]

    # ---- reproducibility table (per metric: prev / re-run, Δ highlighted) ----
    h.append("<div class='card'><h2>Result metrics (must reproduce)</h2>")
    h.append("<p class='note'>Each cell shows <b>previous</b> then <b>re-run</b>; "
             "matching cells are green, differences are highlighted red with the delta.</p>")
    h.append("<table><tr><th class='l'>granule</th><th class='l'>engine</th>")
    for label, *_ in REPRO_METRICS:
        h.append(f"<th>{label}</th>")
    h.append("<th>Reproduced?</th></tr>")
    for gran, eng, present, reproduced, diffs, cells in body_rows:
        h.append(f"<tr><td class='l'>{gran}</td><td class='l'>{eng}</td>")
        for cls, pv, nv, dtxt in cells:
            if cls == "na":
                h.append("<td class='na'>—</td>")
            elif cls == "same":
                h.append(f"<td class='same'>{nv}</td>")
            else:
                h.append(f"<td class='diff'>{pv} &rarr; {nv}<br><span class='pair'>&Delta; {dtxt}</span></td>")
        if not present:
            verdict = "<td class='diff'>missing</td>"
        elif reproduced:
            verdict = "<td class='same'>&#10003; yes</td>"
        else:
            verdict = f"<td class='diff'>&#9888; {diffs} diff(s)</td>"
        h.append(verdict + "</tr>")
    h.append("</table></div>")

    # ---- timing table (informational) ----
    h.append("<div class='card'><h2>Timings (informational &mdash; expected to differ)</h2>")
    h.append("<p class='note'>Wall-clock timings vary run-to-run with machine load "
             "and thread scheduling; differences here are normal and not a regression.</p>")
    h.append("<table><tr><th class='l'>granule</th>")
    for label, *_ in TIMING_METRICS:
        h.append(f"<th>prev {label}</th><th>re-run {label}</th><th>&Delta;</th>")
    h.append("</tr>")
    for gran, eng in keys:
        h.append(f"<tr><td class='l'>{gran}</td>")
        for label, _src, col, fmt in TIMING_METRICS:
            pv, nv = _f(prev_t.get((gran,)), col), _f(new_t.get((gran,)), col)
            if pv is None or nv is None:
                h.append("<td class='na'>—</td><td class='na'>—</td><td class='na'>—</td>")
            else:
                d = nv - pv
                h.append(f"<td>{fmt.format(pv)}</td><td>{fmt.format(nv)}</td>"
                         f"<td>{('+' if d>=0 else '')}{fmt.format(d)}</td>")
        h.append("</tr>")
    h.append("</table></div>")

    h.append("</body></html>")
    with open(out_html, "w") as f:
        f.write("\n".join(h))
    return out_html, all_ok, n_ident, n_total


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prev-dir", default=os.path.join(ROOT, "output"),
                    help="first-run output folder (default: output/)")
    ap.add_argument("--rerun-dir", default=os.path.join(ROOT, "re-runned outputs"),
                    help="re-run output folder (default: 're-runned outputs/')")
    ap.add_argument("--run", action="store_true",
                    help="re-run the pipeline into --rerun-dir before comparing")
    args = ap.parse_args()

    prev_dir = args.prev_dir if os.path.isabs(args.prev_dir) else os.path.join(ROOT, args.prev_dir)
    rerun_dir = args.rerun_dir if os.path.isabs(args.rerun_dir) else os.path.join(ROOT, args.rerun_dir)

    if args.run:
        sys.path.insert(0, ROOT)
        import main as pipeline
        print(f"Re-running pipeline into: {rerun_dir}")
        pipeline.main(output_dir=rerun_dir)

    os.makedirs(rerun_dir, exist_ok=True)
    out_html = os.path.join(rerun_dir, "comparison.html")
    path, all_ok, n_ident, n_total = build_html(prev_dir, rerun_dir, out_html)
    print(f"Wrote {path}")
    print(f"Reproduced identically: {n_ident}/{n_total} granule(s). "
          f"{'ALL OK' if all_ok else 'DIFFERENCES FOUND'}")


if __name__ == "__main__":
    main()
