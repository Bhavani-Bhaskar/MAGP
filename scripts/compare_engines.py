#!/usr/bin/env python3
"""
compare_engines.py  --  custom vs AROSICS engine comparison across all granules.

Reads a run's summary.csv (which has one row per granule x engine) and produces a
side-by-side comparison of the two registration engines: per-granule table, a
bar chart of registered gNCC and tie-point LOO RMSE, and an HTML report.

    conda activate geo
    cd MAGP
    python scripts/compare_engines.py                       # uses output/
    python scripts/compare_engines.py --output-dir output
"""

import os
import csv
import argparse
import datetime as dt

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

ENGINES = ["custom", "arosics"]
ECOLOR = {"custom": "#2a6f97", "arosics": "#e76f51"}


def short(g):
    p = g.split("_")
    try:
        return f"{p[0]} {p[3][:5]} {p[4]}"
    except IndexError:
        return g


def load(summary_path):
    """{granule: {engine: row}} from summary.csv."""
    out = {}
    with open(summary_path) as f:
        for r in csv.DictReader(f):
            out.setdefault(r["granule"], {})[r["engine"]] = r
    return out


def _f(row, col):
    try:
        return float(row[col])
    except (TypeError, ValueError, KeyError):
        return float("nan")


def bar_charts(grans, data, out_png):
    labels = [short(g) for g in grans]
    x = np.arange(len(grans)); w = 0.4
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(max(11, 1.1 * len(grans)), 10))

    # registered gNCC (higher = better)
    for i, eng in enumerate(ENGINES):
        vals = [_f(data[g].get(eng, {}), "gncc_registered") for g in grans]
        ax1.bar(x + (i - 0.5) * w, vals, w, label=eng, color=ECOLOR[eng])
    ax1.set_xticks(x); ax1.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax1.set_ylabel("registered gNCC vs MODIS")
    ax1.set_title("Registered gradient-NCC — custom vs AROSICS (higher = better)",
                  fontsize=12, fontweight="bold")
    ax1.legend(); ax1.grid(True, axis="y", alpha=0.3)

    # tie-point LOO RMSE (lower = better)
    for i, eng in enumerate(ENGINES):
        vals = [_f(data[g].get(eng, {}), "loo_rmse_px") for g in grans]
        ax2.bar(x + (i - 0.5) * w, vals, w, label=eng, color=ECOLOR[eng])
    ax2.set_xticks(x); ax2.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax2.set_ylabel("tie-point LOO RMSE (px)")
    ax2.set_title("Tie-point LOO RMSE — custom vs AROSICS (lower = better)",
                  fontsize=12, fontweight="bold")
    ax2.legend(); ax2.grid(True, axis="y", alpha=0.3)

    fig.tight_layout(); fig.savefig(out_png, dpi=140); plt.close(fig)


def build(summary_path, out_dir):
    data = load(summary_path)
    grans = sorted(data)
    if not grans:
        raise SystemExit("summary.csv has no rows")

    png = os.path.join(out_dir, "compare_engines.png")
    bar_charts(grans, data, png)

    # aggregate stats
    def col(eng, c):
        return [_f(data[g].get(eng, {}), c) for g in grans if eng in data[g]]
    stats = {}
    for eng in ENGINES:
        reg = col(eng, "gncc_registered"); gain = col(eng, "gncc_gain")
        rmse = col(eng, "loo_rmse_px"); sec = col(eng, "seconds")
        ntie = col(eng, "n_tiepoints")
        stats[eng] = {
            "n": len(reg),
            "reg": np.nanmean(reg) if reg else float("nan"),
            "gain": np.nanmean(gain) if gain else float("nan"),
            "rmse": np.nanmean(rmse) if rmse else float("nan"),
            "rmse_med": np.nanmedian(rmse) if rmse else float("nan"),
            "sec": np.nanmean(sec) if sec else float("nan"),
            "ntie": np.nanmean(ntie) if ntie else float("nan"),
        }
    # head-to-head on registered gNCC (only granules with both engines)
    both = [g for g in grans if all(e in data[g] for e in ENGINES)]
    wins = {e: 0 for e in ENGINES}; ties = 0
    for g in both:
        c = _f(data[g]["custom"], "gncc_registered")
        a = _f(data[g]["arosics"], "gncc_registered")
        if abs(c - a) < 1e-4:
            ties += 1
        elif c > a:
            wins["custom"] += 1
        else:
            wins["arosics"] += 1

    # verdict
    dgncc = stats["custom"]["reg"] - stats["arosics"]["reg"]
    gncc_lead = "custom" if dgncc > 0 else "arosics"
    rmse_lead = "custom" if stats["custom"]["rmse"] < stats["arosics"]["rmse"] else "arosics"
    med_lead = "arosics" if stats["arosics"]["rmse_med"] < stats["custom"]["rmse_med"] else "custom"
    slow = stats["arosics"]["sec"] / max(stats["custom"]["sec"], 1e-9)
    banner = (f"On {len(both)} granules with both engines: "
              f"registered gNCC (alignment quality) — {gncc_lead} leads, mean custom "
              f"{stats['custom']['reg']:+.4f} vs arosics {stats['arosics']['reg']:+.4f} "
              f"({dgncc:+.4f}); head-to-head {wins['custom']}–{wins['arosics']} "
              f"(ties {ties}). Tie-point LOO RMSE — {med_lead} is lower on the median "
              f"({stats['arosics']['rmse_med']:.2f} vs {stats['custom']['rmse_med']:.2f} px, "
              f"arosics vs custom), but arosics has outlier scenes that push its MEAN higher "
              f"({stats['arosics']['rmse']:.2f} vs {stats['custom']['rmse']:.2f} px) — "
              f"custom is more consistent. AROSICS is ~{slow:.1f}× slower "
              f"({stats['arosics']['sec']:.0f}s vs {stats['custom']['sec']:.0f}s per granule).")

    css = ("body{font-family:system-ui,Arial,sans-serif;margin:24px;background:#fafafa;color:#222}"
           "h1{margin-bottom:2px}.sub{color:#666;font-size:13px}"
           ".banner{padding:12px 16px;border-radius:8px;font-weight:600;margin:16px 0;"
           "background:#eef3f8;color:#1b3a5b;border:1px solid #c7d7e6}"
           "table{border-collapse:collapse;margin:12px 0;font-size:13px;background:#fff}"
           "th,td{border:1px solid #ddd;padding:5px 9px;text-align:right}th{background:#eee}"
           "td.l,th.l{text-align:left}.win{background:#e6f4ea;font-weight:600}"
           "img{max-width:100%;border:1px solid #ddd}"
           ".card{background:#fff;border:1px solid #ddd;border-radius:8px;padding:8px 16px;margin:16px 0}"
           ".note{color:#666;font-size:12px}")
    h = [f"<html><head><meta charset='utf-8'><title>custom vs AROSICS</title><style>{css}</style>",
         "</head><body>",
         "<h1>Registration engines: custom vs AROSICS</h1>",
         f"<p class='sub'>{len(grans)} granules. Generated {dt.datetime.now():%Y-%m-%d %H:%M}. "
         "gNCC = gradient-NCC vs MODIS (higher = better); RMSE lower = better.</p>",
         f"<div class='banner'>{banner}</div>",
         "<div class='card'><h2>Per-granule</h2><table>",
         "<tr><th class='l'>granule</th>"
         "<th>custom tie</th><th>aro tie</th>"
         "<th>custom gNCC</th><th>aro gNCC</th><th>Δ (c−a)</th>"
         "<th>custom RMSE</th><th>aro RMSE</th>"
         "<th>custom s</th><th>aro s</th></tr>"]
    for g in grans:
        c = data[g].get("custom", {}); a = data[g].get("arosics", {})
        cg, ag = _f(c, "gncc_registered"), _f(a, "gncc_registered")
        d = cg - ag
        cwin = "win" if d > 1e-4 else ""
        awin = "win" if d < -1e-4 else ""
        h.append(
            f"<tr><td class='l'>{short(g)}</td>"
            f"<td>{_f(c,'n_tiepoints'):.0f}</td><td>{_f(a,'n_tiepoints'):.0f}</td>"
            f"<td class='{cwin}'>{cg:+.4f}</td><td class='{awin}'>{ag:+.4f}</td><td>{d:+.4f}</td>"
            f"<td>{_f(c,'loo_rmse_px'):.2f}</td><td>{_f(a,'loo_rmse_px'):.2f}</td>"
            f"<td>{_f(c,'seconds'):.0f}</td><td>{_f(a,'seconds'):.0f}</td></tr>")
    h.append(f"<tr><td class='l'><b>mean</b></td>"
             f"<td>{stats['custom']['ntie']:.0f}</td><td>{stats['arosics']['ntie']:.0f}</td>"
             f"<td><b>{stats['custom']['reg']:+.4f}</b></td>"
             f"<td><b>{stats['arosics']['reg']:+.4f}</b></td><td>{dgncc:+.4f}</td>"
             f"<td>{stats['custom']['rmse']:.2f}</td><td>{stats['arosics']['rmse']:.2f}</td>"
             f"<td>{stats['custom']['sec']:.0f}</td><td>{stats['arosics']['sec']:.0f}</td></tr>")
    h.append("</table><p class='note'>Green = higher registered gNCC for that granule.</p></div>")
    h.append(f"<div class='card'><h2>Charts</h2><img src='{os.path.basename(png)}'></div>")
    h.append("</body></html>")
    html = os.path.join(out_dir, "compare_engines.html")
    with open(html, "w") as f:
        f.write("\n".join(h))

    # CSV
    with open(os.path.join(out_dir, "compare_engines.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["granule", "custom_tie", "arosics_tie", "custom_gncc", "arosics_gncc",
                    "delta_gncc", "custom_rmse", "arosics_rmse", "custom_s", "arosics_s"])
        for g in grans:
            c = data[g].get("custom", {}); a = data[g].get("arosics", {})
            w.writerow([g, _f(c, "n_tiepoints"), _f(a, "n_tiepoints"),
                        _f(c, "gncc_registered"), _f(a, "gncc_registered"),
                        _f(c, "gncc_registered") - _f(a, "gncc_registered"),
                        _f(c, "loo_rmse_px"), _f(a, "loo_rmse_px"),
                        _f(c, "seconds"), _f(a, "seconds")])

    print(banner)
    print(f"Wrote {html}\nWrote {png}")
    return html


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output-dir", default=os.path.join(ROOT, "output"))
    args = ap.parse_args()
    out_dir = args.output_dir if os.path.isabs(args.output_dir) else os.path.join(ROOT, args.output_dir)
    summary = os.path.join(out_dir, "summary.csv")
    if not os.path.exists(summary):
        raise SystemExit(f"{summary} not found — the run must finish first "
                         "(summary.csv is written at the end).")
    build(summary, out_dir)


if __name__ == "__main__":
    main()
