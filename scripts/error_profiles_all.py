"""
error_profiles_all.py  --  combined registration-error profiles for ALL granules.

Two big scatter plots (one report):
  Plot 1  Across-track error (px) vs pixel  (across-track)   -- every granule overlaid
  Plot 2  Along-track  error (px) vs line   (along-track)    -- every granule overlaid

Each granule gets its OWN colour (hue); within a granule, points are shaded along
that hue's gradient by their registration-error magnitude (light = low, dark = high).

FIXED, batch-consistent scales (so this report and a later 14-file batch match):
  * y (error) axis:  +/- Y_LIM px, identical on both plots
  * x axis:          0 .. X_MAX  (pixel / line), identical on both plots
  * per-point shade: registration error normalised 0 .. ERR_VMAX px

Reads the per-granule tie-point CSVs written by the pipeline
(<out>/<gran>/*_custom_tiepoints.csv) and writes, under --output-dir:
  error_profiles_all.pdf, error_profiles_all_across.png, error_profiles_all_along.png

    conda activate geo
    cd MAGP
    python scripts/error_profiles_all.py            # uses output/
    python scripts/error_profiles_all.py --output-dir "re-runned outputs"
"""

import os
import glob
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# ======================= FIXED BATCH STYLE (do not vary) =====================
X_MAX = 5000          # px, x-axis upper limit (pixel & line), same on both plots
Y_LIM = 12            # px, y-axis is [-Y_LIM, +Y_LIM] on both plots
ERR_VMAX = 7.0        # px, per-point shade saturates here (matches the per-file report)
ERR_VMIN = 0.0
MARKER = 12           # scatter marker size
SHADE_LO = 0.38       # clip each granule's colormap so low-error points stay visible

# One distinct-hue SEQUENTIAL colormap per granule (supports up to 14 cleanly).
GRANULE_CMAPS = [
    "Blues", "Oranges", "Greens", "Reds", "Purples",
    "YlOrBr", "PuRd", "GnBu", "Greys", "BuGn",
    "RdPu", "YlGn", "PuBu", "OrRd",
]
# =============================================================================


def _truncate(cmap_name, lo=SHADE_LO, hi=1.0, n=256):
    base = plt.get_cmap(cmap_name)
    return mcolors.LinearSegmentedColormap.from_list(
        f"{cmap_name}_t", base(np.linspace(lo, hi, n)))


def short_label(gran):
    """MTB_AVHR_LAC_02DEC2025_0434_68527_... -> 'MTB 02DEC 0434'."""
    p = gran.split("_")
    try:
        return f"{p[0]} {p[3][:5]} {p[4]}"
    except IndexError:
        return gran


def load_all(out_dir):
    """Return a list of (granule, DataFrame) sorted by granule name."""
    csvs = sorted(glob.glob(os.path.join(out_dir, "*", "*_custom_tiepoints.csv")))
    data = []
    for c in csvs:
        gran = os.path.basename(os.path.dirname(c))
        df = pd.read_csv(c)
        if len(df):
            data.append((gran, df))
    return data


def _panel(ax, data, xcol, ycol, xlabel, ylabel, title):
    norm = mcolors.Normalize(vmin=ERR_VMIN, vmax=ERR_VMAX)
    handles = []
    for i, (gran, df) in enumerate(data):
        cmap = _truncate(GRANULE_CMAPS[i % len(GRANULE_CMAPS)])
        ax.scatter(df[xcol], df[ycol], c=df["registration_error"], cmap=cmap,
                   norm=norm, s=MARKER, linewidths=0, alpha=0.9, zorder=2)
        handles.append(Line2D([0], [0], marker="o", linestyle="",
                              markerfacecolor=cmap(0.8), markeredgecolor="none",
                              markersize=8, label=short_label(gran)))
    ax.axhline(0, color="0.4", lw=1.0, zorder=1)
    ax.set_xlim(0, X_MAX)
    ax.set_ylim(-Y_LIM, Y_LIM)
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3)
    leg = ax.legend(handles=handles, title="Granule (hue)", loc="center left",
                    bbox_to_anchor=(1.01, 0.5), fontsize=9, title_fontsize=10,
                    frameon=True)
    ax.add_artist(leg)
    # secondary note (inside the plot, bottom-left) on what the shade means
    ax.text(0.012, 0.03,
            "point shade = registration error 0–{:.0f} px  (light → dark)".format(ERR_VMAX),
            transform=ax.transAxes, fontsize=9, color="0.35", va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.8", alpha=0.8))
    return leg


def make_figure(data, xcol, ycol, xlabel, ylabel, title):
    fig, ax = plt.subplots(figsize=(16, 8))
    leg = _panel(ax, data, xcol, ycol, xlabel, ylabel, title)
    fig.subplots_adjust(left=0.06, right=0.80, top=0.92, bottom=0.10)
    fig._extra_artists = [leg]          # ensure the outside legend is saved
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output-dir", default=os.path.join(ROOT, "output"),
                    help="run folder holding <gran>/*_custom_tiepoints.csv (default: output/)")
    args = ap.parse_args()
    out_dir = args.output_dir if os.path.isabs(args.output_dir) \
        else os.path.join(ROOT, args.output_dir)

    data = load_all(out_dir)
    if not data:
        raise SystemExit(f"No *_custom_tiepoints.csv found under {out_dir}")
    n = len(data)
    print(f"Combining {n} granule(s) from {out_dir}")

    fig_across = make_figure(
        data, "pixel", "across_track_error",
        "Pixel (Across-track)", "Across-track error (px)",
        f"Registration error profiles — Across-track error vs pixel  (all {n} granules)")
    fig_along = make_figure(
        data, "line", "along_track_error",
        "Line (Along-track)", "Along-track error (px)",
        f"Registration error profiles — Along-track error vs line  (all {n} granules)")

    across_png = os.path.join(out_dir, "error_profiles_all_across.png")
    along_png = os.path.join(out_dir, "error_profiles_all_along.png")
    pdf_path = os.path.join(out_dir, "error_profiles_all.pdf")
    fig_across.savefig(across_png, dpi=150, bbox_inches="tight",
                       bbox_extra_artists=fig_across._extra_artists)
    fig_along.savefig(along_png, dpi=150, bbox_inches="tight",
                      bbox_extra_artists=fig_along._extra_artists)
    with PdfPages(pdf_path) as pdf:
        pdf.savefig(fig_across, dpi=150, bbox_inches="tight",
                    bbox_extra_artists=fig_across._extra_artists)
        pdf.savefig(fig_along, dpi=150, bbox_inches="tight",
                    bbox_extra_artists=fig_along._extra_artists)
    plt.close(fig_across); plt.close(fig_along)

    print("Wrote:")
    for p in (pdf_path, across_png, along_png):
        print("  " + p)


if __name__ == "__main__":
    main()
