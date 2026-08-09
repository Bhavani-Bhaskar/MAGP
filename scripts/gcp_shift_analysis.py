#!/usr/bin/env python3
"""
Clean the MetOp-B/C AVHRR-LAC ERDAS IMAGINE GCP/tie-point reports into per-report
CSVs, tagging every tie point with a 3x3 spatial region.

Each .xlsx in InputGCPs-excel/.../results/ has a GCP table (Sheet1) with columns:
    Point # | Point Origin | Point ID | X Input | Y Input | X Ref | Y Ref |
    Z Ref | X Residual | Y Residual | Error | Contribution | Match

For each report we write a CSV with these columns:
    Point Origin, Point ID, X Input, Y Input, X Ref, Y Ref, Z Ref,
    X Residual, Y Residual, Error, Radial RMSE, Contribution, Match, Region

Region assignment (user's spec):
    * Basis      : image-pixel coordinates X Input (column) and Y Input (row).
    * Grid       : each granule's own [min, max] range of X Input and Y Input is
                   split into equal thirds (per-granule bounding box).
    * Columns    : X Input thirds  -> left / center / right
    * Rows       : Y Input thirds  -> top / middle / bottom   (top = smallest Y,
                   the image convention: row 0 is the top of the image)
    * Region     = "<row> <col>", e.g. "top left" ... "bottom right"  (9 regions)
    Radial RMSE  = sqrt(X Residual^2 + Y Residual^2)  (per point).

Only 4 of the granules in psdd_mtb_mtc have GCP reports (mtb/mtc x 05mar/15feb),
each in a `v1` and an `a` variant -> 8 CSVs.

The `geo`/`satreg` conda envs have matplotlib but NOT openpyxl, so the .xlsx is
read with a tiny stdlib zipfile+xml reader (no extra dependencies).

Shift analysis (best point per region -> line plots), for each report:
    * pick each region's BEST tie point = highest Match (tie-break lowest Error)
    * longitudinal shift = that point's X Residual, latitudinal = Y Residual (px)
    * 6 line panels/file: 3 row-strips (ΔX across-track) + 3 col-strips (ΔY
      along-track); empty region -> linear extrapolation, flagged "inferred"
    * 2 comparison plots: file-level shift (mean of the 9 region best-points)
      per file, x = granule, variant by marker (o=a, D=v1)

Outputs -> plotting/cleaned data/
    * 8 CSVs                    <granule>_<variant>.csv
    * 8 region-map PNGs         region_maps/<granule>_<variant>_regions.png
Outputs -> plotting/ShiftAnalysis-plots/
    * 8 per-file line plots     <granule>_<variant>_shifts.png
    * 2 comparison plots        compare_longitudinal_dX.png, compare_latitudinal_dY.png
"""

import csv
import glob
import math
import os
import re
import zipfile
import xml.etree.ElementTree as ET

import numpy as np
import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
XLSX_DIR = os.path.join(
    HERE, "InputGCPs-excel", "psdd_metop_b_c_v1_results", "results"
)
OUT_DIR = os.path.join(HERE, "cleaned data")
PLOT_DIR = os.path.join(OUT_DIR, "region_maps")
SHIFT_DIR = os.path.join(HERE, "ShiftAnalysis-plots")

# OOXML spreadsheet namespace
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"

# GCP-table source columns, and the CSV output header.
SRC_COLS = [
    "Point Origin", "Point ID", "X Input", "Y Input", "X Ref", "Y Ref",
    "Z Ref", "X Residual", "Y Residual", "Error", "Contribution", "Match",
]
CSV_HEADER = [
    "Point Origin", "Point ID", "X Input", "Y Input", "X Ref", "Y Ref",
    "Z Ref", "X Residual", "Y Residual", "Error", "Radial RMSE",
    "Contribution", "Match", "Region",
]

COL_LABELS = ["left", "center", "right"]     # X Input thirds
ROW_LABELS = ["top", "middle", "bottom"]     # Y Input thirds (top = min Y)


# ---------------------------------------------------------------------------
# Minimal .xlsx reader (stdlib only)
# ---------------------------------------------------------------------------
def _col_to_idx(cell_ref):
    """'D13' -> 3 (0-based column index)."""
    letters = re.match(r"[A-Z]+", cell_ref).group(0)
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def _row_of(cell_ref):
    """'D13' -> 13."""
    return int(re.search(r"\d+", cell_ref).group(0))


def _read_sheet_grid(path, sheet="sheet1"):
    """Return {row_number: {col_idx: value}} with shared strings resolved."""
    with zipfile.ZipFile(path) as z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            sroot = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in sroot.findall(f"{NS}si"):
                shared.append("".join(t.text or "" for t in si.iter(f"{NS}t")))
        wroot = ET.fromstring(z.read(f"xl/worksheets/{sheet}.xml"))

    grid = {}
    for row in wroot.iter(f"{NS}row"):
        for c in row.findall(f"{NS}c"):
            ref = c.get("r")
            if not ref:
                continue
            r, col, ctype = _row_of(ref), _col_to_idx(ref), c.get("t")
            v = c.find(f"{NS}v")
            if v is None or v.text is None:
                val = None
            elif ctype == "s":
                val = shared[int(v.text)]
            elif ctype == "str":
                val = v.text
            else:
                try:
                    val = float(v.text)
                except ValueError:
                    val = v.text
            grid.setdefault(r, {})[col] = val
    return grid


def read_report(path):
    """Parse a report .xlsx -> list of row dicts (SRC_COLS), keeping strings.

    A row is kept only if X Input and Y Input are numeric (a real tie point)."""
    grid = _read_sheet_grid(path, "sheet1")

    header_row = None
    for r in sorted(grid):
        cells = grid[r]
        first = cells.get(min(cells)) if cells else None
        if isinstance(first, str) and first.strip() == "Point #":
            header_row = r
            break
    if header_row is None:
        raise ValueError(f"No 'Point #' header row found in {path}")

    name_to_col = {v.strip(): k for k, v in grid[header_row].items()
                   if isinstance(v, str)}
    for name in SRC_COLS:
        if name not in name_to_col:
            raise ValueError(f"Column {name!r} missing in {path}")

    rows = []
    for r in sorted(grid):
        if r <= header_row:
            continue
        cells = grid[r]
        rec = {name: cells.get(name_to_col[name]) for name in SRC_COLS}
        if not (isinstance(rec["X Input"], (int, float))
                and isinstance(rec["Y Input"], (int, float))):
            continue
        rows.append(rec)
    return rows


# ---------------------------------------------------------------------------
# Region assignment
# ---------------------------------------------------------------------------
def _third(value, vmin, vmax):
    """Index 0/1/2 of the equal-thirds bin of `value` within [vmin, vmax]."""
    if vmax <= vmin:
        return 0
    frac = (value - vmin) / (vmax - vmin)
    return min(int(frac * 3), 2)   # value == vmax -> 2


def assign_regions(rows):
    """Add a 'Region' key to each row using per-granule X/Y Input thirds.
    Returns (x_edges, y_edges) grid lines for plotting."""
    xs = [row["X Input"] for row in rows]
    ys = [row["Y Input"] for row in rows]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    for row in rows:
        ci = _third(row["X Input"], xmin, xmax)   # left/center/right
        ri = _third(row["Y Input"], ymin, ymax)   # top/middle/bottom
        row["Region"] = f"{ROW_LABELS[ri]} {COL_LABELS[ci]}"
    x_edges = [xmin + (xmax - xmin) * k / 3 for k in range(4)]
    y_edges = [ymin + (ymax - ymin) * k / 3 for k in range(4)]
    return x_edges, y_edges


# ---------------------------------------------------------------------------
# CSV writing
# ---------------------------------------------------------------------------
def write_csv(rows, out_path):
    with open(out_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(CSV_HEADER)
        for row in rows:
            xr, yr = row["X Residual"], row["Y Residual"]
            radial = (round(math.hypot(xr, yr), 4)
                      if isinstance(xr, (int, float))
                      and isinstance(yr, (int, float)) else "")
            w.writerow([
                row["Point Origin"], row["Point ID"], row["X Input"],
                row["Y Input"], row["X Ref"], row["Y Ref"], row["Z Ref"],
                xr, yr, row["Error"], radial, row["Contribution"],
                row["Match"], row["Region"],
            ])


# ---------------------------------------------------------------------------
# Region-map plot (verification / the "plot the coordinates" step)
# ---------------------------------------------------------------------------
REGION_ORDER = [f"{r} {c}" for r in ROW_LABELS for c in COL_LABELS]
REGION_COLORS = dict(zip(REGION_ORDER, plt.get_cmap("tab10").colors))


def plot_regions(name, rows, x_edges, y_edges, out_png):
    fig, ax = plt.subplots(figsize=(9, 8))
    for region in REGION_ORDER:
        pts = [(row["X Input"], row["Y Input"]) for row in rows
               if row["Region"] == region]
        if not pts:
            continue
        xs, ys = zip(*pts)
        ax.scatter(xs, ys, s=18, color=REGION_COLORS[region],
                   label=f"{region} (n={len(pts)})", edgecolors="none")
    for xe in x_edges[1:-1]:
        ax.axvline(xe, color="0.4", ls="--", lw=0.9)
    for ye in y_edges[1:-1]:
        ax.axhline(ye, color="0.4", ls="--", lw=0.9)
    # region name labels at cell centres
    xc = [(x_edges[i] + x_edges[i + 1]) / 2 for i in range(3)]
    yc = [(y_edges[i] + y_edges[i + 1]) / 2 for i in range(3)]
    for ri, r in enumerate(ROW_LABELS):
        for ci, c in enumerate(COL_LABELS):
            ax.text(xc[ci], yc[ri], f"{r}\n{c}", ha="center", va="center",
                    fontsize=11, color="0.25", alpha=0.35, fontweight="bold")
    ax.set_xlabel("X Input  (across-track pixel / column)")
    ax.set_ylabel("Y Input  (along-track pixel / row)")
    ax.set_title(f"3x3 region segmentation — {name}")
    ax.invert_yaxis()   # image convention: row 0 (top) at the top
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5),
              title="Region (n points)")
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Shift analysis  (best point per region -> strip line plots + comparison)
#   longitudinal shift = X Residual, latitudinal shift = Y Residual (px);
#   "best point" = the region's highest-Match tie point (tie-break lowest Error).
#   Empty regions are linearly extrapolated from the strip's measured cells.
# ---------------------------------------------------------------------------
def _num(v):
    return v if isinstance(v, (int, float)) else None


def _agg(residuals):
    """Count-weighted mean + standard error of a list of residuals (px).
    (A plain mean over all points == count-weighted mean of the sub-groups.)"""
    vals = [v for v in residuals if v is not None]
    n = len(vals)
    if n == 0:
        return {"n": 0, "mean": None, "sem": 0.0}
    mean = sum(vals) / n
    if n > 1:
        var = sum((v - mean) ** 2 for v in vals) / (n - 1)
        sem = math.sqrt(var) / math.sqrt(n)
    else:
        sem = 0.0
    return {"n": n, "mean": mean, "sem": sem}


def best_point(rows, region):
    """The single 'best' tie point in a region: highest Match, tie-break lowest
    Error. Returns the row dict, or None if the region has no GCPs."""
    cands = [r for r in rows if r["Region"] == region]
    if not cands:
        return None

    def key(r):
        m, e = _num(r["Match"]), _num(r["Error"])
        return (-(m if m is not None else -1.0),
                e if e is not None else float("inf"))

    return sorted(cands, key=key)[0]


def strip_line(rows, cells, comp):
    """For a 1x3 / 3x1 strip (list of 3 region names), pick each region's best
    point and take its `comp` shift. Empty regions are linearly extrapolated
    from the measured cells and flagged inferred.
    Returns a list of dicts: {value, n, inferred, pid, match}."""
    out = []
    for reg in cells:
        bp = best_point(rows, reg)
        n = sum(1 for r in rows if r["Region"] == reg)
        out.append({"value": _num(bp[comp]) if bp else None, "n": n,
                    "inferred": False,
                    "pid": (bp["Point ID"] if bp else None),
                    "match": (_num(bp["Match"]) if bp else None)})
    xs = [i for i, c in enumerate(out) if c["value"] is not None]
    ys = [out[i]["value"] for i in xs]
    for i, c in enumerate(out):
        if c["value"] is None and len(xs) >= 2:
            m, b = np.polyfit(xs, ys, 1)     # linear fit through measured cells
            c["value"], c["inferred"] = float(m * i + b), True
        elif c["value"] is None and len(xs) == 1:
            c["value"], c["inferred"] = ys[0], True   # flat fallback
    return out


def file_shift(rows):
    """File-level single shift = mean (+/- SEM) of the 9 region best-points'
    residuals. Returns (dx_stats, dy_stats)."""
    bx, by = [], []
    for reg in REGION_ORDER:
        bp = best_point(rows, reg)
        if bp is not None:
            bx.append(_num(bp["X Residual"]))
            by.append(_num(bp["Y Residual"]))
    return _agg(bx), _agg(by)


def _size(n):
    """Marker size scaled by GCP count in the region."""
    return 40 + min(n, 80) * 3.5


def _line_panel(ax, data, xlabels, xlabel, title, color):
    xs = list(range(3))
    ys = [c["value"] for c in data]
    if all(y is not None for y in ys):
        ax.plot(xs, ys, "-", color=color, lw=1.8, zorder=2)
    for i, c in enumerate(data):
        if c["value"] is None:
            ax.annotate("n=0\n(no data)", (i, 0), ha="center", va="center",
                        fontsize=7, color="0.5")
            continue
        if c["inferred"]:
            ax.scatter([i], [c["value"]], s=95, facecolors="none",
                       edgecolors=color, linewidths=1.6, zorder=3)
            ax.annotate("inferred", (i, c["value"]),
                        textcoords="offset points", xytext=(0, -13),
                        ha="center", fontsize=7, color="0.5")
        else:
            ax.scatter([i], [c["value"]], s=_size(c["n"]), color=color,
                       zorder=3)
            lbl = f"n={c['n']}"
            if c["match"] is not None:
                lbl += f", m={c['match']:.2f}"
            ax.annotate(lbl, (i, c["value"]), textcoords="offset points",
                        xytext=(0, 10), ha="center", fontsize=7, color="0.3")
    ax.axhline(0, color="0.5", lw=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels(xlabels)
    ax.set_xlim(-0.4, 2.4)
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=10)
    ax.grid(True, alpha=0.25)


def plot_file_shifts(name, rows, out_png):
    """6 line panels from each region's BEST point (highest Match):
       row1 = longitudinal ΔX for top/middle/bottom row-strips (x=across-track);
       row2 = latitudinal ΔY for left/center/right column-strips (x=along-track).
       Marker size ~ GCP count; empty region = open marker (inferred)."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), sharey="row")

    for ax, row in zip(axes[0], ROW_LABELS):
        cells = [f"{row} {c}" for c in COL_LABELS]
        data = strip_line(rows, cells, "X Residual")
        _line_panel(ax, data, COL_LABELS, "across-track position",
                    f"{row} strip — longitudinal ΔX (across-track)",
                    "tab:blue")
    axes[0][0].set_ylabel("Longitudinal shift  ΔX (px)")

    for ax, col in zip(axes[1], COL_LABELS):
        cells = [f"{r} {col}" for r in ROW_LABELS]
        data = strip_line(rows, cells, "Y Residual")
        _line_panel(ax, data, ROW_LABELS, "along-track position",
                    f"{col} strip — latitudinal ΔY (along-track)",
                    "tab:green")
    axes[1][0].set_ylabel("Latitudinal shift  ΔY (px)")

    fx, fy = file_shift(rows)
    fig.suptitle(f"Best-point regional shift — {name}    "
                 f"(file ΔX={fx['mean']:+.2f}, ΔY={fy['mean']:+.2f} px; "
                 f"best point = highest Match per region)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def plot_comparison(records, comp_key, title, ylabel, out_png):
    """One comparison plot: x = granule, 8 series (variant by marker),
       y = file-level shift (mean of 9 region best-points) +/- SEM."""
    granules = sorted({r["granule_short"] for r in records})
    gx = {g: i for i, g in enumerate(granules)}
    cmap = plt.get_cmap("tab10")
    gcolor = {g: cmap(i) for i, g in enumerate(granules)}
    vmarker = {"a": "o", "v1": "D"}
    voff = {"a": -0.13, "v1": 0.13}

    fig, ax = plt.subplots(figsize=(10, 6.5))
    for rec in sorted(records, key=lambda r: (r["granule_short"], r["variant"])):
        g, v = rec["granule_short"], rec["variant"]
        x = gx[g] + voff.get(v, 0.0)
        ax.errorbar(x, rec[comp_key]["mean"], yerr=rec[comp_key]["sem"],
                    fmt=vmarker.get(v, "o"), ms=11, capsize=5,
                    color=gcolor[g], mec="0.2", mew=0.8,
                    label=f"{g}_{v}")
    ax.axhline(0, color="0.5", lw=0.9)
    ax.set_xticks(range(len(granules)))
    ax.set_xticklabels(granules)
    ax.set_xlim(-0.6, len(granules) - 0.4)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("granule")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.grid(True, alpha=0.25, axis="y")
    ax.legend(fontsize=9, ncol=2, title="file (variant by marker: o=a, D=v1)",
              loc="best")
    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def granule_short(granule):
    """'mtb_15feb2026_0347' -> 'mtb_15feb'."""
    parts = granule.split("_")
    return f"{parts[0]}_{parts[1][:5]}" if len(parts) >= 2 else granule


def parse_name(fname):
    """'mtb_15feb2026_0347_v1' -> ('mtb_15feb2026_0347', 'v1').
       Variant is 'a' for *_a / *_results_a, else 'v1'."""
    stem = os.path.splitext(os.path.basename(fname))[0]
    stem = re.sub(r"_results_a$", "_a", stem)
    m = re.match(r"(.+?)_(v1|a)$", stem)
    return (m.group(1), m.group(2)) if m else (stem, "v1")


def main():
    for d in (OUT_DIR, PLOT_DIR, SHIFT_DIR):
        os.makedirs(d, exist_ok=True)
    files = sorted(glob.glob(os.path.join(XLSX_DIR, "*.xlsx")))
    if not files:
        raise SystemExit(f"No .xlsx found under {XLSX_DIR}")

    records = []   # per-file whole-image overall shift, for the comparison plots
    print(f"{'file':<26} {'N':>4}  {'ovr_dX':>7} {'ovr_dY':>7}   "
          f"region counts (TL TC TR ML MC MR BL BC BR)")
    print("-" * 92)
    for f in files:
        granule, variant = parse_name(f)
        rows = read_report(f)
        x_edges, y_edges = assign_regions(rows)
        stem = f"{granule}_{variant}"

        write_csv(rows, os.path.join(OUT_DIR, f"{stem}.csv"))
        plot_regions(f"{granule} [{variant}]", rows, x_edges, y_edges,
                     os.path.join(PLOT_DIR, f"{stem}_regions.png"))
        plot_file_shifts(f"{granule} [{variant}]", rows,
                         os.path.join(SHIFT_DIR, f"{stem}_shifts.png"))

        fx, fy = file_shift(rows)
        records.append({"granule_short": granule_short(granule),
                        "variant": variant, "dx": fx, "dy": fy})

        counts = {reg: 0 for reg in REGION_ORDER}
        for row in rows:
            counts[row["Region"]] += 1
        summary = " ".join(f"{counts[r]:2d}" for r in REGION_ORDER)
        print(f"{stem:<26} {len(rows):>4}  {fx['mean']:>+7.2f} "
              f"{fy['mean']:>+7.2f}   {summary}")

    plot_comparison(records, "dx",
                    "Overall longitudinal shift ΔX per file",
                    "Longitudinal shift  ΔX (px)",
                    os.path.join(SHIFT_DIR, "compare_longitudinal_dX.png"))
    plot_comparison(records, "dy",
                    "Overall latitudinal shift ΔY per file",
                    "Latitudinal shift  ΔY (px)",
                    os.path.join(SHIFT_DIR, "compare_latitudinal_dY.png"))

    print("-" * 92)
    print(f"Wrote {len(files)} CSV(s) -> {OUT_DIR}")
    print(f"Wrote {len(files)} region-map PNG(s) -> {PLOT_DIR}")
    print(f"Wrote {len(files)} per-file shift PNG(s) + 2 comparison PNGs "
          f"-> {SHIFT_DIR}")


if __name__ == "__main__":
    main()
