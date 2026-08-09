"""
core/report.py  --  per-granule tie-point report (PNG plots + PDF).

Generates, from the final tie-point set of a registration run (2 pages, 4 plots):
  Page 1  retrieved tie points overlaid on the input raster -- shown on two
          candidate rasters (orthorectified match band, RGB composite)
  Page 2  across-track residual vs pixel (col), and along-track residual vs line (row)

`registration_error` = leave-one-out TPS residual magnitude per tie point
(utils.loo_residuals). All plots read the tie-point table (the CSV is the source
of truth).

BATCH CONSISTENCY: the color scale and palette are FIXED module constants below,
so every scene in a batch is directly comparable. Do not vary them per scene.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.backends.backend_pdf import PdfPages

# ======================= FIXED BATCH STYLE (do not vary) =====================
CMAP = "RdYlGn_r"          # green (low error) -> yellow -> red (high error)
ERR_VMIN = 0.0             # px
ERR_VMAX = 7.0             # px  (matches the reference Figure 4.3 colorbar)
ERR_LABEL = "Registration Error (pixels)"
MARKER_SIZE = 26
MARKER_EDGE = "0.15"       # thin dark outline so points read on any background
# =============================================================================

_NORM = Normalize(vmin=ERR_VMIN, vmax=ERR_VMAX)


def _stretch(a, p=(2, 98)):
    """Percentile stretch to 0..1 for grayscale display; nodata(0) -> nan."""
    a = np.asarray(a, dtype=np.float32)
    m = a > 0
    if m.sum() < 10:
        return np.zeros_like(a)
    lo, hi = np.percentile(a[m], p)
    out = np.clip((a - lo) / (hi - lo + 1e-9), 0, 1)
    out[~m] = np.nan
    return out


def _rgb(b2, b1, b3=None):
    """False-colour composite R=band2, G=band1, B=band1 (matches rgb_viz.py)."""
    r = _stretch(b2); g = _stretch(b1); b = g
    rgb = np.dstack([np.nan_to_num(r), np.nan_to_num(g), np.nan_to_num(b)])
    return rgb


def _scatter_err(ax, x, y, err, s=MARKER_SIZE):
    return ax.scatter(x, y, c=err, cmap=CMAP, norm=_NORM, s=s,
                      edgecolors=MARKER_EDGE, linewidths=0.3, zorder=3)


# ---------------------------------------------------------------------------
def _fig_overlays(tp, ortho_match, rgb_bands, meta):
    """Page 1: tie points (coloured by error) over each candidate raster."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 7), layout="constrained")
    px, ln, err = tp["pixel"].to_numpy(), tp["line"].to_numpy(), tp["registration_error"].to_numpy()

    axes[0].imshow(_stretch(ortho_match), cmap="gray", origin="upper")
    _scatter_err(axes[0], px, ln, err)
    axes[0].set_title("Orthorectified match band (band 2)", fontsize=10)

    if rgb_bands is not None:
        axes[1].imshow(_rgb(*rgb_bands), origin="upper")
    _scatter_err(axes[1], px, ln, err)
    axes[1].set_title("RGB composite (R=b2, G=b1, B=b1)", fontsize=10)

    for ax in axes:
        ax.set_xlabel("Pixel (Across-track)"); ax.set_ylabel("Line (Along-track)")
    sm = ScalarMappable(norm=_NORM, cmap=CMAP); sm.set_array([])
    fig.colorbar(sm, ax=axes, fraction=0.04, pad=0.02, label=ERR_LABEL)
    fig.suptitle(f"{meta}\nRetrieved final tie points on input raster",
                 fontsize=13, fontweight="bold")
    return fig


def _fig_error_profiles(tp, meta):
    """Plot 2: across-track residual vs pixel, along-track residual vs line."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), layout="constrained")
    err = tp["registration_error"].to_numpy()

    sc0 = _scatter_err(axes[0], tp["pixel"].to_numpy(),
                       tp["across_track_error"].to_numpy(), err)
    axes[0].axhline(0, color="0.5", lw=0.8)
    axes[0].set_xlabel("Pixel (Across-track)")
    axes[0].set_ylabel("Across-track error (pixels)")
    axes[0].set_title("Across-track error vs pixel number", fontsize=11)
    axes[0].grid(True, alpha=0.3)

    _scatter_err(axes[1], tp["line"].to_numpy(),
                 tp["along_track_error"].to_numpy(), err)
    axes[1].axhline(0, color="0.5", lw=0.8)
    axes[1].set_xlabel("Line (Along-track)")
    axes[1].set_ylabel("Along-track error (pixels)")
    axes[1].set_title("Along-track error vs line number", fontsize=11)
    axes[1].grid(True, alpha=0.3)

    fig.colorbar(sc0, ax=axes, fraction=0.025, pad=0.02, label=ERR_LABEL)
    fig.suptitle(f"{meta}\nRegistration error profiles", fontsize=13, fontweight="bold")
    return fig


# ---------------------------------------------------------------------------
def build_report(tp, out_pdf, meta, ortho_match, rgb_bands=None,
                 cloud_pct=None, cloud_flag=False, also_png_dir=None):
    """Write the 2-page / 4-plot PDF report. `tp` is the tie-point DataFrame
    (same columns as the CSV). `meta` is a one-line scene label; if `cloud_pct`
    is given it (and a HIGH-CLOUD flag) are appended to the header. Optionally
    also dump each plot as a PNG into `also_png_dir`."""
    header = meta
    if cloud_pct is not None:
        flag = "   ⚠ HIGH CLOUD" if cloud_flag else ""
        header = f"{meta}   |   Cloud {cloud_pct:.1f}%{flag}"

    figs = {
        "tiepoints_overlay": _fig_overlays(tp, ortho_match, rgb_bands, header),
        "error_profiles": _fig_error_profiles(tp, header),
    }
    with PdfPages(out_pdf) as pdf:
        for name in ("tiepoints_overlay", "error_profiles"):
            pdf.savefig(figs[name], dpi=150)
    if also_png_dir:
        import os
        for name, fig in figs.items():
            fig.savefig(os.path.join(also_png_dir, f"{name}.png"), dpi=150,
                        bbox_inches="tight")
    for fig in figs.values():
        plt.close(fig)
    return out_pdf
