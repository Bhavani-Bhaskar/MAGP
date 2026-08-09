"""
core/arosics/pipeline_arosics.py  --  AROSICS engine (Stage 3 + sign-aware warp)
================================================================================

AROSICS COREG_LOCAL (masked phase correlation + reliability/SSIM/RANSAC
filtering) as the tie-point finder, plus a sign-aware TPS warp (AROSICS'
X_SHIFT_PX sign convention isn't assumed -- warp_and_pick tries both and keeps
whichever scores higher). Stages 0/1/2/4 and the shared utilities live in
core/utils.py. main.py calls these when config.txt has `engines = arosics`.

Requires the extra `arosics` + `geoarray` packages (imported lazily by main.py,
so a custom-only run doesn't need them installed).
"""

import numpy as np
from geoarray import GeoArray
from arosics import COREG_LOCAL

from core.utils import fit_tps_field, apply_field, overall_gncc

GRID_RES = 0.01              # kept for symmetry; main.py sets it from config

# ---- AROSICS local coregistration parameters ----
AROSICS_KW = dict(
    grid_res=64,               # tie-point spacing (px)
    window_size=(128, 128),    # matching window (px)
    max_shift=100,             # max detectable shift (px)
    max_points=6000,
    tieP_filter_level=3,       # SSIM + RANSAC filtering
    min_reliability=30,
    nodata=(0, 0),             # both arrays use 0 for off-swath / no-data
    tieP_random_state=0,
    rs_random_state=0,
    progress=True,
    q=False,
)


# ---------------------------------------------------------------------------
# Stage 3: AROSICS local phase correlation
# ---------------------------------------------------------------------------
def arosics_tiepoints(avhrr_match, modis_arr, geotransform, projection):
    """AROSICS COREG_LOCAL (masked phase correlation) -> (ta, off_px)."""
    ref = GeoArray(modis_arr.astype(np.float32), geotransform, projection)   # reference
    tgt = GeoArray(avhrr_match.astype(np.float32), geotransform, projection)  # target (shifted)
    ref.nodata = 0; tgt.nodata = 0
    CRL = COREG_LOCAL(ref, tgt, **AROSICS_KW)
    CRL.calculate_spatial_shifts()
    tbl = CRL.CoRegPoints_table
    valid = (tbl["OUTLIER"] == False) & tbl["X_SHIFT_PX"].notnull() & tbl["Y_SHIFT_PX"].notnull()
    ta = tbl.loc[valid, ["X_IM", "Y_IM"]].to_numpy(dtype=float)
    off = tbl.loc[valid, ["X_SHIFT_PX", "Y_SHIFT_PX"]].to_numpy(dtype=float)
    print(f"  AROSICS: {len(tbl)} grid points -> {len(ta)} valid tie points")
    return ta, off


# ---------------------------------------------------------------------------
# Stage 4 helper: sign-aware warp (shared fit_tps_field/apply_field from utils)
# ---------------------------------------------------------------------------
def warp_and_pick(avhrr_match, ta, off, W, H, m_st, m_valid):
    """Fit TPS field from (ta, off) and apply it, trying both shift signs and
    keeping whichever gives the higher overall gradient-NCC (handles AROSICS'
    X_SHIFT_PX sign convention without assuming it). Returns (warped_match,
    dxf, dyf, sign) so the SAME field + sign can be reapplied to every other
    band via apply_field_signed()."""
    dxf, dyf = fit_tps_field(ta, off, W, H)
    cand = {"+off": apply_field(avhrr_match, dxf, dyf),
            "-off": apply_field(avhrr_match, -dxf, -dyf)}
    scored = {k: overall_gncc(v, m_st, m_valid) for k, v in cand.items()}
    best = max(scored, key=lambda k: scored[k] if np.isfinite(scored[k]) else -1)
    print(f"  sign check: +off NCC={scored['+off']:.4f}, -off NCC={scored['-off']:.4f} -> using {best}")
    return cand[best], dxf, dyf, best


def apply_field_signed(arr, dxf, dyf, sign):
    """Apply a previously-fit field to another band, using whichever sign
    warp_and_pick determined was correct."""
    if sign == "+off":
        return apply_field(arr, dxf, dyf)
    return apply_field(arr, -dxf, -dyf)
