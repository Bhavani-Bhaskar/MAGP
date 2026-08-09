"""
core/custom/pipeline_custom.py  --  CUSTOM engine (Stage 3 only)
================================================================

The custom gradient-structure NCC seed-and-grow tie-point finder. This is the
only engine-specific part; Stages 0/1/2/4 and all shared utilities live in
core/utils.py, and the cloud/snow masking in core/processing.py. main.py calls
custom_tiepoints() when config.txt has `engines = custom`.

  seed pass   -> moderate-search NCC tile matching, scene-wide
  grow pass   -> predict + small locked search to reach the swath edges
  corroborate -> keep only tie points neighbours agree with
  LOO prune   -> iteratively drop the worst leave-one-out outlier
"""

import numpy as np
import cv2
from scipy.spatial import cKDTree

from core.utils import loo_errors


# ---------------------------------------------------------------------------
def _dist_ok(res, maxloc, maxval, peak_ratio, suppress=20):
    """Peak distinctiveness: reject if a second, well-separated peak is nearly as
    strong (an ambiguous/repeated-texture match -- the main false-match mode)."""
    r2 = res.copy()
    y0, x0 = max(maxloc[1] - suppress, 0), max(maxloc[0] - suppress, 0)
    r2[y0:maxloc[1] + suppress, x0:maxloc[0] + suppress] = -1
    _, second, _, _ = cv2.minMaxLoc(r2)
    return second <= peak_ratio * maxval


def dense_finetune_match(a_st, m_st, a_valid, m_valid,
                          tile=120, step=60, search=100, score_thresh=0.40,
                          valid_frac_min=0.85, texture_std_min=3.0, peak_ratio=0.9):
    """SEED pass: NCC tile matching with a moderately large search so it can find
    the bulk residual (incl. tens of px of bow-tie), scene-wide. Distinctiveness +
    downstream corroboration guard against false matches. Takes pre-computed
    gradient-structure images so the grow pass can reuse them."""
    H, W = a_st.shape
    half = tile // 2
    results = []
    for r in range(search + tile, H - search - tile, step):
        for c in range(search + tile, W - search - tile, step):
            av = a_valid[r:r + tile, c:c + tile]
            if av.mean() < valid_frac_min:
                continue
            t = a_st[r:r + tile, c:c + tile]
            if t.std() < texture_std_min:
                continue
            sr0, sr1 = r - search, r + tile + search
            sc0, sc1 = c - search, c + tile + search
            if m_valid[sr0:sr1, sc0:sc1].mean() < valid_frac_min:
                continue
            res = cv2.matchTemplate(m_st[sr0:sr1, sc0:sc1].astype("float32"),
                                     t.astype("float32"), cv2.TM_CCOEFF_NORMED)
            _, maxval, _, maxloc = cv2.minMaxLoc(res)
            if maxval < score_thresh:
                continue
            if abs(maxloc[0] - search) >= search - 4 or abs(maxloc[1] - search) >= search - 4:
                continue                                  # match at search boundary -> unreliable
            if not _dist_ok(res, maxloc, maxval, peak_ratio):
                continue
            dx, dy = maxloc[0] - search, maxloc[1] - search
            results.append((c + half, r + half, dx, dy, maxval))
    return np.array(results)


def _fit_shift_model(ta, off, order=2):
    """Low-order polynomial dx,dy = f(col,row). Smoothly EXTRAPOLATES the residual
    toward the swath edges (unlike TPS), so a small search locked around the
    prediction can reach large edge shifts that a blind search can't."""
    def design(col, row):
        return np.column_stack([(col ** i) * (row ** j)
                                for i in range(order + 1) for j in range(order + 1 - i)])
    A = design(ta[:, 0].astype(float), ta[:, 1].astype(float))
    cx = np.linalg.lstsq(A, off[:, 0], rcond=None)[0]
    cy = np.linalg.lstsq(A, off[:, 1], rcond=None)[0]

    def predict(col, row):
        Ap = design(np.asarray(col, float), np.asarray(row, float))
        return Ap @ cx, Ap @ cy
    return predict


def grow_match(seed_ta, seed_off, a_st, m_st, a_valid, m_valid,
               tile=120, step=48, pred_tol=32, score_thresh=0.32,
               valid_frac_min=0.80, texture_std_min=3.0, accept_px=26, iters=4):
    """Seed-and-grow to REACH THE SWATH EDGES. Each iteration: fit a smooth model
    from the current points, sweep a dense grid (right up to `half` px of the edge,
    NOT skipping a big border), predict the shift per tile, and matchTemplate in a
    SMALL window locked around the prediction. This finds ~150 px edge shifts with
    a small, robust search, and only accepts matches that land near the prediction."""
    H, W = a_st.shape
    half = tile // 2
    ta = list(map(tuple, seed_ta)); off = list(map(tuple, seed_off))
    for it in range(iters):
        predict = _fit_shift_model(np.array(ta), np.array(off), order=2)
        existing = np.array(ta)
        added = 0
        for r in range(half, H - half, step):
            for c in range(half, W - half, step):
                if len(existing) and np.min(np.hypot(existing[:, 0] - c, existing[:, 1] - r)) < step * 0.7:
                    continue
                r0, c0 = r - half, c - half
                if a_valid[r0:r0 + tile, c0:c0 + tile].mean() < valid_frac_min:
                    continue
                t = a_st[r0:r0 + tile, c0:c0 + tile]
                if t.std() < texture_std_min:
                    continue
                pdx, pdy = predict([c], [r]); pdx, pdy = float(pdx[0]), float(pdy[0])
                sr0 = r0 + int(round(pdy)) - pred_tol
                sc0 = c0 + int(round(pdx)) - pred_tol
                sr1, sc1 = sr0 + tile + 2 * pred_tol, sc0 + tile + 2 * pred_tol
                if sr0 < 0 or sc0 < 0 or sr1 > H or sc1 > W:
                    continue
                if m_valid[sr0:sr1, sc0:sc1].mean() < valid_frac_min:
                    continue
                res = cv2.matchTemplate(m_st[sr0:sr1, sc0:sc1].astype("float32"),
                                         t.astype("float32"), cv2.TM_CCOEFF_NORMED)
                _, maxval, _, maxloc = cv2.minMaxLoc(res)
                if maxval < score_thresh:
                    continue
                dx = (sc0 + maxloc[0]) - c0
                dy = (sr0 + maxloc[1]) - r0
                if np.hypot(dx - pdx, dy - pdy) > accept_px:   # must land near the prediction
                    continue
                ta.append((c, r)); off.append((dx, dy)); existing = np.array(ta); added += 1
        print(f"    grow iter {it + 1}: +{added} points (total {len(ta)})")
        if added == 0:
            break
    return np.array(ta), np.array(off)


def corroboration_filter(ta, off, radius=200, tol=10, min_agree=2):
    """Keep a candidate tie point only if at least `min_agree` other nearby
    candidates (within `radius` px) agree with its offset within `tol` px.
    This replaces manual 'does this look right' checking."""
    n = len(ta)
    tree = cKDTree(ta)
    keep = np.zeros(n, dtype=bool)
    for i in range(n):
        idx = [j for j in tree.query_ball_point(ta[i], radius) if j != i]
        if not idx:
            continue
        nb_off = off[idx]
        agree = np.hypot(nb_off[:, 0] - off[i, 0], nb_off[:, 1] - off[i, 1]) < tol
        if agree.sum() >= min_agree:
            keep[i] = True
    return ta[keep], off[keep]


def iterative_loo_prune(ta, off, cutoff_px=12.0, max_iter=200, min_points=30):
    """Repeatedly drop the single worst-LOO-error point until the worst
    remaining error is under `cutoff_px`. Replaces manual outlier removal."""
    ta, off = ta.copy(), off.copy()
    for _ in range(max_iter):
        if len(ta) < min_points:
            break
        errs = loo_errors(ta, off)
        worst = np.argmax(errs)
        if errs[worst] <= cutoff_px:
            break
        ta = np.delete(ta, worst, axis=0)
        off = np.delete(off, worst, axis=0)
    return ta, off


def custom_tiepoints(avhrr_match, cloud_mask, m_valid, a_st, m_st):
    """Seed -> grow -> corroborate -> LOO prune -> (ta, off).
    `a_st`/`m_st` are pre-computed gradient-structure images (utils.gradient_structure);
    `cloud_mask` pixels are excluded from the AVHRR side."""
    a_valid = (avhrr_match > 0) & (~cloud_mask if cloud_mask is not None else True)
    matches = dense_finetune_match(a_st, m_st, a_valid, m_valid)
    print(f"  seed: {len(matches)} raw candidates")
    ta, off = matches[:, :2], matches[:, 2:4]
    ta, off = corroboration_filter(ta, off)
    print(f"  seed: {len(ta)} survive corroboration")
    if len(ta) >= 6:
        ta, off = grow_match(ta, off, a_st, m_st, a_valid, m_valid)
        ta, off = corroboration_filter(ta, off)
        print(f"  after grow + corroboration: {len(ta)} points")
    ta, off = iterative_loo_prune(ta, off)
    errs = loo_errors(ta, off)
    print(f"  FINAL: {len(ta)} tie points, LOO RMSE={np.sqrt(np.mean(errs**2)):.2f}px "
          f"median={np.median(errs):.2f}px  (measured on surviving points only)")
    return ta, off
