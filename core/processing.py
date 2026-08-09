"""
core/processing.py  --  AVHRR cloud + snow detection on the orthorectified grid.

Only cloud and snow are detected (fire / water / sun-glint were removed -- the
pipeline just needs to keep clear + snow pixels usable for matching and exclude
cloud). Snow is detected FIRST and kept OUT of the cloud mask, because snow and
cloud look alike to a naive brightness rule; separating them is the whole point.

Input: a `data` dict of the orthorectified bands on the common registration grid
(built by main.ortho_data_dict):
    data = {"band1".."band5": 2D float arrays (physical units, 0 = nodata),
            "lat", "lon": 2D arrays, "valid": bool, "is_land": bool}

All thresholds come from config.txt ([snow] and [cloud]); bands are in physical
units -- Ch1-3 reflectance (%), Ch4/Ch5 brightness temperature (K).

The registration pipeline excludes only the returned `cloud` mask from matching.
"""

import numpy as np
from scipy import ndimage


# ---------------------------------------------------------------------------
def calculate_indices(b1, b2, b3):
    """NDVI, NDSI, NDWI from the visible/NIR/SWIR channels."""
    ndvi = (b2 - b1) / (b2 + b1 + 1e-6)
    ndwi = (b1 - b2) / (b2 + b1 + 1e-6)
    ndsi = (b1 - b3) / (b1 + b3 + 1e-6)
    return ndvi, ndsi, ndwi


# ---------------------------------------------------------------------------
def snow_mask(data, cfg):
    """Snow: bright, not vegetated, cold, high-NDSI land pixels (config-driven)."""
    b1, b3, b4 = data["band1"], data["band3"], data["band4"]
    lat, valid = data["lat"], data["valid"]
    is_land = data["is_land"] if cfg["land_only"] else np.ones_like(valid)
    ndvi, ndsi, _ = calculate_indices(b1, data["band2"], b3)
    with np.errstate(invalid="ignore"):
        snow = (
            valid
            & is_land
            & (ndsi > cfg["ndsi_min"])
            & (ndvi < cfg["ndvi_max"])
            & (b4 < cfg["band4_max"])
            & (b1 > cfg["band1_min"])
            & (lat > cfg["lat_min"])
        )
    return np.asarray(snow, dtype=bool)


def cloud_mask(data, snow, cfg):
    """Cloud: bright multi-band + small split-window (|Ch4-Ch5|) + cold top,
    with snow subtracted so it is never counted as cloud, then a morphological
    closing to fill pinholes. Config-driven."""
    b1, b2, b3 = data["band1"], data["band2"], data["band3"]
    b4, b5 = data["band4"], data["band5"]
    valid = data["valid"]
    bandsum = b1 + b2 + b3
    btd = np.abs(b4 - b5)
    with np.errstate(invalid="ignore"):
        raw_cloud = (
            valid
            & (b1 > cfg["band1_min"])
            & (bandsum > cfg["bandsum_min"])
            & (btd < cfg["btd_max"])
            & (b4 < cfg["band4_max"])
            & (~snow)
        )
    cloud = ndimage.binary_closing(raw_cloud, iterations=cfg["closing_iters"])
    return np.asarray(cloud, dtype=bool)


# ---------------------------------------------------------------------------
def build_classification(valid, cloud, snow):
    """0=Clear, 1=Cloud, 2=Snow, 5=NoData -- for the report panels."""
    cls = np.full(valid.shape, 5, dtype=np.uint8)   # 5 = NoData (background)
    cls[valid] = 0
    cls[snow] = 2
    cls[cloud] = 1                                    # cloud wins over snow
    return cls


# ---------------------------------------------------------------------------
def compute_masks(data, cfg):
    """Detect snow (first) then cloud (snow excluded). Returns
    (cloud_mask, snow_mask, classification). `cfg` is the full config dict;
    thresholds are read from cfg['snow'] and cfg['cloud']."""
    snow = snow_mask(data, cfg["snow"])
    cloud = cloud_mask(data, snow, cfg["cloud"])
    cls = build_classification(data["valid"], cloud, snow)
    return cloud, snow, cls
