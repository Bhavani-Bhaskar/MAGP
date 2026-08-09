"""
core/utils.py  --  shared stages + utilities for the MAGP registration pipeline
================================================================================

Everything both engines (custom, arosics) share lives here, so the engine files
only hold their own Stage-3 tie-point method. main.py drives these functions and
overrides the module tunables below from config.txt (e.g. `utils.GRID_RES = ...`
and the `utils.H5_*` layout attributes).

  Stage 0  h5_to_granule_with_gcps  -- RAW HDF5 granule -> GeoTIFF with GCPs
  Stage 1  build_geolocation_arrays -- GCP grid -> full-res per-pixel lon/lat
  Stage 2  orthorectify_band + compute_common_grid -- warp onto the MODIS grid
  Stage 4  fit_tps_field + apply_field -- fit a TPS shift field and apply it
  utils    gradient_structure, loo_errors, build_confidence_band, write_geotiff
  metrics  overall_gncc, gncc_tiles
"""

import os
import numpy as np
import cv2
import h5py
from scipy.ndimage import gaussian_filter, sobel as ndi_sobel
from scipy.interpolate import RectBivariateSpline, RBFInterpolator
from scipy.spatial import cKDTree
from osgeo import gdal, osr

gdal.UseExceptions()

# ===================== MODULE DEFAULTS (overridden from config) =============
# The RAW AVHRR HDF5/H5 granule carries a full per-pixel lon/lat geolocation
# array (/Geolocation/Longitude, /Geolocation/Latitude) but NO embedded GCPs, so
# Stage 1 cannot run on it directly. h5_to_granule_with_gcps() converts it to a
# multi-band GeoTIFF with a REGULAR grid of embedded GCPs sampled from those
# geolocation arrays; the rest of the pipeline consumes that GCP-bearing granule.

# HDF5 dataset layout (AAPP AVHRR LAC product).
H5_IMAGE_PATHS = [f"/Data/image_{i}" for i in range(1, 6)]  # 5 bands, int16 DN
H5_LON_PATH = "/Geolocation/Longitude"                       # int32, scale below
H5_LAT_PATH = "/Geolocation/Latitude"
H5_LONLAT_SCALE = 1e-4      # int -> degrees (FillValue -999999 marks bad nodes)
H5_LONLAT_FILL = -999999
H5_IMAGE_SCALE = 0.01       # int DN -> physical (% reflectivity / K brightness T)
# GCP grid: sample the full-res geolocation every N lines/pixels. A regular,
# complete lattice is required by build_geolocation_arrays' spline fit.
GCP_LINE_STEP = 96
GCP_PIXEL_STEP = 64

GRID_RES = 0.01              # common grid resolution (deg/px), matches MODIS 1km

# Human-readable names for each band index, used only for output filenames.
# ch1 (visible), ch2 (NIR), ch3a (SWIR), ch4 (thermal), ch5 (thermal).
BAND_NAMES = {1: "b1", 2: "b2", 3: "b3a", 4: "b4", 5: "b5"}
# =============================================================================


# ---------------------------------------------------------------------------
# Stage 0: HDF5 granule -> multi-band GeoTIFF with embedded GCPs
# ---------------------------------------------------------------------------
def h5_to_granule_with_gcps(h5_path, out_tif, line_step=None, pixel_step=None):
    """Read the raw AVHRR bands + full-resolution lon/lat geolocation from the
    HDF5 granule and write a multi-band GeoTIFF whose bands are the (scaled)
    AVHRR channels and that carries a REGULAR grid of embedded GCPs sampled from
    the geolocation arrays. This is what makes the granule usable by Stage 1's
    GCP->geolocation-array path (the H5 itself has no GCPs)."""
    line_step = GCP_LINE_STEP if line_step is None else line_step
    pixel_step = GCP_PIXEL_STEP if pixel_step is None else pixel_step
    with h5py.File(h5_path, "r") as f:
        bands = [f[p][:] for p in H5_IMAGE_PATHS]
        lon = f[H5_LON_PATH][:].astype("float64")
        lat = f[H5_LAT_PATH][:].astype("float64")

    H, W = bands[0].shape
    n_bands = len(bands)

    # geolocation -> degrees; guard against fill nodes (none expected here).
    bad = (lon == H5_LONLAT_FILL) | (lat == H5_LONLAT_FILL)
    lon *= H5_LONLAT_SCALE
    lat *= H5_LONLAT_SCALE
    if bad.any():
        raise RuntimeError(f"{h5_path}: geolocation arrays contain fill nodes; "
                           "GCP sampling would embed invalid ground points.")

    drv = gdal.GetDriverByName("GTiff")
    out = drv.Create(out_tif, W, H, n_bands, gdal.GDT_Float32,
                     options=["COMPRESS=LZW", "BIGTIFF=IF_SAFER"])
    for b in range(n_bands):
        arr = bands[b].astype("float32") * H5_IMAGE_SCALE
        rb = out.GetRasterBand(b + 1)
        rb.WriteArray(arr)
        rb.SetNoDataValue(0)
        rb.SetDescription(f"AVHRR {BAND_NAMES.get(b + 1, f'b{b + 1}')} (scaled DN)")

    # Regular GCP lattice (always include the last row/col so the spline domain
    # in build_geolocation_arrays spans the full sensor array).
    lines = sorted(set(list(range(0, H, line_step)) + [H - 1]))
    pixels = sorted(set(list(range(0, W, pixel_step)) + [W - 1]))
    gcps = []
    for l in lines:
        for p in pixels:
            gcps.append(gdal.GCP(float(lon[l, p]), float(lat[l, p]), 0.0,
                                 float(p), float(l)))

    srs = osr.SpatialReference()
    srs.ImportFromEPSG(4326)
    out.SetGCPs(gcps, srs.ExportToWkt())
    out.FlushCache()
    out = None
    print(f"Stage 0: wrote granule {out_tif}  "
          f"({W}x{H}, {n_bands} bands, {len(lines)}x{len(pixels)}={len(gcps)} GCPs)")
    return out_tif


# ---------------------------------------------------------------------------
# Stage 1: build a full-resolution geolocation array from the embedded GCPs
# ---------------------------------------------------------------------------
def build_geolocation_arrays(raw_tif, out_dir):
    """Read the embedded GCP grid from the raw granule and interpolate it to a
    full-resolution per-pixel (lon, lat) array. Returns paths to the two
    single-band GeoTIFFs GDAL needs for geolocation-array warping, plus the
    native (width, height) of the sensor array."""
    ds = gdal.Open(raw_tif)
    gcps = ds.GetGCPs()
    if not gcps:
        raise RuntimeError(
            f"{raw_tif} has no embedded GCPs -- this must be the RAW granule "
            f"file (before any '_geo' processing), not a re-navigated copy."
        )

    px = np.array([g.GCPPixel for g in gcps])
    ln = np.array([g.GCPLine for g in gcps])
    lon = np.array([g.GCPX for g in gcps])
    lat = np.array([g.GCPY for g in gcps])

    uniq_px = np.unique(px)
    uniq_ln = np.unique(ln)
    print(f"GCP grid: {len(uniq_ln)} x {len(uniq_px)} = {len(gcps)} points")

    # reshape the (assumed-regular) GCP grid into 2D lon/lat arrays
    lon_grid = np.full((len(uniq_ln), len(uniq_px)), np.nan)
    lat_grid = np.full((len(uniq_ln), len(uniq_px)), np.nan)
    px_idx = {v: i for i, v in enumerate(uniq_px)}
    ln_idx = {v: i for i, v in enumerate(uniq_ln)}
    for i in range(len(px)):
        r, c = ln_idx[ln[i]], px_idx[px[i]]
        lon_grid[r, c] = lon[i]
        lat_grid[r, c] = lat[i]
    if np.isnan(lon_grid).any():
        raise RuntimeError("GCP grid has gaps -- it isn't a complete regular grid; "
                            "adjust build_geolocation_arrays to handle missing nodes.")

    W_native, H_native = ds.RasterXSize, ds.RasterYSize

    spl_lon = RectBivariateSpline(uniq_ln, uniq_px, lon_grid, kx=3, ky=3)
    spl_lat = RectBivariateSpline(uniq_ln, uniq_px, lat_grid, kx=3, ky=3)
    lines_full = np.clip(np.arange(H_native), uniq_ln.min(), uniq_ln.max())
    pixels_full = np.clip(np.arange(W_native), uniq_px.min(), uniq_px.max())
    lon_full = spl_lon(lines_full, pixels_full)
    lat_full = spl_lat(lines_full, pixels_full)

    lon_path = os.path.join(out_dir, "geoloc_lon.tif")
    lat_path = os.path.join(out_dir, "geoloc_lat.tif")
    drv = gdal.GetDriverByName("GTiff")
    for path, arr in [(lon_path, lon_full), (lat_path, lat_full)]:
        out = drv.Create(path, W_native, H_native, 1, gdal.GDT_Float64)
        out.GetRasterBand(1).WriteArray(arr.astype("float64"))
        out.FlushCache()
        out = None

    return lon_path, lat_path, (W_native, H_native)


# ---------------------------------------------------------------------------
# Stage 2: orthorectify one band using the geolocation array
# ---------------------------------------------------------------------------
_GEOLOC_SRS = ('GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,'
               '298.257223563]],PRIMEM["Greenwich",0],'
               'UNIT["degree",0.0174532925199433]]')


def orthorectify_band(raw_tif, band_index, lon_path, lat_path, out_dir,
                       grid_bounds, grid_res):
    """Warp a single band from the raw granule onto the common grid using
    GDAL's GEOLOC_ARRAY method (true physical geolocation, not image matching)."""
    left, top, W, H = grid_bounds
    ds = gdal.Open(raw_tif)
    band_ds = gdal.Translate(
        os.path.join(out_dir, f"_raw_band{band_index}.tif"), ds,
        format="GTiff", bandList=[band_index],
    )
    band_ds = None

    vrt_path = os.path.join(out_dir, f"_band{band_index}_geoloc.vrt")
    gdal.Translate(vrt_path, os.path.join(out_dir, f"_raw_band{band_index}.tif"), format="VRT")
    with open(vrt_path) as f:
        content = f.read()
    geoloc_block = (
        '  <Metadata domain="GEOLOCATION">\n'
        f'    <MDI key="X_DATASET">{lon_path}</MDI>\n'
        '    <MDI key="X_BAND">1</MDI>\n'
        f'    <MDI key="Y_DATASET">{lat_path}</MDI>\n'
        '    <MDI key="Y_BAND">1</MDI>\n'
        '    <MDI key="PIXEL_OFFSET">0</MDI><MDI key="LINE_OFFSET">0</MDI>\n'
        '    <MDI key="PIXEL_STEP">1</MDI><MDI key="LINE_STEP">1</MDI>\n'
        f'    <MDI key="SRS">{_GEOLOC_SRS}</MDI>\n'
        "  </Metadata>\n"
    )
    content = content.replace("</VRTDataset>", geoloc_block + "</VRTDataset>")
    with open(vrt_path, "w") as f:
        f.write(content)

    warp_opts = gdal.WarpOptions(
        format="MEM",
        outputBounds=(left, top - H * grid_res, left + W * grid_res, top),
        xRes=grid_res, yRes=grid_res, dstSRS="EPSG:4326", resampleAlg="bilinear",
        transformerOptions=["SRC_METHOD=GEOLOC_ARRAY"], dstNodata=0,
    )
    warped_ds = gdal.Warp("", vrt_path, options=warp_opts)
    return warped_ds.GetRasterBand(1).ReadAsArray().astype("float32")


def compute_common_grid(modis_tif, raw_bounds_lonlat, grid_res):
    """Snap the AVHRR footprint onto the MODIS pixel grid's phase, matching
    the convention used throughout this project (origin on MODIS's own grid,
    not an arbitrary round number)."""
    modis_ds = gdal.Open(modis_tif)
    mgt = modis_ds.GetGeoTransform()
    lon_min, lon_max, lat_min, lat_max = raw_bounds_lonlat

    def snap(v, origin, res, mode):
        n = (v - origin) / res
        return origin + (np.floor(n) if mode == "floor" else np.ceil(n)) * res

    left = snap(lon_min, mgt[0], grid_res, "floor")
    top = snap(lat_max, mgt[3], grid_res, "ceil")
    right = snap(lon_max, mgt[0], grid_res, "ceil")
    bottom = snap(lat_min, mgt[3], grid_res, "floor")
    W = int(round((right - left) / grid_res))
    H = int(round((top - bottom) / grid_res))
    return left, top, W, H


# ---------------------------------------------------------------------------
# Shared image utility
# ---------------------------------------------------------------------------
def gradient_structure(arr, valid, gauss=1.5):
    """Edge/gradient-magnitude image (Sobel of a smoothed band). Intensity
    robust, so it is the common currency for both matching and scoring."""
    f = arr.astype(np.float32).copy()
    f[~valid] = np.nanmedian(arr[valid]) if valid.any() else 0
    f = gaussian_filter(f, gauss)
    return np.hypot(ndi_sobel(f, 0), ndi_sobel(f, 1))


# ---------------------------------------------------------------------------
# Stage 4: fit + apply the correction field
# ---------------------------------------------------------------------------
def fit_tps_field(ta, off, W, H, smoothing=10.0, grid_step=40, clip_margin=15):
    rbf_dx = RBFInterpolator(ta, off[:, 0], kernel="thin_plate_spline", smoothing=smoothing)
    rbf_dy = RBFInterpolator(ta, off[:, 1], kernel="thin_plate_spline", smoothing=smoothing)
    gx = np.linspace(0, W - 1, W // grid_step + 2)
    gy = np.linspace(0, H - 1, H // grid_step + 2)
    GX, GY = np.meshgrid(gx, gy)
    grid_pts = np.stack([GX.ravel(), GY.ravel()], axis=1)
    dx_grid = rbf_dx(grid_pts).reshape(GX.shape).astype(np.float32)
    dy_grid = rbf_dy(grid_pts).reshape(GX.shape).astype(np.float32)
    dx_grid = np.clip(dx_grid, off[:, 0].min() - clip_margin, off[:, 0].max() + clip_margin)
    dy_grid = np.clip(dy_grid, off[:, 1].min() - clip_margin, off[:, 1].max() + clip_margin)
    dxf = cv2.resize(dx_grid, (W, H), interpolation=cv2.INTER_LINEAR)
    dyf = cv2.resize(dy_grid, (W, H), interpolation=cv2.INTER_LINEAR)
    return dxf, dyf


def apply_field(arr, dxf, dyf):
    """cv2.remap performs INVERSE mapping (samples input at src_x/src_y for
    each output pixel) -- the correct sign here is `xs - dxf`, NOT `xs + dxf`.
    (A real bug in an earlier version of this pipeline had this backwards;
    confirmed by direct ground-truth pixel-value comparison.)"""
    H, W = arr.shape
    xs, ys = np.meshgrid(np.arange(W), np.arange(H))
    src_x = (xs - dxf).astype(np.float32)
    src_y = (ys - dyf).astype(np.float32)
    return cv2.remap(arr, src_x, src_y, interpolation=cv2.INTER_LINEAR, borderValue=0)


def loo_errors(ta, off, smoothing=10.0):
    """Leave-one-out TPS prediction error per tie point (px). Used by the custom
    engine's outlier pruning and by main.py for a final RMSE metric."""
    n = len(ta)
    errs = np.zeros(n)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        rx = RBFInterpolator(ta[mask], off[mask, 0], kernel="thin_plate_spline", smoothing=smoothing)
        ry = RBFInterpolator(ta[mask], off[mask, 1], kernel="thin_plate_spline", smoothing=smoothing)
        px, py = rx(ta[i:i + 1])[0], ry(ta[i:i + 1])[0]
        errs[i] = np.hypot(px - off[i, 0], py - off[i, 1])
    return errs


def loo_residuals(ta, off, smoothing=10.0):
    """Leave-one-out SIGNED residuals per tie point: for each point, fit the TPS
    field on all the OTHERS and compare its prediction to the measured offset.
    Returns (res, err): res is N x 2 (across-track dx, along-track dy) residuals
    in px, err is the per-point magnitude (== loo_errors). This is the per-tie-
    point 'registration error' reported in the tie-point CSV / heat-map."""
    n = len(ta)
    res = np.zeros((n, 2))
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        rx = RBFInterpolator(ta[mask], off[mask, 0], kernel="thin_plate_spline", smoothing=smoothing)
        ry = RBFInterpolator(ta[mask], off[mask, 1], kernel="thin_plate_spline", smoothing=smoothing)
        px, py = rx(ta[i:i + 1])[0], ry(ta[i:i + 1])[0]
        res[i, 0] = off[i, 0] - px      # across-track residual
        res[i, 1] = off[i, 1] - py      # along-track residual
    err = np.hypot(res[:, 0], res[:, 1])
    return res, err


def build_confidence_band(ta, W, H, well_supported_px=250, flagged_boxes=None,
                           grid_bounds=None, grid_res=None):
    """3 = within `well_supported_px` of a fine-tune point (sub-pixel accurate)
       2 = physically geolocated baseline (good, but not locally fine-tuned)
       1 = explicitly flagged as unreliable (pass flagged_boxes as a list of
           (lon0, lon1, lat0, lat1) tuples for any region you've separately
           determined has too little/contradictory signal to trust)"""
    tree = cKDTree(ta)
    yy, xx = np.mgrid[0:H:20, 0:W:20]
    pts = np.stack([xx.ravel(), yy.ravel()], axis=1)
    dist, _ = tree.query(pts)
    dist_grid = dist.reshape(xx.shape)
    dist_full = cv2.resize(dist_grid.astype("float32"), (W, H), interpolation=cv2.INTER_LINEAR)

    conf = np.full((H, W), 2, dtype="float32")
    conf[dist_full <= well_supported_px] = 3

    if flagged_boxes and grid_bounds and grid_res:
        left, top = grid_bounds
        for lon0, lon1, lat0, lat1 in flagged_boxes:
            r0 = int((top - lat1) / grid_res); r1 = int((top - lat0) / grid_res)
            c0 = int((lon0 - left) / grid_res); c1 = int((lon1 - left) / grid_res)
            conf[max(r0, 0):r1, max(c0, 0):c1] = 1
    return conf


# ---------------------------------------------------------------------------
# Quality metrics
# ---------------------------------------------------------------------------
def overall_gncc(a, m_st, m_valid):
    """Overall gradient-NCC of image `a` vs MODIS (edge-based, intensity-robust)."""
    ga = gradient_structure(a, a > 0)
    v = (a > 0) & m_valid
    x = ga[v]; y = m_st[v]
    if x.size < 50:
        return np.nan
    x = x - x.mean(); y = y - y.mean(); d = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / d) if d else np.nan


def gncc_tiles(a, m_st, m_valid, H, W):
    """Per-3x3-tile gradient-NCC of image `a` vs MODIS."""
    ga = gradient_structure(a, a > 0)
    v = (a > 0) & m_valid
    rr = np.linspace(0, H, 4).astype(int); cc = np.linspace(0, W, 4).astype(int)
    out = np.full((3, 3), np.nan)
    for i in range(3):
        for j in range(3):
            vv = v[rr[i]:rr[i+1], cc[j]:cc[j+1]]
            x = ga[rr[i]:rr[i+1], cc[j]:cc[j+1]][vv]; y = m_st[rr[i]:rr[i+1], cc[j]:cc[j+1]][vv]
            if x.size < 50:
                continue
            x = x - x.mean(); y = y - y.mean(); d = np.sqrt((x * x).sum() * (y * y).sum())
            out[i, j] = (x * y).sum() / d if d else np.nan
    return out


def write_geotiff(arr, left, top, W, H, projection, path, band_desc="AVHRR band, registered"):
    drv = gdal.GetDriverByName("GTiff")
    out = drv.Create(path, W, H, 1, gdal.GDT_Float32, options=["COMPRESS=LZW"])
    out.SetGeoTransform((left, GRID_RES, 0, top, 0, -GRID_RES))
    out.SetProjection(projection)
    b = out.GetRasterBand(1)
    b.WriteArray(arr); b.SetNoDataValue(0); b.SetDescription(band_desc)
    out.FlushCache(); out = None
