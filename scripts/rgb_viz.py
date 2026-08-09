"""
rgb_viz.py  --  Visualize an RGB composite from raster bands.

Mapping requested:
    R = band 2
    G = band 1
    B = band 1

Bands can come either from a single multi-band raster (--src multiband.tif)
or from two separate single-band GeoTIFFs (--r band2.tif --g band1.tif),
which matches this pipeline's per-band `_custom_bN.tif` outputs.

Each channel is contrast-stretched independently with a percentile clip
(NoData/zeros excluded) so the composite is actually visible.

Examples
--------
# From the registered per-band outputs (b2 -> R, b1 -> G and B):
python rgb_viz.py \
    --r outputs/.../..._custom_b2.tif \
    --g outputs/.../..._custom_b1.tif \
    --out rgb.png

# From a single multi-band raster:
python rgb_viz.py --src granule.tif --out rgb.png
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
from osgeo import gdal

gdal.UseExceptions()


def read_band(path, band=1):
    """Read one band as float32, with NoData turned into NaN."""
    ds = gdal.Open(path)
    rb = ds.GetRasterBand(band)
    arr = rb.ReadAsArray().astype("float32")
    nodata = rb.GetNoDataValue()
    if nodata is not None:
        arr[arr == nodata] = np.nan
    return arr


def stretch(arr, low=2, high=98):
    """Percentile contrast stretch to [0, 1]; invalid pixels -> 0 (black)."""
    valid = np.isfinite(arr) & (arr != 0)
    if not valid.any():
        return np.zeros_like(arr, dtype="float32")
    lo, hi = np.percentile(arr[valid], [low, high])
    if hi <= lo:
        hi = lo + 1e-6
    out = np.clip((arr - lo) / (hi - lo), 0, 1)
    out[~valid] = 0.0
    return out.astype("float32")


def main():
    ap = argparse.ArgumentParser(description="RGB composite viewer (R=b2, G=b1, B=b1).")
    ap.add_argument("--src", help="Single multi-band raster (uses band 2 and band 1).")
    ap.add_argument("--r", help="Single-band raster for the RED channel (band 2).")
    ap.add_argument("--g", help="Single-band raster for GREEN/BLUE (band 1).")
    ap.add_argument("--out", default="rgb.png", help="Output PNG path.")
    ap.add_argument("--low", type=float, default=2, help="Lower stretch percentile.")
    ap.add_argument("--high", type=float, default=98, help="Upper stretch percentile.")
    ap.add_argument("--no-show", action="store_true", help="Save only, don't open a window.")
    args = ap.parse_args()

    if args.src:
        red = read_band(args.src, band=2)   # R = band 2
        grn = read_band(args.src, band=1)   # G = band 1
    elif args.r and args.g:
        red = read_band(args.r, band=1)     # file holding band 2
        grn = read_band(args.g, band=1)     # file holding band 1
    else:
        ap.error("Provide either --src, or both --r and --g.")

    if red.shape != grn.shape:
        raise SystemExit(f"Band shapes differ: {red.shape} vs {grn.shape}")

    r = stretch(red, args.low, args.high)
    g = stretch(grn, args.low, args.high)
    b = g                                   # B = band 1 (same as G)

    rgb = np.dstack([r, g, b])

    # Save a clean, borderless PNG at native-ish resolution.
    h, w = r.shape
    plt.imsave(args.out, rgb)
    print(f"Wrote {args.out}  ({w}x{h}, R=band2 G=band1 B=band1)")

    if not args.no_show:
        plt.figure(figsize=(10, 10 * h / w))
        plt.imshow(rgb)
        plt.title("RGB composite  (R=band 2, G=band 1, B=band 1)")
        plt.axis("off")
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
