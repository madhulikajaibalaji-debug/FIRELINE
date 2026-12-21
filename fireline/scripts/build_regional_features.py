"""Static features on a regional 0.01-degree grid (about 1.1 km) for the fire-activity (ignition proxy) model.

Region default: 76-77 E, 11-12 N (Nilgiris, Mudumalai, Wayanad edge, part of the Coimbatore plains): one Copernicus
GLO-30 DEM tile and part of one ESA WorldCover 2021 tile. Training on a region (not just the 6.4 km AOI) is needed
because the AOI alone has too few VIIRS detections to learn from.

    python scripts/build_regional_features.py --dem <Copernicus_DSM_COG_10_N11_00_E076_00_DEM.tif> [--worldcover <tile or URL>]

Output: data/processed/regional_static.npz  (lon/lat edges + per-cell features). Needs internet only if the WorldCover
tile is not local (read via HTTP range requests from the official ESA S3 bucket).
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, rasterio
from rasterio.enums import Resampling
from rasterio.windows import from_bounds
from fireline.config import path

WC_URL = "/vsicurl/https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N09E075_Map.tif"
LC = {"tree": [10], "shrub": [20], "grass": [30], "crop": [40], "built": [50], "bare": [60], "water": [80, 90, 95]}

ap = argparse.ArgumentParser()
ap.add_argument("--dem", required=True); ap.add_argument("--worldcover", default=WC_URL)
ap.add_argument("--bbox", default="76,11,77,12"); ap.add_argument("--res", type=float, default=0.01)
a = ap.parse_args()
w, s, e, n = map(float, a.bbox.split(","))
nx, ny = int(round((e - w) / a.res)), int(round((n - s) / a.res))
sub = 12                                    # samples per cell side for land-cover fractions / DEM stats
with rasterio.open(a.dem) as src:
    z = src.read(1, window=from_bounds(w, s, e, n, src.transform), out_shape=(ny * sub, nx * sub),
                 resampling=Resampling.average).astype(float)
# slope on the ~92 m sample grid (degrees -> metres at this latitude)
lat_c = (s + n) / 2
dy = (n - s) / (ny * sub) * 111320.0
dx = (e - w) / (nx * sub) * 111320.0 * np.cos(np.radians(lat_c))
gy, gx = np.gradient(z, dy, dx)
slope = np.degrees(np.arctan(np.hypot(gx, gy)))
with rasterio.open(a.worldcover) as src:
    lc = src.read(1, window=from_bounds(w, s, e, n, src.transform), out_shape=(ny * sub, nx * sub),
                  resampling=Resampling.nearest)

def block(x, f):
    return f(x.reshape(ny, sub, nx, sub).swapaxes(1, 2).reshape(ny, nx, sub * sub), axis=-1)

feats = {"elev_mean": block(z, np.mean), "elev_std": block(z, np.std), "slope_mean": block(slope, np.mean)}
for k, codes in LC.items():
    feats[f"frac_{k}"] = block(np.isin(lc, codes).astype(float), np.mean)
out = path("data/processed/regional_static.npz")
np.savez_compressed(out, bbox=np.array([w, s, e, n]), res=a.res, names=np.array(list(feats)),
                    X=np.stack([feats[k] for k in feats], -1).astype(np.float32))
print(f"saved {out} grid {ny}x{nx}; elevation {feats['elev_mean'].min():.0f}-{feats['elev_mean'].max():.0f} m; "
      f"tree frac mean {feats['frac_tree'].mean():.2f}")
