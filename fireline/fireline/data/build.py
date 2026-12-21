"""Build the canonical GridStack (all static layers on the 64 x 64 grid) + provenance + data-quality report."""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np

from fireline.config import load_config, path
from fireline.grid import GridSpec
from fireline.data.adapters import RasterAdapter, save_report
from fireline import features

GRID_FILE = "data/processed/grid.npz"
PROV_FILE = "data/processed/provenance.json"
DQ_FILE = "reports/data_quality.json"


def _files(folder: Path, exts=(".tif", ".tiff", ".nc")):
    return sorted(p for p in folder.glob("**/*") if p.suffix.lower() in exts)


def build_grid(cfg: dict | None = None, center_lon=None, center_lat=None, out: str = GRID_FILE) -> dict:
    cfg = cfg or load_config()
    grid = GridSpec.from_config(cfg, center_lon, center_lat)
    src = cfg["sources"]
    base = path(src["organiser"]) if src["core_source"] == "organiser" else None
    dem_dir = base / "dem" if base else path(src["dem"])
    lc_dir = base / "landcover" if base else path(src["landcover"])
    reports, prov = {}, []

    dem = RasterAdapter(_files(dem_dir), grid, "elevation_m", valid_range=(-500, 9000), units="m")
    elev, p = dem.run(); prov.append(p.to_dict()); reports["elevation"] = dem.report
    p.licence = "Copernicus DEM GLO-30 licence (produced using Copernicus WorldDEM-30)"

    lca = RasterAdapter(_files(lc_dir), grid, "landcover_class", categorical=True, valid_range=(10, 100))
    lc, p2 = lca.run(); prov.append(p2.to_dict()); reports["landcover"] = lca.report
    p2.licence = "ESA WorldCover 2021 v200, CC BY 4.0"

    slope, aspect = features.slope_aspect(elev, grid.cell_m)
    fuel = features.fuel_layers(lc, cfg["fuels"])
    built, exposure = features.exposure_layer(lc)
    hs = features.hillshade(elev, grid.cell_m)
    prov += [
        {"layer": "slope_deg, aspect_deg, hillshade", "data_type": "derived", "method": "Horn 3x3 on the 100 m DEM",
         "native_resolution": "100 m"},
        {"layer": "r0, load, mx, residence, burnable", "data_type": "estimated",
         "method": "lookup table from WorldCover class (config 'fuels'); NOT measured fuel properties",
         "native_resolution": "10 m classes, mode-resampled to 100 m"},
        {"layer": "built_up, exposure", "data_type": "derived",
         "method": "WorldCover class 50 (built-up) and its 1-cell neighbourhood", "native_resolution": "100 m"},
    ]
    layers = dict(elevation=elev, slope=slope, aspect=aspect, landcover=lc, hillshade=hs, built=built,
                  exposure=exposure, **{k: v for k, v in fuel.items()})
    outp = path(out); outp.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(outp, grid=json.dumps(grid.to_dict()), **layers)
    with open(path(PROV_FILE), "w") as f:
        json.dump({"grid": grid.to_dict(), "aoi_lonlat_bounds": grid.bounds_lonlat(), "core_source": src["core_source"],
                   "layers": prov}, f, indent=2, default=str)
    lc_int = np.rint(lc).astype(int)
    classes, counts = np.unique(lc_int, return_counts=True)
    reports["summary"] = {
        "grid_shape": list(grid.shape), "cell_m": grid.cell_m, "epsg": grid.epsg,
        "elevation_range_m": [float(elev.min()), float(elev.max())],
        "slope_mean_deg": float(slope.mean()), "slope_max_deg": float(slope.max()),
        "landcover_cells": {int(k): int(v) for k, v in zip(classes, counts)},
        "burnable_fraction": float(fuel["burnable"].mean()),
        "built_up_cells": int(built.sum()),
    }
    save_report(reports, path(DQ_FILE))
    return reports["summary"]


def load_grid(file: str = GRID_FILE) -> tuple[GridSpec, dict]:
    z = np.load(path(file), allow_pickle=False)
    grid = GridSpec(**json.loads(str(z["grid"])))
    layers = {k: z[k] for k in z.files if k != "grid"}
    layers["burnable"] = layers["burnable"].astype(bool)
    return grid, layers
