"""Hour-12 workflow A: INTEGRATE a new raster layer into the canonical grid (any CRS / resolution).

python scripts/hour12_integrate.py <file.tif> --layer <name> [--categorical] [--replace elevation|landcover]
- new layer: added to data/processed/grid.npz with provenance; the raw file is untouched.
- --replace: swaps a core layer (e.g. organiser DEM) and re-derives slope/aspect/fuel so the simulator uses it.
Then rerun: pytest -q && python scripts/run_experiments.py
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from fireline.config import load_config, path
from fireline.data.build import load_grid, GRID_FILE, PROV_FILE
from fireline.data.adapters import RasterAdapter, save_report
from fireline import features

ap = argparse.ArgumentParser(); ap.add_argument("file"); ap.add_argument("--layer", required=True)
ap.add_argument("--categorical", action="store_true"); ap.add_argument("--replace", choices=["elevation", "landcover"])
a = ap.parse_args()
cfg = load_config(); grid, L = load_grid()
ad = RasterAdapter([Path(a.file)], grid, a.layer, categorical=a.categorical)
arr, prov = ad.run()
prov = prov.to_dict(); prov["notes"] = ["integrated at Hour 12"]
if a.replace == "elevation":
    L["elevation"] = arr
    L["slope"], L["aspect"] = features.slope_aspect(arr, grid.cell_m)
    L["hillshade"] = features.hillshade(arr, grid.cell_m)
elif a.replace == "landcover":
    L["landcover"] = arr
    L.update(features.fuel_layers(arr, cfg["fuels"]))
    L["built"], L["exposure"] = features.exposure_layer(arr)
else:
    L[a.layer] = arr
np.savez_compressed(path(GRID_FILE), grid=json.dumps(grid.to_dict()), **L)
P = json.load(open(path(PROV_FILE))); P["layers"].append(prov); json.dump(P, open(path(PROV_FILE), "w"), indent=2, default=str)
save_report(ad.report, path(f"reports/hour12_integration_{a.layer}.json"))
print(json.dumps({"layer": a.layer, "replaced": a.replace, "min": float(np.nanmin(arr)), "max": float(np.nanmax(arr)), "quality": ad.report["checks"]}, indent=2))
