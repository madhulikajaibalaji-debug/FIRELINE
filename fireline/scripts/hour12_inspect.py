"""Hour-12 step 1: inspect ANY new dataset (folder or file) and print a decision report. Changes nothing.
python scripts/hour12_inspect.py <path>
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from fireline.config import load_config
from fireline.data.build import load_grid
from fireline.data.adapters import RasterAdapter, PointsAdapter

p = Path(sys.argv[1])
files = [p] if p.is_file() else sorted(x for x in p.rglob("*") if x.is_file())
grid, _ = load_grid()
report = {"path": str(p), "aoi_lonlat_bounds": grid.bounds_lonlat(), "files": []}
for f in files:
    e = {"file": str(f), "size_mb": round(f.stat().st_size / 1e6, 2), "suffix": f.suffix.lower()}
    try:
        if f.suffix.lower() in (".tif", ".tiff", ".nc", ".vrt", ".img", ".asc"):
            e.update(RasterAdapter([f], grid, f.stem).inspect())
            e["kind"] = "raster"
        elif f.suffix.lower() in (".csv", ".txt"):
            df = pd.read_csv(f, nrows=200000)
            e.update(kind="table", rows_read=len(df), columns=list(df.columns),
                     missing_pct={c: round(float(df[c].isna().mean() * 100), 2) for c in df.columns},
                     duplicates=int(df.duplicated().sum()), dtypes={c: str(t) for c, t in df.dtypes.items()},
                     numeric_ranges={c: [float(df[c].min()), float(df[c].max())] for c in df.select_dtypes("number").columns})
            pa = PointsAdapter([f], grid); pa.df = df
            try:
                e["point_column_mapping"] = pa.map_columns()
            except ValueError as err:
                e["point_column_mapping"] = f"not point data: {err}"
        elif f.suffix.lower() in (".zarr", ".zip", ".npz", ".parquet", ".json", ".geojson", ".shp"):
            e["kind"] = "other (inspect manually; adapters exist for raster/CSV; NDWS-like zarr -> hour12_validate.py)"
        else:
            e["kind"] = "unknown"
    except Exception as err:
        e["error"] = repr(err)
    report["files"].append(e)
report["decision_checklist"] = [
    "1. Read the committee instruction word for word: integrate, validate, or our choice? Note the time.",
    "2. Does it have labels (fire masks, detections, burned area)? Only labelled data can validate a model.",
    "3. Does it overlap our AOI or training data in space/time? Overlap -> cannot count as independent validation.",
    "4. Environmental layers (terrain, fuel, weather) -> INTEGRATE: python scripts/hour12_integrate.py <file> --layer <name>",
    "5. Labelled spread data at 1 km/daily (NDWS-like) -> VALIDATE frozen model: python scripts/hour12_validate.py <folder>",
    "6. Never train, tune or pick thresholds on data used for independent validation.",
]
print(json.dumps(report, indent=2, default=str))
Path("reports").mkdir(exist_ok=True)
json.dump(report, open("reports/hour12_inspection.json", "w"), indent=2, default=str)
