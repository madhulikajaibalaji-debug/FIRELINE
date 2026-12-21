"""DatasetAdapter: every dataset (public, organiser core data, or the Hour-12 surprise) enters here.

Pipeline per dataset: inspect -> validate_schema -> check_quality -> map_features -> to_grid
(reproject + clip + resample + temporal alignment) -> provenance record. Raw files are never modified.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import reproject, Resampling, transform_bounds
from rasterio.merge import merge

from fireline.grid import GridSpec


def sha256(path: Path, limit_mb: int = 2000) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class Provenance:
    layer: str
    source: str
    files: list
    native_resolution: str
    data_type: str  # observed | derived | estimated | synthetic | simulated
    method: str
    licence: str = ""
    notes: list = field(default_factory=list)

    def to_dict(self):
        return self.__dict__


class DatasetAdapter:
    """Base class. Subclasses implement inspect() and to_grid()."""
    name = "base"

    def __init__(self, paths: list[Path], grid: GridSpec):
        self.paths = [Path(p) for p in paths]
        self.grid = grid
        self.report: dict = {"adapter": self.name, "files": [str(p) for p in self.paths], "checks": {}}

    def inspect(self) -> dict:
        raise NotImplementedError

    def run(self):
        self.report["inspect"] = self.inspect()
        return self.to_grid()


class RasterAdapter(DatasetAdapter):
    """Any GeoTIFF/COG/NetCDF band readable by rasterio, any CRS, any resolution."""
    name = "raster"

    def __init__(self, paths, grid, layer: str, categorical: bool = False, valid_range=None,
                 nodata_override=None, units: str = ""):
        super().__init__(paths, grid)
        self.layer, self.categorical, self.valid_range = layer, categorical, valid_range
        self.nodata_override, self.units = nodata_override, units

    def inspect(self) -> dict:
        info = []
        gb = self.grid.bounds()
        for p in self.paths:
            with rasterio.open(p) as s:
                b = transform_bounds(self.grid.crs, s.crs, *gb)
                overlap = not (b[2] < s.bounds.left or b[0] > s.bounds.right or b[3] < s.bounds.bottom or b[1] > s.bounds.top)
                info.append({"file": p.name, "crs": str(s.crs), "res": list(s.res), "size": [s.width, s.height],
                             "bounds": list(s.bounds), "dtype": s.dtypes[0], "nodata": s.nodata,
                             "overlaps_aoi": bool(overlap)})
        self.report["checks"]["aoi_overlap"] = any(i["overlaps_aoi"] for i in info)
        if not self.report["checks"]["aoi_overlap"]:
            raise ValueError(f"{self.layer}: no input file overlaps the AOI {self.grid.bounds_lonlat()}")
        return {"files": info}

    def to_grid(self) -> tuple[np.ndarray, Provenance]:
        srcs = [rasterio.open(p) for p in self.paths if True]
        try:
            gb = self.grid.bounds()
            # read only the window we need from each overlapping source, then merge
            b = transform_bounds(self.grid.crs, srcs[0].crs, *gb, densify_pts=21)
            pad = 5 * max(abs(srcs[0].res[0]), abs(srcs[0].res[1]))
            arr, tr = merge(srcs, bounds=(b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad))
            src_arr = arr[0].astype("float64")
            nod = self.nodata_override if self.nodata_override is not None else srcs[0].nodata
            if nod is not None:
                src_arr[src_arr == nod] = np.nan
            dst = np.full(self.grid.shape, np.nan)
            reproject(src_arr, dst, src_transform=tr, src_crs=srcs[0].crs, dst_transform=self.grid.transform,
                      dst_crs=self.grid.crs, resampling=Resampling.mode if self.categorical else Resampling.average,
                      src_nodata=np.nan, dst_nodata=np.nan)
            native = f"{abs(srcs[0].res[0]):.6g} x {abs(srcs[0].res[1]):.6g} ({srcs[0].crs})"
        finally:
            for s in srcs:
                s.close()
        dst = self._quality(dst)
        prov = Provenance(self.layer, self.name, [str(p) for p in self.paths], native,
                          "observed", "mode resampling" if self.categorical else "area-average resampling")
        return dst, prov

    def _quality(self, a: np.ndarray) -> np.ndarray:
        c = self.report["checks"]
        c["missing_before"] = int(np.isnan(a).sum())
        if self.valid_range is not None:
            lo, hi = self.valid_range
            bad = (a < lo) | (a > hi)
            c["out_of_range"] = int(np.nansum(bad))
            a[bad] = np.nan
        if np.isnan(a).any():
            a = fill_nearest(a)
        c["missing_after"] = int(np.isnan(a).sum())
        return a


def fill_nearest(a: np.ndarray) -> np.ndarray:
    """Fill NaNs with the nearest valid value (documented gap-filling, logged in the quality report)."""
    from scipy import ndimage
    mask = np.isnan(a)
    if mask.all():
        return a
    idx = ndimage.distance_transform_edt(mask, return_distances=False, return_indices=True)
    return a[tuple(idx)]


class PointsAdapter(DatasetAdapter):
    """Point detections in CSV (FIRMS or any table with lat/lon columns). Column names are mapped, not assumed."""
    name = "points"
    ALIASES = {"latitude": ["latitude", "lat", "y", "Latitude", "LAT"],
               "longitude": ["longitude", "lon", "lng", "x", "Longitude", "LON"],
               "acq_date": ["acq_date", "date", "Date", "datetime"],
               "acq_time": ["acq_time", "time"],
               "confidence": ["confidence", "conf"],
               "frp": ["frp", "FRP"]}

    def inspect(self) -> dict:
        self.df = pd.concat([pd.read_csv(p) for p in self.paths], ignore_index=True)
        return {"rows": len(self.df), "columns": list(self.df.columns)}

    def map_columns(self) -> dict:
        mapping = {}
        for std, alts in self.ALIASES.items():
            for a in alts:
                if a in self.df.columns:
                    mapping[std] = a
                    break
        missing = [k for k in ("latitude", "longitude", "acq_date") if k not in mapping]
        self.report["checks"]["column_mapping"] = mapping
        if missing:
            raise ValueError(f"required columns not found: {missing}; columns are {list(self.df.columns)}")
        return mapping

    def clean(self) -> pd.DataFrame:
        m = self.map_columns()
        df = self.df.rename(columns={v: k for k, v in m.items()})
        c = self.report["checks"]
        c["rows_raw"] = len(df)
        df = df.dropna(subset=["latitude", "longitude", "acq_date"])
        c["rows_missing_coords_dropped"] = c["rows_raw"] - len(df)
        before = len(df)
        keys = [k for k in ("latitude", "longitude", "acq_date", "acq_time") if k in df.columns]
        df = df.drop_duplicates(subset=keys)
        c["duplicates_removed"] = before - len(df)
        bad = (df.latitude.abs() > 90) | (df.longitude.abs() > 180)
        c["invalid_coords_removed"] = int(bad.sum())
        df = df[~bad]
        if "confidence" in df.columns:
            # VIIRS confidence is categorical (l/n/h); MODIS is 0-100. Keep nominal/high or >= 30.
            conf = df["confidence"].astype(str).str.lower()
            num = pd.to_numeric(df["confidence"], errors="coerce")
            keep = conf.isin(["n", "h", "nominal", "high"]) | (num >= 30)
            c["low_confidence_removed"] = int((~keep).sum())
            df = df[keep]
        df["acq_date"] = pd.to_datetime(df["acq_date"], errors="coerce")
        return df.dropna(subset=["acq_date"])

    def to_grid(self):
        df = self.clean()
        r, cidx = self.grid.cell_of_lonlat(df.longitude.values, df.latitude.values)
        inside = self.grid.inside(r, cidx)
        df = df[inside].assign(row=r[inside], col=cidx[inside])
        count = np.zeros(self.grid.shape)
        np.add.at(count, (df.row.values, df.col.values), 1)
        prov = Provenance("fire_detections", "FIRMS/points", [str(p) for p in self.paths], "375 m (VIIRS) points",
                          "observed", "point-in-cell count; detections are hotspots, not perimeters")
        return df, count, prov


def save_report(report: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(report, f, indent=2, default=str)
