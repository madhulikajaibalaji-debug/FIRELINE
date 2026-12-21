"""GridSpec: the one canonical spatial definition (64 x 64 cells, 100 m, projected metres).

Array convention everywhere in Fireline: arrays are (ny, nx) = (row, col); row 0 is the NORTH edge.
Cell (r, c) centre: x = x0 + (c + 0.5) * cell, y = y1 - (r + 0.5) * cell.
Directions are degrees clockwise from north. Wind direction is the direction the wind blows FROM
(meteorological convention); fire is pushed toward wind_dir + 180.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import numpy as np
from pyproj import CRS, Transformer
from rasterio.transform import from_origin


def utm_epsg(lon: float, lat: float) -> int:
    zone = int((lon + 180) // 6) + 1
    return (32600 if lat >= 0 else 32700) + zone


@dataclass(frozen=True)
class GridSpec:
    nx: int
    ny: int
    cell_m: float
    epsg: int
    x0: float  # west edge (m)
    y1: float  # north edge (m)
    center_lon: float
    center_lat: float

    @classmethod
    def from_config(cls, cfg: dict, center_lon: float | None = None, center_lat: float | None = None) -> "GridSpec":
        g, a = cfg["grid"], cfg["aoi"]
        lon = a["center_lon"] if center_lon is None else center_lon
        lat = a["center_lat"] if center_lat is None else center_lat
        epsg = utm_epsg(lon, lat) if str(a.get("crs", "auto")) == "auto" else int(str(a["crs"]).split(":")[-1])
        tr = Transformer.from_crs(4326, epsg, always_xy=True)
        cx, cy = tr.transform(lon, lat)
        w, h = g["nx"] * g["cell_m"], g["ny"] * g["cell_m"]
        # snap to whole metres for reproducibility
        return cls(g["nx"], g["ny"], float(g["cell_m"]), epsg, float(round(cx - w / 2)), float(round(cy + h / 2)), lon, lat)

    @property
    def shape(self):
        return (self.ny, self.nx)

    @property
    def transform(self):
        return from_origin(self.x0, self.y1, self.cell_m, self.cell_m)

    @property
    def crs(self) -> CRS:
        return CRS.from_epsg(self.epsg)

    def bounds(self):
        return (self.x0, self.y1 - self.ny * self.cell_m, self.x0 + self.nx * self.cell_m, self.y1)

    def bounds_lonlat(self):
        tr = Transformer.from_crs(self.epsg, 4326, always_xy=True)
        xs = [self.bounds()[0], self.bounds()[2]]
        ys = [self.bounds()[1], self.bounds()[3]]
        pts = [tr.transform(x, y) for x in xs for y in ys]
        lons, lats = zip(*pts)
        return (min(lons), min(lats), max(lons), max(lats))

    def cell_of_xy(self, x, y):
        c = np.floor((np.asarray(x) - self.x0) / self.cell_m).astype(int)
        r = np.floor((self.y1 - np.asarray(y)) / self.cell_m).astype(int)
        return r, c

    def cell_of_lonlat(self, lon, lat):
        tr = Transformer.from_crs(4326, self.epsg, always_xy=True)
        x, y = tr.transform(lon, lat)
        return self.cell_of_xy(x, y)

    def lonlat_of_cell(self, r, c):
        """Lon/lat of a cell centre."""
        tr = Transformer.from_crs(self.epsg, 4326, always_xy=True)
        x = self.x0 + (np.asarray(c) + 0.5) * self.cell_m
        y = self.y1 - (np.asarray(r) + 0.5) * self.cell_m
        lon, lat = tr.transform(x, y)
        return float(lon), float(lat)

    def inside(self, r, c):
        r, c = np.asarray(r), np.asarray(c)
        return (r >= 0) & (r < self.ny) & (c >= 0) & (c < self.nx)

    def to_dict(self):
        return asdict(self)
