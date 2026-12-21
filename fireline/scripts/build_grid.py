"""Build the 64 x 64 x 100 m grid for the configured AOI.  Usage: python scripts/build_grid.py [--lon X --lat Y]"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fireline.data.build import build_grid

ap = argparse.ArgumentParser()
ap.add_argument("--lon", type=float); ap.add_argument("--lat", type=float)
a = ap.parse_args()
print(json.dumps(build_grid(center_lon=a.lon, center_lat=a.lat), indent=2))
