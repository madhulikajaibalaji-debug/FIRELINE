"""Download NASA FIRMS active-fire detections for a lon/lat box (needs internet + a free MAP_KEY). Run ONCE, before the demo.

The key is read from the FIRMS_MAP_KEY environment variable, or from a `.env` file in the repo root
(`FIRMS_MAP_KEY=...`, git-ignored). It is never accepted on the command line, written to disk or printed.

    $env:FIRMS_MAP_KEY = "<your key>"          # PowerShell
    python scripts/fetch_firms.py --bbox 76,11,77,12 --start 2013-01-01 --end 2026-09-30

The FIRMS area API serves at most 5 days per request; requests are chunked and rate limited
(5000 transactions / 10 min per key). Output: data/raw/firms/firms_<SOURCE>_<bbox>_<start>_<end>.csv
"""
import argparse, io, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
import urllib.request, urllib.error

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd

API = "https://firms.modaps.eosdis.nasa.gov/api/area/csv/{key}/{src}/{area}/{n}/{day}"


def read_key():
    key = os.environ.get("FIRMS_MAP_KEY", "").strip()
    env = ROOT / ".env"
    if not key and env.exists():
        for line in env.read_text().splitlines():
            if line.strip().startswith("FIRMS_MAP_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not key:
        sys.exit("FIRMS_MAP_KEY is not set. Get a free key at https://firms.modaps.eosdis.nasa.gov/api/map_key/ and set it "
                 "as an environment variable or in a git-ignored .env file.")
    return key


def fetch_chunk(key, src, area, day, n, cache: Path, retries=30):
    """One request, cached on disk so an interrupted download resumes. Waits when the per-key transaction
    limit is reached (FIRMS counts transactions per 10 minutes)."""
    cf = cache / f"{src}_{area.replace(',', '_')}_{day.isoformat()}_{n}.csv"
    if cf.exists():
        return pd.read_csv(cf) if cf.stat().st_size > 1 else pd.DataFrame()
    url = API.format(key=key, src=src, area=area, n=n, day=day.isoformat())
    for i in range(retries):
        try:
            txt = urllib.request.urlopen(url, timeout=90).read().decode()
        except urllib.error.HTTPError as e:   # FIRMS returns 400 + a text body when the key's limit is reached
            body = e.read().decode(errors="ignore")
            # at the limit FIRMS answers 400 with "Exceeding allowed transaction limit" or, observed, "Invalid MAP_KEY"
            txt = "exceed" if ("exceed" in body.lower() or "invalid map_key" in body.lower()) else "error: " + str(e).replace(key, "***")
        except Exception as e:  # never echo the URL: it contains the key
            txt = "error: " + str(e).replace(key, "***")
        low = txt[:200].lower()
        if "exceed" in low:
            time.sleep(60); continue
        if low.startswith("error") or "invalid" in low:
            if i >= 4:
                raise RuntimeError(f"{src} {day}: {txt[:120]}")
            time.sleep(10 * (i + 1)); continue
        cf.write_text(txt)
        return pd.read_csv(io.StringIO(txt)) if txt.strip() else pd.DataFrame()
    raise RuntimeError(f"{src} {day}: transaction limit not released after {retries} minutes")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bbox", default=None, help="west,south,east,north (default: the configured AOI grid bounds)")
    ap.add_argument("--start", default="2013-01-01"); ap.add_argument("--end", default="2026-09-30")
    ap.add_argument("--source", default="VIIRS_SNPP_SP"); ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    key = read_key()
    if a.bbox:
        area = a.bbox
    else:
        from fireline.data.build import load_grid
        w, s, e, n = load_grid()[0].bounds_lonlat(); area = f"{w:.4f},{s:.4f},{e:.4f},{n:.4f}"
    d0, d1 = date.fromisoformat(a.start), date.fromisoformat(a.end)
    chunks = []
    d = d0
    while d <= d1:
        n = min(5, (d1 - d).days + 1); chunks.append((d, n)); d += timedelta(days=n)
    print(f"{a.source} {area} {a.start}..{a.end}: {len(chunks)} requests")
    t0 = time.time()
    out = ROOT / "data/raw/firms"; cache = out / "cache"; cache.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(a.workers) as ex:
        frames = list(ex.map(lambda c: fetch_chunk(key, a.source, area, c[0], c[1], cache), chunks))
    df = pd.concat([f for f in frames if len(f)], ignore_index=True) if any(len(f) for f in frames) else pd.DataFrame()
    f = out / f"firms_{a.source}_{area.replace(',', '_')}_{a.start}_{a.end}.csv"
    df.to_csv(f, index=False)
    print(f"saved {len(df)} detections to {f.relative_to(ROOT)} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
