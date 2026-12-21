"""Hour-12 workflow B: INDEPENDENT validation of the FROZEN spread model on a new labelled dataset.

The model file's SHA-256 must match the model card; nothing is retrained, re-tuned or re-thresholded.
Input: a folder with an xarray/zarr dataset holding NDWS-style variables (names can be remapped with --map).
python scripts/hour12_validate.py <data.zarr> [--map '{"their_name": "our_name"}'] [--bootstrap 200]
"""
import argparse, json, hashlib, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, xarray as xr, lightgbm as lgb
from fireline.models.spread_ml import make_features, metrics_at, ENV
from fireline.config import path

ap = argparse.ArgumentParser(); ap.add_argument("data"); ap.add_argument("--map", default="{}")
ap.add_argument("--bootstrap", type=int, default=200); a = ap.parse_args()
card = json.load(open(path("models/spread_model_card.json")))
sha = hashlib.sha256(open(path(card["file"]), "rb").read()).hexdigest()
assert sha == card["sha256"], "model file changed since it was frozen: refusing to validate"
model = lgb.Booster(model_file=str(path(card["file"])))
ds = xr.open_zarr(a.data) if str(a.data).endswith(".zarr") else xr.open_dataset(a.data)
ds = ds.rename(json.loads(a.map))
need = ENV + ["PrevFireMask", "FireMask"]
missing = [v for v in need if v not in ds]
if missing:
    print(f"Missing variables {missing}. Map them with --map, or report them as unavailable. "
          "We do NOT invent values; a model variant without those features must be trained on OUR training data only.")
    sys.exit(2)
arr = {v: ds[v].values for v in need}
F, _ = make_features(arr)
y = arr["FireMask"]; valid = y >= 0
X, yv = F[valid], y[valid].astype(int)
p = model.predict(X)
res = metrics_at(yv, p, card["threshold"])
rng = np.random.default_rng(0)
n = arr["FireMask"].shape[0]
sample_idx = np.repeat(np.arange(n), valid.reshape(n, -1).sum(1))
boots = []
for _ in range(a.bootstrap):
    pick = rng.integers(0, n, n)
    m = np.isin(sample_idx, pick)
    if (yv[m] == 1).any():
        boots.append(metrics_at(yv[m], p[m], card["threshold"])["pr_auc_average_precision"])
res["pr_auc_95ci_bootstrap_by_sample"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))] if boots else None
ref = json.load(open(path("reports/spread_model_metrics.json")))["results"]["lightgbm"]["test"]
out = {"model_sha256": sha, "dataset": a.data, "frozen_threshold": card["threshold"], "new_data_metrics": res,
       "our_ndws_test_metrics": ref, "note": "independent validation: no training, tuning or threshold change on this data"}
json.dump(out, open(path("reports/hour12_validation.json"), "w"), indent=2)
print(json.dumps(out, indent=2))
