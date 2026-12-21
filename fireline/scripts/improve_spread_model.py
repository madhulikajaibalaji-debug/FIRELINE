"""Spread-model improvement round (12th-hour task 2). Model selection uses the NDWS EVAL split only; the TEST split is
scored once for the selected candidate and for the reproduced current model, never used to choose.

Candidates: A current features+params (reproduction) · B v2 features, current params · C v2 features, slower
learning (lr 0.03, 63 leaves, min 200/leaf) · D C without inverse-probability weights.
Writes reports/spread_improvement.json. If the best candidate beats A on eval AP by >= 0.005, it is saved as
models/spread_lgbm_v2.txt with a model card; the current model files are left untouched.
python scripts/improve_spread_model.py --ndws /path/to/ndws
"""
import argparse, json, sys, time, hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import xarray as xr
import lightgbm as lgb
from fireline.models.spread_ml import make_features, metrics_at, best_threshold, FEATURES, FEATURES_V2, ENV
from fireline.config import path

ap = argparse.ArgumentParser(); ap.add_argument("--ndws", required=True); ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()
VARS = ENV + ["PrevFireMask", "FireMask"]


def xy(split, version, sample, seed):
    rng = np.random.default_rng(seed)
    ds = xr.open_zarr(Path(a.ndws) / f"{split}.zarr")
    N = ds.sizes["time"]; X, Y, Wt = [], [], []
    for s in range(0, N, 1500):
        part = {v: ds[v].isel(time=slice(s, s + 1500)).values for v in VARS}
        F, names = make_features(part, version)
        y = part["FireMask"]; valid = y >= 0
        if sample:
            near = F[..., FEATURES.index("dist_to_fire_km")] <= 8
            keep = valid & (near | (rng.random(y.shape) < 0.02) | (y == 1))
            wt = np.where(near | (y == 1), 1.0, 50.0)
        else:
            keep = valid; wt = np.ones(y.shape)
        X.append(F[keep]); Y.append(y[keep].astype(np.int8)); Wt.append(wt[keep].astype(np.float32))
    return np.concatenate(X), np.concatenate(Y), np.concatenate(Wt), names


t0 = time.time()
BASE = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.8,
            bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, metric="average_precision", seed=a.seed, verbose=-1, num_threads=4)
SLOW = dict(BASE, learning_rate=0.03, num_leaves=63, min_data_in_leaf=200)
cands = {"A_current": ("v1", BASE, True), "B_v2_features": ("v2", BASE, True), "C_v2_slow": ("v2", SLOW, True), "D_v2_slow_noweights": ("v2", SLOW, False)}
res, models, data = {}, {}, {}
for name, (ver, params, weighted) in cands.items():
    if ver not in data:
        data[ver] = {"tr": xy("train", ver, True, a.seed), "ev": xy("eval", ver, False, a.seed)}
        print(ver, "features loaded", round(time.time() - t0), "s", flush=True)
    Xtr, ytr, wtr, names = data[ver]["tr"]; Xev, yev, _, _ = data[ver]["ev"]
    dtr = lgb.Dataset(Xtr, ytr, weight=wtr if weighted else None, feature_name=names, free_raw_data=False)
    dev = lgb.Dataset(Xev, yev, reference=dtr)
    g = lgb.train(params, dtr, num_boost_round=1500, valid_sets=[dev], callbacks=[lgb.early_stopping(100, verbose=False)])
    pe = g.predict(Xev, num_iteration=g.best_iteration)
    thr = best_threshold(yev, pe)
    res[name] = {"features": ver, "params": {k: params[k] for k in ("learning_rate", "num_leaves", "min_data_in_leaf")},
                 "ipw_weights": weighted, "best_iteration": int(g.best_iteration), "eval": metrics_at(yev, pe, thr)}
    models[name] = (g, ver, thr)
    print(name, "eval AP", round(res[name]["eval"]["pr_auc_average_precision"], 4), "iters", g.best_iteration, round(time.time() - t0), "s", flush=True)
best = max(res, key=lambda k: res[k]["eval"]["pr_auc_average_precision"])
gain = res[best]["eval"]["pr_auc_average_precision"] - res["A_current"]["eval"]["pr_auc_average_precision"]
del data
out = {"selection_rule": "highest EVAL average precision; adopt only if >= 0.005 above the reproduced current model",
       "candidates": res, "selected": best, "eval_gain_vs_current": gain, "adopted": bool(best != "A_current" and gain >= 0.005)}
# test: scored ONCE for the selected candidate and the reproduced current model
for name in {best, "A_current"}:
    g, ver, thr = models[name]
    Xte, yte, _, _ = xy("test", ver, False, a.seed)
    pt = g.predict(Xte, num_iteration=g.best_iteration)
    m = metrics_at(yte, pt, thr)
    # bootstrap CI over NDWS samples is not available here (pixels pooled); report pixel-level bootstrap of AP on 200k subsample
    from sklearn.metrics import average_precision_score
    rng = np.random.default_rng(0); aps = []
    for _ in range(200):
        idx = rng.integers(0, len(yte), 400_000)
        aps.append(average_precision_score(yte[idx], pt[idx]))
    m["ap_ci95_pixel_bootstrap"] = [float(np.percentile(aps, 2.5)), float(np.percentile(aps, 97.5))]
    out["candidates"][name]["test"] = m
    del Xte
if out["adopted"]:
    g, ver, thr = models[best]
    g.save_model(str(path("models/spread_lgbm_v2.txt")), num_iteration=g.best_iteration)
    sha = hashlib.sha256(open(path("models/spread_lgbm_v2.txt"), "rb").read()).hexdigest()
    card = {"model": "LightGBM next-day fire spread v2 (per 1 km pixel)", "file": "models/spread_lgbm_v2.txt", "sha256": sha,
            "feature_set": ver, "features": FEATURES_V2 if ver == "v2" else FEATURES, "threshold": thr,
            "training_data": "NDWS train split (Huot et al. 2022), CC BY 4.0, 1 km, daily, USA",
            "selection": "candidate chosen on NDWS eval split (reports/spread_improvement.json); test scored once",
            "scale_warning": "Valid at 1 km / daily. Not a 100 m / 10-minute model.", "seed": a.seed,
            "params": res[best]["params"], "best_iteration": res[best]["best_iteration"],
            "feature_importance_gain": dict(zip(g.feature_name(), map(float, g.feature_importance("gain"))))}
    json.dump(card, open(path("models/spread_model_card_v2.json"), "w"), indent=2)
out["runtime_s"] = time.time() - t0
json.dump(out, open(path("reports/spread_improvement.json"), "w"), indent=2)
print(json.dumps({k: {s: v[s]["pr_auc_average_precision"] for s in ("eval", "test") if s in v} for k, v in res.items()}, indent=1))
print("selected", best, "adopted", out["adopted"])
