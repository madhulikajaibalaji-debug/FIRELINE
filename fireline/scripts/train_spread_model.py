"""Train and evaluate the next-day spread model on NDWS official train / eval / test splits.

python scripts/train_spread_model.py --ndws <folder with train.zarr eval.zarr test.zarr>
Outputs: models/spread_lgbm.txt, models/spread_logreg.joblib, models/spread_model_card.json,
         reports/spread_model_metrics.json. The test split is scored once, after thresholds are fixed on eval.
"""
import argparse, json, sys, time, hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import xarray as xr
from fireline.models.spread_ml import make_features, metrics_at, best_threshold, FEATURES, ENV
from fireline.config import path

ap = argparse.ArgumentParser()
ap.add_argument("--ndws", required=True)
ap.add_argument("--max-train-samples", type=int, default=0, help="0 = all")
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()
rng = np.random.default_rng(a.seed)
VARS = ENV + ["PrevFireMask", "FireMask"]


def load(split, limit=0):
    ds = xr.open_zarr(Path(a.ndws) / f"{split}.zarr")
    n = ds.sizes["time"] if not limit else min(limit, ds.sizes["time"])
    return {v: ds[v].isel(time=slice(0, n)).values for v in VARS}, n


def xy(arrs, chunk=1500, sample=False):
    X, Y, Wt = [], [], []
    N = arrs["FireMask"].shape[0]
    for s in range(0, N, chunk):
        part = {k: v[s:s + chunk] for k, v in arrs.items()}
        F, _ = make_features(part)
        y = part["FireMask"]
        valid = y >= 0
        if sample:
            near = F[..., FEATURES.index("dist_to_fire_km")] <= 8
            keep = valid & (near | (rng.random(y.shape) < 0.02) | (y == 1))
            # far-from-fire negatives were kept with probability 0.02: weight them by 1/0.02 so the model
            # learns the true class balance (inverse-probability weighting, no distribution shift vs test)
            wt = np.where(near | (y == 1), 1.0, 50.0)
        else:
            keep = valid
            wt = np.ones(y.shape)
        X.append(F[keep]); Y.append(y[keep].astype(np.int8)); Wt.append(wt[keep].astype(np.float32))
    return np.concatenate(X), np.concatenate(Y), np.concatenate(Wt)


t0 = time.time()
tr, ntr = load("train", a.max_train_samples); Xtr, ytr, wtr = xy(tr, sample=True); del tr
ev, nev = load("eval"); Xev, yev, _ = xy(ev); del ev
te, nte = load("test"); Xte, yte, _ = xy(te); del te
print(f"loaded: train {ntr} samples -> {len(ytr)} px, eval {nev} -> {len(yev)} px, test {nte} -> {len(yte)} px, {time.time()-t0:.0f}s", flush=True)

import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import joblib

results = {}
pi = FEATURES.index("prev_fire")
# 1. persistence: tomorrow's fire = today's fire
p_ev, p_te = Xev[:, pi], Xte[:, pi]
results["persistence"] = {"eval": metrics_at(yev, p_ev, 0.5), "test": metrics_at(yte, p_te, 0.5)}
# 2. logistic regression
sub = rng.choice(len(ytr), size=min(len(ytr), 1_500_000), replace=False)
lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300))
lr.fit(Xtr[sub], ytr[sub], logisticregression__sample_weight=wtr[sub])
pe, pt = lr.predict_proba(Xev)[:, 1], lr.predict_proba(Xte)[:, 1]
thr = best_threshold(yev, pe)
results["logistic_regression"] = {"eval": metrics_at(yev, pe, thr), "test": metrics_at(yte, pt, thr)}
print("LR done", results["logistic_regression"]["test"], flush=True)
# 3. LightGBM (primary); early stopping on eval split
dtr = lgb.Dataset(Xtr, ytr, weight=wtr, feature_name=FEATURES); dev = lgb.Dataset(Xev, yev, reference=dtr)
params = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, metric="average_precision", seed=a.seed,
              verbose=-1, num_threads=4)
gbm = lgb.train(params, dtr, num_boost_round=600, valid_sets=[dev], callbacks=[lgb.early_stopping(60), lgb.log_evaluation(50)])
pe, pt = gbm.predict(Xev, num_iteration=gbm.best_iteration), gbm.predict(Xte, num_iteration=gbm.best_iteration)
thr = best_threshold(yev, pe)
results["lightgbm"] = {"eval": metrics_at(yev, pe, thr), "test": metrics_at(yte, pt, thr), "best_iteration": gbm.best_iteration}
imp = dict(zip(FEATURES, map(float, gbm.feature_importance("gain"))))

out_m = path("models"); out_m.mkdir(exist_ok=True)
gbm.save_model(str(out_m / "spread_lgbm.txt"), num_iteration=gbm.best_iteration)
joblib.dump(lr, out_m / "spread_logreg.joblib")
sha = hashlib.sha256(open(out_m / "spread_lgbm.txt", "rb").read()).hexdigest()
card = {"model": "LightGBM next-day fire spread (per 1 km pixel)", "file": "models/spread_lgbm.txt", "sha256": sha,
        "threshold": results["lightgbm"]["test"]["threshold"], "features": FEATURES,
        "training_data": "NDWS train split (Huot et al. 2022), CC BY 4.0, 1 km, daily, USA",
        "selection": "early stopping and threshold chosen on NDWS eval split; test split scored once",
        "scale_warning": "Valid at 1 km / daily. Not a 100 m / 10-minute model.", "seed": a.seed,
        "feature_importance_gain": imp}
json.dump(card, open(out_m / "spread_model_card.json", "w"), indent=2)
rep = {"dataset": "Next Day Wildfire Spread (NDWS), official splits", "pixels": {"train_sampled": int(len(ytr)), "eval": int(len(yev)), "test": int(len(yte))},
       "label_note": "FireMask -1 (uncertain/cloud) pixels excluded; PrevFireMask -1 treated as no fire",
       "published_reference_test_auc_pr": {"conv_autoencoder": 0.284, "random_forest": 0.225, "logistic_regression": 0.198, "persistence": 0.115,
                                            "source": "Huot et al. 2022, Table II (their split handling may differ)"},
       "results": results, "runtime_s": time.time() - t0}
path("reports").mkdir(exist_ok=True)
json.dump(rep, open(path("reports/spread_model_metrics.json"), "w"), indent=2)
print(json.dumps({k: v["test"] for k, v in results.items()}, indent=1))
