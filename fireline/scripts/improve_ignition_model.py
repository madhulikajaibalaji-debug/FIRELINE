"""Fire-activity (ignition proxy) model: diagnostics + improvement round (12th-hour task 3).

Same labels, same time split as train_ignition_model.py (train 2014-2021, validation 2022-2023, test 2024-2026/09).
Diagnostics: class balance per split, label construction, duplicate rows, per-year and per-region (highland vs
plains, north vs south) test performance, confusion matrix at the validation-chosen threshold, calibration.
Improvement candidates (selected on VALIDATION average precision only): extra history features from the same FIRMS
record (wider neighbourhoods, own cell, same month last year, months since last activity, fraction of past years
with activity in that calendar month) and class weighting. Test scored once for the selected model and the current one.
Writes reports/ignition_improvement.json. python scripts/improve_ignition_model.py
"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from scipy import ndimage
import lightgbm as lgb
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from fireline.config import path
from fireline.models.spread_ml import metrics_at, best_threshold
from scripts.train_ignition_model import load_firms, monthly_counts, dynamic_features, assemble, SEED

t0 = time.time()
R = np.load(path("data/processed/regional_static.npz"))
bbox, res, names, static = tuple(R["bbox"]), float(R["res"]), list(R["names"]), R["X"]
df, q = load_firms(bbox)
months = list(pd.period_range("2013-01", df.acq_date.max().strftime("%Y-%m"), freq="M").to_timestamp())
C = monthly_counts(df, bbox, res, months)
y = (C > 0).astype(int)
yr = np.array([m.year for m in months]); mo = np.array([m.month for m in months])
T, ny, nx = C.shape

# ---------------- label diagnostics ----------------
det_per_pos = float(C[C > 0].mean())
same_day = df.groupby([df.acq_date.dt.to_period("M"), (df.latitude // res), (df.longitude // res)]).size()
diag = {"label": "cell-MONTH (0.01 deg, ~1.1 km): 1 if >= 1 filtered VIIRS detection that month. Not cell-day.",
        "detections_after_filter": int(len(df)), "positive_cell_months_total": int(y.sum()),
        "mean_detections_per_positive_cell_month": det_per_pos,
        "share_positive_cell_months_with_1_detection": float((C[C > 0] == 1).mean()),
        "what_it_represents": "satellite-observed fire ACTIVITY (hotspot pixel centres at ~01:30/13:30 overpasses), "
                              "not ignition points: one fire produces several detections, cloud/canopy/small fires are missed, "
                              "and agricultural/managed burning is included (type 0 = presumed vegetation fire)",
        "by_split": {}}
sets = {"train": (yr >= 2014) & (yr <= 2021), "val": (yr >= 2022) & (yr <= 2023), "test": yr >= 2024}
for k, v in sets.items():
    yy = y[v]
    diag["by_split"][k] = {"cell_months": int(yy.size), "positives": int(yy.sum()), "negatives": int(yy.size - yy.sum()),
                           "prevalence": float(yy.mean())}
diag["leakage_checks"] = {"history_features_use_only_previous_months": True,
                          "climatology_uses_only_previous_years": True,
                          "split_by_time_no_overlap": True,
                          "duplicate_detections_removed": int(q["raw_rows"] - q["after_dedup_conf_type_bbox"]),
                          "note": "neighbouring cells in the same month share a fire (spatial autocorrelation): pixel rows are "
                                  "not independent, so CIs below are bootstrapped by MONTH, not by row"}


# ---------------- features ----------------
def extra_features(C):
    k5, k11 = np.ones((5, 5)), np.ones((11, 11))
    nb5 = np.stack([ndimage.convolve(c, k5, mode="constant") for c in C])
    nb11 = np.stack([ndimage.convolve(c, k11, mode="constant") for c in C])
    own = C
    sh = lambda a, n: np.concatenate([np.zeros((n,) + a.shape[1:], a.dtype), a[:-n]], 0)
    k3 = np.ones((3, 3)); nb3 = np.stack([ndimage.convolve(c, k3, mode="constant") for c in C])
    prev5_1, prev11_1, own_1 = sh(nb5, 1), sh(nb11, 1), sh(own, 1)
    prev3_2 = sh(nb3, 2)
    last_year = sh(nb3, 12)
    # months since last activity in 3x3 (capped 60)
    since = np.full(C.shape, 60.0, np.float32); cur = np.full(C.shape[1:], 60.0, np.float32)
    for i in range(len(C)):
        since[i] = cur
        cur = np.where(nb3[i] > 0, 1.0, np.minimum(cur + 1, 60.0))
    # fraction of PREVIOUS years with activity (3x3) in the same calendar month
    frac = np.zeros(C.shape, np.float32)
    for i in range(len(C)):
        past = list(range(i - 12, -1, -12))
        if past:
            frac[i] = (nb3[past] > 0).mean(0)
    # regional activity previous month (whole box) - season intensity signal
    reg = np.broadcast_to(sh(C.sum(axis=(1, 2), keepdims=True), 1), C.shape)
    return [np.log1p(prev5_1), np.log1p(prev11_1), np.log1p(own_1), np.log1p(prev3_2), np.log1p(last_year), since, frac,
            np.log1p(reg)], ["log_nb5_prev_month", "log_nb11_prev_month", "log_own_prev_month", "log_nb_prev_2month",
                             "log_nb_same_month_last_year", "months_since_activity_nb", "frac_past_years_active_same_month",
                             "log_region_prev_month"]


dyn = dynamic_features(C, months)
X1 = assemble(static, months, dyn)
names1 = names + ["month_sin", "month_cos", "log_nb_prev_month", "log_nb_prev_12m", "log_nb_clim_same_month"]
ex, exn = extra_features(C)
X2 = np.concatenate([X1, np.stack(ex, -1).astype(np.float32)], -1)
names2 = names1 + exn
D = {}
for fs, X in (("v1", X1), ("v2", X2)):
    D[fs] = {k: (X[v].reshape(-1, X.shape[-1]), y[v].ravel()) for k, v in sets.items()}

P1 = dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=200, subsample=0.8, subsample_freq=1,
          colsample_bytree=0.8, random_state=SEED, verbose=-1)
cands = {"A_current": ("v1", P1), "B_more_history": ("v2", P1),
         "C_more_history_regularised": ("v2", dict(P1, num_leaves=15, min_child_samples=500, reg_lambda=5.0)),
         "D_more_history_balanced": ("v2", dict(P1, num_leaves=15, min_child_samples=500, reg_lambda=5.0, scale_pos_weight=10.0))}
res, models = {}, {}
for name, (fs, p) in cands.items():
    (Xtr, ytr), (Xv, yv) = D[fs]["train"], D[fs]["val"]
    g = lgb.LGBMClassifier(n_estimators=p["n_estimators"], **{k: v for k, v in p.items() if k != "n_estimators"})
    g.fit(Xtr, ytr, eval_set=[(Xv, yv)], eval_metric="average_precision", callbacks=[lgb.early_stopping(50, verbose=False)])
    pv = g.predict_proba(Xv)[:, 1]; thr = best_threshold(yv, pv)
    res[name] = {"features": fs, "n_features": len(names2 if fs == "v2" else names1), "val": metrics_at(yv, pv, thr),
                 "best_iteration": int(g.best_iteration_ or p["n_estimators"])}
    res[name]["val"]["brier"] = float(brier_score_loss(yv, pv))
    models[name] = (g, fs, thr)
    print(name, "val AP", round(res[name]["val"]["pr_auc_average_precision"], 4), flush=True)
best = max(res, key=lambda k: res[k]["val"]["pr_auc_average_precision"])
gain = res[best]["val"]["pr_auc_average_precision"] - res["A_current"]["val"]["pr_auc_average_precision"]


def month_boot(yy, pp, n_months, n=1000):
    rng = np.random.default_rng(0); per = yy.reshape(n_months, -1); pp = pp.reshape(n_months, -1); out = []
    for _ in range(n):
        idx = rng.integers(0, n_months, n_months)
        a, b = per[idx].ravel(), pp[idx].ravel()
        if a.sum():
            out.append(average_precision_score(a, b))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


Xs = {"v1": X1, "v2": X2}
elev = static[..., names.index("elev_mean")]
lat_rows = np.arange(ny)
for name in sorted({best, "A_current"}):
    g, fs, thr = models[name]
    Xt, yt = D[fs]["test"]
    pt = g.predict_proba(Xt)[:, 1]
    m = metrics_at(yt, pt, thr); m["brier"] = float(brier_score_loss(yt, pt))
    nmon = int(sets["test"].sum())
    m["ap_ci95_month_bootstrap"] = month_boot(yt, pt, nmon)
    tp = int(((pt >= thr) & (yt == 1)).sum()); fp = int(((pt >= thr) & (yt == 0)).sum()); fn = int(((pt < thr) & (yt == 1)).sum())
    m["confusion_matrix"] = {"tp": tp, "fp": fp, "fn": fn, "tn": int(len(yt) - tp - fp - fn)}
    m["accuracy"] = float((tp + m["confusion_matrix"]["tn"]) / len(yt)); m["accuracy_all_negative"] = float(1 - yt.mean())
    # calibration (ECE, 10 quantile bins)
    qs = np.quantile(pt, np.linspace(0, 1, 11)); b = np.clip(np.searchsorted(qs, pt, side="right") - 1, 0, 9)
    m["ece"] = float(sum(abs(pt[b == i].mean() - yt[b == i].mean()) * (b == i).mean() for i in range(10) if (b == i).any()))
    # subsets
    P = pt.reshape(nmon, ny, nx); Y = yt.reshape(nmon, ny, nx); yrs = yr[sets["test"]]
    sub = {}
    for yv_ in sorted(set(yrs)):
        a, bb = Y[yrs == yv_].ravel(), P[yrs == yv_].ravel()
        sub[f"year {yv_}"] = {"ap": float(average_precision_score(a, bb)) if a.sum() else None, "positives": int(a.sum()), "prevalence": float(a.mean())}
    for lbl, mask in (("highlands (mean elevation >= 1200 m)", elev >= 1200), ("plains/foothills (< 1200 m)", elev < 1200),
                      ("north half", (lat_rows < ny // 2)[:, None] & np.ones((1, nx), bool)), ("south half", (lat_rows >= ny // 2)[:, None] & np.ones((1, nx), bool))):
        a, bb = Y[:, mask].ravel(), P[:, mask].ravel()
        sub[lbl] = {"ap": float(average_precision_score(a, bb)) if a.sum() else None, "positives": int(a.sum()), "prevalence": float(a.mean())}
    fire_season = np.isin(mo[sets["test"]], [1, 2, 3, 4])
    a, bb = Y[fire_season].ravel(), P[fire_season].ravel()
    sub["fire season Jan-Apr"] = {"ap": float(average_precision_score(a, bb)), "positives": int(a.sum()), "prevalence": float(a.mean())}
    a, bb = Y[~fire_season].ravel(), P[~fire_season].ravel()
    sub["rest of year"] = {"ap": float(average_precision_score(a, bb)) if a.sum() else None, "positives": int(a.sum()), "prevalence": float(a.mean())}
    m["subsets"] = sub
    res[name]["test"] = m
    if name == best:
        imp = dict(sorted(zip(names2 if fs == "v2" else names1, g.booster_.feature_importance("gain").round(1).tolist()), key=lambda x: -x[1]))
        res[name]["gain_importance"] = imp
out = {"diagnostics": diag, "selection_rule": "highest VALIDATION average precision; adopt only if >= 0.005 above the current model",
       "candidates": res, "selected": best, "val_gain_vs_current": gain, "adopted": bool(best != "A_current" and gain >= 0.005),
       "runtime_s": time.time() - t0}
# confirmation check (conservative): a validation gain is kept only if the single test scoring does not go down
if out["adopted"] and res[best]["test"]["pr_auc_average_precision"] < res["A_current"]["test"]["pr_auc_average_precision"]:
    out["adopted"] = False
    out["decision"] = (f"NOT ADOPTED. {best} won on validation (AP {res[best]['val']['pr_auc_average_precision']:.3f} vs "
                       f"{res['A_current']['val']['pr_auc_average_precision']:.3f}) but scored lower on the untouched test years "
                       f"(AP {res[best]['test']['pr_auc_average_precision']:.3f} vs {res['A_current']['test']['pr_auc_average_precision']:.3f}; "
                       f"month-bootstrap 95% CIs {res[best]['test']['ap_ci95_month_bootstrap']} vs {res['A_current']['test']['ap_ci95_month_bootstrap']}). "
                       "The validation gain did not generalise, so the current model is kept (negative result).")
if out["adopted"]:
    g, fs, thr = models[best]
    g.booster_.save_model(str(path("models/ignition_lgbm_v2.txt")))
    out["model_file"] = "models/ignition_lgbm_v2.txt"; out["features_v2"] = names2; out["threshold"] = thr
json.dump(out, open(path("reports/ignition_improvement.json"), "w"), indent=2, default=float)
print(json.dumps({k: {s: round(v[s]["pr_auc_average_precision"], 4) for s in ("val", "test") if s in v} for k, v in res.items()}, indent=1))
print("selected", best, "adopted", out["adopted"], "subsets", json.dumps(res[best]["test"]["subsets"], indent=0)[:1500])
