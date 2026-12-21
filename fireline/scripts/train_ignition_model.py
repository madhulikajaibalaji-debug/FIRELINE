"""Fire-ACTIVITY likelihood model (ignition proxy) from NASA FIRMS VIIRS S-NPP detections.

WHAT IS PREDICTED: P(at least one nominal/high-confidence VIIRS vegetation-fire detection in a 0.01-degree
(~1.1 km) cell during a calendar month). This is a proxy for where fires start or burn, NOT verified ignition points:
hotspots are 375 m pixel centres seen at overpass times; cloud, canopy and small/short fires cause misses.

Data: data/raw/firms/*.csv (scripts/fetch_firms.py) + data/processed/regional_static.npz
(scripts/build_regional_features.py). Features (no future information in any row):
    static     elevation mean/std, slope, land-cover fractions (tree, shrub, grass, crop, built, bare, water)
    season     sin/cos of month
    history    log1p detections in the 3x3-cell neighbourhood in the previous month and previous 12 months;
               mean detections in the same calendar month in all PREVIOUS years (expanding climatology)
Split by TIME: train 2014-2021, validation 2022-2023 (model choice + threshold), test 2024-2026/09 (reported once).
Models: climatology-only baseline, logistic regression, LightGBM.
Outputs: models/ignition_lgbm.txt, models/ignition_model_card.json, reports/ignition_model_metrics.json,
         data/processed/ignition_prob.npz (12 monthly probability maps on the 64x64 AOI grid, for the dashboard).
    python scripts/train_ignition_model.py
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from scipy import ndimage
from fireline.config import path, load_config
from fireline.models.spread_ml import metrics_at, best_threshold

SEED = 42
STAT = None


def load_firms(bbox):
    files = sorted(path("data/raw/firms").glob("*.csv"))
    if not files:
        sys.exit("No FIRMS CSV in data/raw/firms. Set FIRMS_MAP_KEY and run scripts/fetch_firms.py first.")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    n0 = len(df)
    df = df.drop_duplicates(subset=["latitude", "longitude", "acq_date", "acq_time", "satellite"])
    conf = df["confidence"].astype(str).str.lower().str[0]
    keep = conf.isin(["n", "h"])
    if "type" in df:
        keep &= df["type"].fillna(0).astype(int) == 0          # 0 = presumed vegetation fire
    w, s, e, n = bbox
    keep &= df.longitude.between(w, e, inclusive="left") & df.latitude.between(s, n, inclusive="neither")
    df = df[keep].copy()
    df["acq_date"] = pd.to_datetime(df["acq_date"])
    q = {"raw_rows": int(n0), "after_dedup_conf_type_bbox": int(len(df)), "files": [f.name for f in files],
         "date_min": str(df.acq_date.min().date()), "date_max": str(df.acq_date.max().date()),
         "filter": "confidence in {nominal, high}; type == 0 (presumed vegetation fire); duplicates removed"}
    return df, q


def monthly_counts(df, bbox, res, months):
    w, s, e, n = bbox
    ny, nx = int(round((n - s) / res)), int(round((e - w) / res))
    r = ((n - df.latitude.values) / res).astype(int).clip(0, ny - 1)
    c = ((df.longitude.values - w) / res).astype(int).clip(0, nx - 1)
    mi = ((df.acq_date.dt.year - months[0].year) * 12 + df.acq_date.dt.month - months[0].month).values
    C = np.zeros((len(months), ny, nx), np.float32)
    np.add.at(C, (mi, r, c), 1)
    return C


def dynamic_features(C, months):
    k = np.ones((3, 3))
    nb = np.stack([ndimage.convolve(c, k, mode="constant") for c in C])
    prev1 = np.zeros_like(nb); prev1[1:] = nb[:-1]
    cs = np.cumsum(nb, 0)
    prev12 = np.zeros_like(nb)
    for i in range(len(months)):
        prev12[i] = cs[i - 1] - (cs[i - 13] if i >= 13 else 0) if i >= 1 else 0
    clim = np.zeros_like(nb)
    for i, m in enumerate(months):
        past = [j for j in range(i - 12, -1, -12)]
        if past:
            clim[i] = nb[past].mean(0)
    return np.log1p(prev1), np.log1p(prev12), np.log1p(clim)


def assemble(static, months, dyn):
    T = len(months); ny, nx, ns = static.shape
    mo = np.array([m.month for m in months])
    parts = [np.broadcast_to(static, (T, ny, nx, ns)),
             np.broadcast_to(np.sin(2 * np.pi * mo / 12)[:, None, None, None], (T, ny, nx, 1)),
             np.broadcast_to(np.cos(2 * np.pi * mo / 12)[:, None, None, None], (T, ny, nx, 1))] + [d[..., None] for d in dyn]
    return np.concatenate(parts, -1).astype(np.float32)


def aoi_static(L, names, cell_m):
    """Same 1 km-neighbourhood statistics computed on the 100 m AOI grid (moving window), so the model is applied at
    the scale it was trained on while still giving a 100 m map."""
    size = int(round(1100 / cell_m))
    f = lambda x: ndimage.uniform_filter(x.astype(float), size, mode="nearest")
    lc = np.rint(L["landcover"]).astype(int)
    z = L["elevation"]
    m = {"elev_mean": f(z), "elev_std": np.sqrt(np.maximum(f(z * z) - f(z) ** 2, 0)), "slope_mean": f(L["slope"])}
    for k, codes in {"tree": [10], "shrub": [20], "grass": [30], "crop": [40], "built": [50], "bare": [60], "water": [80, 90, 95]}.items():
        m[f"frac_{k}"] = f(np.isin(lc, codes))
    return np.stack([m[str(k)] for k in names], -1)


def main():
    cfg = load_config()
    R = np.load(path("data/processed/regional_static.npz"))
    bbox, res, names, static = tuple(R["bbox"]), float(R["res"]), list(R["names"]), R["X"]
    df, q = load_firms(bbox)
    months = list(pd.period_range("2013-01", df.acq_date.max().strftime("%Y-%m"), freq="M").to_timestamp())
    C = monthly_counts(df, bbox, res, months)
    dyn = dynamic_features(C, months)
    X = assemble(static, months, dyn)
    y = (C > 0).astype(int)
    feat_names = names + ["month_sin", "month_cos", "log_nb_prev_month", "log_nb_prev_12m", "log_nb_clim_same_month"]
    yr = np.array([m.year for m in months])
    sets = {"train": (yr >= 2014) & (yr <= 2021), "val": (yr >= 2022) & (yr <= 2023), "test": yr >= 2024}
    D = {k: (X[v].reshape(-1, X.shape[-1]), y[v].ravel()) for k, v in sets.items()}
    import lightgbm as lgb
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import brier_score_loss
    Xtr, ytr = D["train"]
    models = {}
    models["climatology"] = None
    models["logistic_regression"] = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(Xtr, ytr)
    models["lightgbm"] = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=200,
                                            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=SEED,
                                            verbose=-1).fit(Xtr, ytr, eval_X=D["val"][0], eval_y=D["val"][1], callbacks=[lgb.early_stopping(50, verbose=False)])
    ci = feat_names.index("log_nb_clim_same_month")

    def score(name, Xs):
        if name == "climatology":
            return Xs[:, ci]
        return models[name].predict_proba(Xs)[:, 1]
    results = {}
    for name in models:
        thr = best_threshold(D["val"][1], score(name, D["val"][0]))
        results[name] = {}
        for split in ("val", "test"):
            p = score(name, D[split][0]); yy = D[split][1]
            m = metrics_at(yy, p, thr)
            if name != "climatology":
                m["brier"] = float(brier_score_loss(yy, p))
            m["base_rate"] = float(yy.mean()); m["positives"] = int(yy.sum()); m["rows"] = int(len(yy))
            results[name][split] = m
    chosen = max(("logistic_regression", "lightgbm"), key=lambda k: results[k]["val"]["pr_auc_average_precision"])
    g = models["lightgbm"]
    imp = dict(sorted(zip(feat_names, g.booster_.feature_importance("gain").round(1).tolist()), key=lambda x: -x[1]))
    out = {"target": "P(>=1 nominal/high-confidence VIIRS S-NPP vegetation-fire detection in a 0.01 deg cell-month) - ignition/activity PROXY",
           "region_bbox": list(map(float, bbox)), "cell_deg": float(R["res"]),
           "data_quality": q, "split": {"train": "2014-2021", "validation": "2022-2023", "test": "2024-01..latest"},
           "features": feat_names, "results": results, "chosen_for_dashboard": chosen,
           "chosen_rule": "higher average precision on the VALIDATION years", "lightgbm_best_iteration": int(g.best_iteration_ or g.n_estimators),
           "lightgbm_gain_importance": imp, "seed": SEED,
           "caveats": ["hotspot labels are a proxy for fire activity, not ignition points",
                       "applied to the 64x64 AOI with 1 km moving-window features; within-km detail comes from terrain/land cover only",
                       "no weather features (ERA5-Land adapter not bundled); season enters via month only"]}
    path("reports").mkdir(exist_ok=True)
    json.dump(out, open(path("reports/ignition_model_metrics.json"), "w"), indent=2)
    g.booster_.save_model(str(path("models/ignition_lgbm.txt")))
    import joblib
    joblib.dump(models["logistic_regression"], path("models/ignition_logreg.joblib"))
    # ---- AOI monthly maps (history features from the most recent 12 months in the data) ----
    from fireline.data.build import load_grid
    grid, L = load_grid()
    S = aoi_static(L, names, grid.cell_m)
    H, W = grid.shape
    rr, cc = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    lonlat = np.array([grid.lonlat_of_cell(r, c) for r, c in zip(rr.ravel(), cc.ravel())])
    w_, s_, e_, n_ = bbox
    ri = ((n_ - lonlat[:, 1]) / res).astype(int).clip(0, static.shape[0] - 1)
    ci_ = ((lonlat[:, 0] - w_) / res).astype(int).clip(0, static.shape[1] - 1)
    last = len(months) - 1
    maps = np.zeros((12, H, W), np.float32)
    k = np.ones((3, 3))
    nb = np.stack([ndimage.convolve(c, k, mode="constant") for c in C])
    for mo in range(1, 13):
        # most recent month with this calendar month for prev-month / 12-month context, climatology over all years
        idx = max(i for i, m in enumerate(months) if m.month == mo)
        prev1 = np.log1p(nb[idx - 1]) if idx >= 1 else np.zeros_like(nb[0])
        prev12 = np.log1p(nb[max(0, idx - 12):idx].sum(0))
        clim = np.log1p(nb[[i for i, m in enumerate(months) if m.month == mo]].mean(0))
        dynf = np.stack([np.full(H * W, np.sin(2 * np.pi * mo / 12)), np.full(H * W, np.cos(2 * np.pi * mo / 12)),
                         prev1[ri, ci_], prev12[ri, ci_], clim[ri, ci_]], -1)
        Xa = np.concatenate([S.reshape(-1, len(names)), dynf], -1)
        p = models[chosen].predict_proba(Xa)[:, 1] if chosen == "logistic_regression" else g.predict_proba(Xa)[:, 1]
        maps[mo - 1] = p.reshape(H, W)
    np.savez_compressed(path("data/processed/ignition_prob.npz"), prob=maps, model=chosen,
                        note="P(VIIRS fire activity in the ~1 km neighbourhood during the month); ignition PROXY")
    card = {k: out[k] for k in ("target", "region_bbox", "split", "features", "chosen_for_dashboard", "caveats")}
    card["test_metrics_chosen"] = results[chosen]["test"]
    json.dump(card, open(path("models/ignition_model_card.json"), "w"), indent=2)
    print(json.dumps({k: {sp: {m: round(v, 4) if isinstance(v, float) else v for m, v in results[k][sp].items()} for sp in results[k]} for k in results}, indent=1))
    print("chosen:", chosen, "AOI map range (March):", float(maps[2].min()), float(maps[2].max()))


if __name__ == "__main__":
    main()
