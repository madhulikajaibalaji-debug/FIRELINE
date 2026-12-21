"""Explainable AI + confidence for both learned models (reads saved models; never retrains or re-tunes).

For each model, on its held-out TEST data:
  - SHAP values (exact TreeSHAP via LightGBM pred_contrib): mean |SHAP| per feature, and mean signed SHAP for
    positive vs negative pixels/cells;
  - reliability (calibration) table: predicted probability bins vs observed frequency -> "prediction confidence";
  - threshold sweep: precision / recall / F1 by threshold, marking the threshold chosen on validation data.
Fire-activity model also: per-cell SHAP for the AOI March map (cell with the highest likelihood + AOI mean).
    python scripts/explain_models.py [--ndws /path/to/ndws] [--spread-samples 300]
Outputs: reports/explain_spread.json, reports/explain_ignition.json
"""
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import precision_recall_curve, average_precision_score

rng = np.random.default_rng(42)


def reliability(y, p, bins=10):
    edges = np.quantile(p, np.linspace(0, 1, bins + 1)); edges[-1] += 1e-9
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi)
        if m.sum():
            out.append({"p_lo": float(lo), "p_hi": float(hi), "mean_predicted": float(p[m].mean()),
                        "observed_rate": float(y[m].mean()), "n": int(m.sum())})
    ece = sum(abs(r["mean_predicted"] - r["observed_rate"]) * r["n"] for r in out) / len(y)
    return out, float(ece)


def sweep(y, p, chosen):
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr * rc / np.maximum(pr + rc, 1e-12)
    idx = np.unique(np.linspace(0, len(th) - 1, 60).astype(int))
    rows = [{"threshold": float(th[i]), "precision": float(pr[i]), "recall": float(rc[i]), "f1": float(f1[i])} for i in idx]
    j = int(np.nanargmax(f1[:-1]))
    return {"curve": rows, "chosen_on_validation": chosen,
            "best_f1_on_test_for_reference_only": {"threshold": float(th[j]), "f1": float(f1[j])},
            "note": "the operating threshold is the one chosen on validation; the test-optimal value is shown only to show the gap"}


def shap_summary(booster, X, y, names):
    C = booster.predict(X, pred_contrib=True)            # last column = expected value (bias)
    S = C[:, :-1]
    return {"base_value_logodds": float(C[:, -1].mean()),
            "mean_abs_shap": dict(sorted(zip(names, np.abs(S).mean(0).round(5).tolist()), key=lambda x: -x[1])),
            "mean_shap_positive": dict(zip(names, S[y == 1].mean(0).round(5).tolist())) if (y == 1).any() else {},
            "mean_shap_negative": dict(zip(names, S[y == 0].mean(0).round(5).tolist())),
            "n_explained": int(len(y)), "method": "TreeSHAP (LightGBM pred_contrib), log-odds units"}


def spread(a):
    import xarray as xr
    from fireline.models.spread_ml import make_features, FEATURES, ENV
    card = json.load(open(ROOT / "models/spread_model_card.json"))
    b = lgb.Booster(model_file=str(ROOT / "models/spread_lgbm.txt"))
    ds = xr.open_zarr(Path(a.ndws) / "test.zarr")
    n = min(a.spread_samples, ds.sizes["time"])
    arrs = {v: ds[v].isel(time=slice(0, n)).values for v in ENV + ["PrevFireMask", "FireMask"]}
    F, _ = make_features(arrs)
    y = arrs["FireMask"]; valid = y >= 0
    X, Y = F[valid], y[valid].astype(int)
    p = b.predict(X)
    rel, ece = reliability(Y, p)
    pos = np.nonzero(Y == 1)[0]; neg = np.nonzero(Y == 0)[0]
    pick = np.concatenate([rng.choice(pos, min(5000, len(pos)), replace=False), rng.choice(neg, 15000, replace=False)])
    out = {"model": "spread LightGBM (NDWS, 1 km next day)", "test_samples_used": n, "pixels": int(len(Y)),
           "ap_on_these_pixels": float(average_precision_score(Y, p)), "reliability": rel, "expected_calibration_error": ece,
           "threshold": sweep(Y, p, card.get("threshold")), "shap": shap_summary(b, X[pick], Y[pick], FEATURES),
           "note": "SHAP sample stratified 5k fire / 15k non-fire pixels from the first test samples"}
    json.dump(out, open(ROOT / "reports/explain_spread.json", "w"), indent=2)
    print("spread: ECE", round(ece, 4), "top SHAP", list(out["shap"]["mean_abs_shap"].items())[:5])


def ignition(a):
    import train_ignition_model as T
    from fireline.config import path
    R = np.load(path("data/processed/regional_static.npz"))
    bbox, res, names, static = tuple(R["bbox"]), float(R["res"]), list(R["names"]), R["X"]
    df, _ = T.load_firms(bbox)
    months = list(pd.period_range("2013-01", df.acq_date.max().strftime("%Y-%m"), freq="M").to_timestamp())
    C = T.monthly_counts(df, bbox, res, months)
    X = T.assemble(static, months, T.dynamic_features(C, months)); y = (C > 0).astype(int)
    rep = json.load(open(path("reports/ignition_model_metrics.json")))
    fn = rep["features"]
    yr = np.array([m.year for m in months])
    te = yr >= 2024
    Xt, yt = X[te].reshape(-1, X.shape[-1]), y[te].ravel()
    b = lgb.Booster(model_file=str(path("models/ignition_lgbm.txt")))
    p = b.predict(Xt)
    rel, ece = reliability(yt, p)
    pos = np.nonzero(yt == 1)[0]; neg = np.nonzero(yt == 0)[0]
    pick = np.concatenate([pos, rng.choice(neg, min(20000, len(neg)), replace=False)])
    out = {"model": "fire-activity LightGBM (FIRMS VIIRS, ~1 km, monthly)", "test_rows": int(len(yt)), "reliability": rel,
           "expected_calibration_error": ece, "threshold": sweep(yt, p, rep["results"]["lightgbm"]["test"]["threshold"]),
           "shap": shap_summary(b, Xt[pick], yt[pick], fn)}
    # AOI explanation for March (same features as the dashboard map)
    from fireline.data.build import load_grid
    grid, L = load_grid()
    S = T.aoi_static(L, names, grid.cell_m)
    H, W = grid.shape
    rr, cc = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    ll = np.array([grid.lonlat_of_cell(r, c) for r, c in zip(rr.ravel(), cc.ravel())])
    w_, s_, e_, n_ = bbox
    ri = ((n_ - ll[:, 1]) / res).astype(int).clip(0, static.shape[0] - 1); ci = ((ll[:, 0] - w_) / res).astype(int).clip(0, static.shape[1] - 1)
    from scipy import ndimage
    nb = np.stack([ndimage.convolve(c, np.ones((3, 3)), mode="constant") for c in C])
    mo = 3; idx = max(i for i, m in enumerate(months) if m.month == mo)
    dyn = np.stack([np.full(H * W, np.sin(2 * np.pi * mo / 12)), np.full(H * W, np.cos(2 * np.pi * mo / 12)),
                    np.log1p(nb[idx - 1])[ri, ci], np.log1p(nb[max(0, idx - 12):idx].sum(0))[ri, ci],
                    np.log1p(nb[[i for i, m in enumerate(months) if m.month == mo]].mean(0))[ri, ci]], -1)
    Xa = np.concatenate([S.reshape(-1, len(names)), dyn], -1)
    Ca = b.predict(Xa, pred_contrib=True)
    top = int(np.argmax(b.predict(Xa)))
    out["aoi_march"] = {"top_cell": {"row": top // W, "col": top % W, "probability": float(b.predict(Xa[top:top + 1])[0]),
                                     "shap": dict(zip(fn, Ca[top, :-1].round(4).tolist())), "base_value_logodds": float(Ca[top, -1])},
                        "mean_shap": dict(zip(fn, Ca[:, :-1].mean(0).round(4).tolist())),
                        "shap_maps_top3": {f: Ca[:, fn.index(f)].reshape(H, W).round(4).tolist()
                                           for f in list(out["shap"]["mean_abs_shap"])[:3]}}
    json.dump(out, open(path("reports/explain_ignition.json"), "w"), indent=2)
    print("ignition: ECE", round(ece, 5), "top SHAP", list(out["shap"]["mean_abs_shap"].items())[:5])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--ndws", default=None); ap.add_argument("--spread-samples", type=int, default=300)
    a = ap.parse_args()
    ignition(a)
    if a.ndws:
        spread(a)
