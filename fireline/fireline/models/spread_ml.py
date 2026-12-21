"""Next-day fire spread model trained on the Next Day Wildfire Spread (NDWS) dataset (Huot et al., 2022).

Scale: NDWS is 1 km, daily, United States. This model is a validated predictive component at THAT scale.
It is NOT resampled onto the 100 m / 10-minute simulator grid (see docs/METHODS.md, resolution management).
Models compared (deliberately few): persistence (floor), logistic regression (simple baseline), LightGBM (primary).
"""
from __future__ import annotations
import numpy as np
from scipy import ndimage

ENV = ["elevation", "th", "vs", "tmmn", "tmmx", "sph", "pr", "pdsi", "NDVI", "population", "erc"]
FEATURES = ENV + ["prev_fire", "fire_3x3_max", "fire_5x5_mean", "fire_9x9_mean", "upwind_fire", "dist_to_fire_km"]


def _upwind(prev: np.ndarray, th: np.ndarray) -> np.ndarray:
    """Fraction of fire in the 3x3 window centred 2 km UPWIND of each pixel (wind direction 'th' = FROM, degrees)."""
    out = np.zeros_like(prev)
    m3 = ndimage.uniform_filter(prev, size=(1, 3, 3), mode="constant")
    for i in range(prev.shape[0]):
        d = np.radians(np.nanmean(th[i]))
        dx, dy = int(round(2 * np.sin(d))), int(round(-2 * np.cos(d)))  # upwind offset: col +east, row +south
        out[i] = np.roll(np.roll(m3[i], -dy, axis=0), -dx, axis=1)
    return out


EXTRA_V2 = ["fire_17x17_mean", "upwind_fire_1km", "upwind_fire_3km", "downwind_fire_2km", "wind_x_fire5",
            "elev_rel_fire", "terrain_slope", "ndvi_3x3", "erc_x_fire5", "fire_area_sample"]
FEATURES_V2 = FEATURES + EXTRA_V2


def _shift_dir(m3, th_mean, km):
    d = np.radians(th_mean)
    dx, dy = int(round(km * np.sin(d))), int(round(-km * np.cos(d)))
    return np.roll(np.roll(m3, -dy, axis=0), -dx, axis=1)


def make_features(ds_arrays: dict, version: str = "v1") -> tuple[np.ndarray, list]:
    """ds_arrays: name -> (N, 64, 64). Returns (N, 64, 64, F) float32. version 'v2' adds EXTRA_V2 (feature
    engineering round of the 12th-hour improvement task; selected on the eval split only)."""
    F, names = _features_v1(ds_arrays)
    if version == "v1":
        return F, names
    prev = F[..., FEATURES.index("prev_fire")]
    f5 = F[..., FEATURES.index("fire_5x5_mean")]
    th = ds_arrays["th"]; vs = np.nan_to_num(ds_arrays["vs"].astype(np.float32))
    elev = np.nan_to_num(ds_arrays["elevation"].astype(np.float32))
    m3 = ndimage.uniform_filter(prev, size=(1, 3, 3), mode="constant")
    up1, up3, dn2 = np.zeros_like(prev), np.zeros_like(prev), np.zeros_like(prev)
    for i in range(prev.shape[0]):
        t = float(np.nanmean(th[i]))
        up1[i] = _shift_dir(m3[i], t, 1); up3[i] = _shift_dir(m3[i], t, 3); dn2[i] = _shift_dir(m3[i], t + 180, 2)
    num = ndimage.uniform_filter(prev * elev, size=(1, 5, 5), mode="constant")
    den = ndimage.uniform_filter(prev, size=(1, 5, 5), mode="constant")
    elev_rel = np.where(den > 0, elev - num / np.maximum(den, 1e-6), 0.0)
    gy = ndimage.sobel(elev, axis=1); gx = ndimage.sobel(elev, axis=2)
    extra = [ndimage.uniform_filter(prev, size=(1, 17, 17), mode="constant"), up1, up3, dn2, vs * f5,
             elev_rel.astype(np.float32), np.hypot(gx, gy) / 8000.0,
             ndimage.uniform_filter(np.nan_to_num(ds_arrays["NDVI"].astype(np.float32)), size=(1, 3, 3), mode="nearest"),
             np.nan_to_num(ds_arrays["erc"].astype(np.float32)) * f5,
             np.broadcast_to(prev.mean(axis=(1, 2), keepdims=True), prev.shape)]
    return np.concatenate([F, np.stack(extra, axis=-1).astype(np.float32)], axis=-1), FEATURES_V2


def _features_v1(ds_arrays: dict) -> tuple[np.ndarray, list]:
    prev = np.clip(ds_arrays["PrevFireMask"], 0, 1).astype(np.float32)   # -1 (unknown) treated as no fire
    feats = [np.nan_to_num(ds_arrays[k].astype(np.float32)) for k in ENV]
    feats.append(prev)
    feats.append(ndimage.maximum_filter(prev, size=(1, 3, 3), mode="constant"))
    feats.append(ndimage.uniform_filter(prev, size=(1, 5, 5), mode="constant"))
    feats.append(ndimage.uniform_filter(prev, size=(1, 9, 9), mode="constant"))
    feats.append(_upwind(prev, ds_arrays["th"]))
    dist = np.empty_like(prev)
    for i in range(prev.shape[0]):
        dist[i] = ndimage.distance_transform_edt(prev[i] == 0) if prev[i].any() else 64.0
    feats.append(np.minimum(dist, 64.0))
    return np.stack(feats, axis=-1), FEATURES


def metrics_at(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score
    yhat = p >= thr
    tp = int((yhat & (y == 1)).sum()); fp = int((yhat & (y == 0)).sum()); fn = int((~yhat & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    return {"pr_auc_average_precision": float(average_precision_score(y, p)), "roc_auc": float(roc_auc_score(y, p)),
            "threshold": float(thr), "precision": prec, "recall": rec, "f1": f1, "iou": iou, "dice": f1,
            "predicted_to_observed_area_ratio": float(yhat.sum() / max((y == 1).sum(), 1)),
            "n_pixels": int(len(y)), "n_fire_pixels": int((y == 1).sum())}


def best_threshold(y, p):
    from sklearn.metrics import precision_recall_curve
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr * rc / np.maximum(pr + rc, 1e-12)
    i = int(np.nanargmax(f1[:-1])) if len(th) else 0
    return float(th[i]) if len(th) else 0.5
