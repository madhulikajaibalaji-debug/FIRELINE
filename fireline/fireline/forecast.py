"""Short-range spread forecast from the PHYSICS simulator (10-minute, 100 m), with an ensemble for uncertainty.

This is NOT the NDWS machine-learning model (1 km, next-day). The two are kept separate on purpose:
    - forecast.py      : where will this incident be in 10/30/60/120/240 minutes?  (simulated, ensemble)
    - models/spread_ml : will a 1 km pixel burn tomorrow given today's fire?  (learned from observed data)

Each ensemble member starts from the CURRENT simulated state (including firelines and wet cells already placed) and
runs with NO further suppression. Members differ by perturbed inputs: wind speed (log-normal), wind direction
(normal), relative humidity (normal) and a log-normal multiplier on fuel base spread rate (parameter uncertainty).
Weather is held at the current (perturbed) value: the forecast does not see scripted future weather changes.

Outputs per horizon h:
    prob[h]      fraction of members in which each cell is burning or burned at t + h
    area[h]      affected area (ha) per member -> mean, P10, P90
    confidence   "high"/"medium"/"low" from the P10-P90 spread of NEW area relative to its mean (documented rule)
"""
from __future__ import annotations
import numpy as np

from fireline.sim.engine import Weather, BURNING, BURNED


def _member(sim, rng, F, w: Weather):
    s = sim.clone()
    mult = float(np.exp(rng.normal(0, F["r0_sd"])))
    s.L = dict(sim.L)
    s.L["r0"] = sim.L["r0"] * mult
    s._cache_key = None
    ww = Weather(wind_ms=max(0.0, w.wind_ms * float(np.exp(rng.normal(0, F["wind_speed_sd"])))),
                 wind_from_deg=(w.wind_from_deg + rng.normal(0, F["wind_dir_sd_deg"])) % 360,
                 temp_c=w.temp_c, rh_pct=float(np.clip(w.rh_pct + rng.normal(0, F["rh_sd_pct"]), 3, 100)))
    return s, ww, mult


def ensemble_forecast(sim, cfg, horizons_min=None, members=None, seed=0, weather: Weather | None = None):
    F = cfg["forecast"]
    horizons = list(horizons_min or F["horizons_min"])
    n = int(members or F["members"])
    step_min = cfg["grid"]["step_s"] / 60
    steps = [max(1, int(round(h / step_min))) for h in horizons]
    w0 = weather or sim.state.weather
    rng = np.random.default_rng(seed)
    cell_ha = sim.grid.cell_m ** 2 / 1e4
    now_aff = np.isin(sim.state.state, (BURNING, BURNED))
    H, W = sim.grid.shape
    prob = {h: np.zeros((H, W)) for h in horizons}
    areas = {h: [] for h in horizons}
    arrival = np.full((n, H, W), np.nan)
    t0 = sim.state.t_min
    for m in range(n):
        if m == 0:                       # member 0 = unperturbed (deterministic) forecast
            s, ww = sim.clone(), w0
        else:
            s, ww, _ = _member(sim, rng, F, w0)
        k = 0
        for i in range(1, max(steps) + 1):
            s.step(ww)
            while k < len(steps) and steps[k] == i:
                aff = np.isin(s.state.state, (BURNING, BURNED))
                prob[horizons[k]] += aff
                areas[horizons[k]].append(float(aff.sum() * cell_ha))
                k += 1
        a = s.state.arrival_min - t0
        a[now_aff] = np.nan
        a[a <= 0] = np.nan
        arrival[m] = a
    out = {"horizons_min": horizons, "members": n, "now_affected_ha": float(now_aff.sum() * cell_ha),
           "prob": {}, "area": {}, "deterministic_arrival_min": arrival[0],
           "median_arrival_min": np.nanmedian(np.where(np.isnan(arrival), np.inf, arrival), axis=0)}
    out["median_arrival_min"][~np.isfinite(out["median_arrival_min"])] = np.nan
    for h in horizons:
        p = prob[h] / n
        a = np.array(areas[h])
        new = a - out["now_affected_ha"]
        mean_new = float(new.mean())
        spread = float(np.percentile(new, 90) - np.percentile(new, 10))
        rel = spread / max(mean_new, 1.0)
        conf = "high" if rel < 0.5 else ("medium" if rel < 1.0 else "low")
        out["prob"][h] = p
        out["area"][h] = {"mean_ha": float(a.mean()), "p10_ha": float(np.percentile(a, 10)), "p90_ha": float(np.percentile(a, 90)),
                          "new_mean_ha": mean_new, "likely_ha": float((p >= 0.7).sum() * cell_ha),
                          "possible_ha": float(((p >= 0.3) & (p < 0.7)).sum() * cell_ha), "confidence": conf,
                          "rel_spread": round(rel, 3)}
    return out


def next_cells(forecast: dict, horizon_min: int, threshold=0.5, now_state=None):
    """Cells NOT burning/burned now that the ensemble says will be affected by the horizon with p >= threshold."""
    p = forecast["prob"][horizon_min]
    m = p >= threshold
    if now_state is not None:
        m &= ~np.isin(now_state, (BURNING, BURNED))
    return m
