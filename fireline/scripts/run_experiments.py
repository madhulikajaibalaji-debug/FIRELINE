"""Paired evaluation: every strategy runs on the SAME scenarios (ignition, weather timeline, wind shift, fleet).
Each strategy run is paired with its matched no-suppression counterfactual (same ignition/weather/duration) so
protected area is measured, not assumed.

Step 1 (tuning): choose optimiser.asset_weight on tuning seeds only (never used for evaluation).
Step 2 (evaluation): all five strategies on evaluation seeds; bootstrap 95% CIs of means; paired Wilcoxon
signed-rank tests vs the baseline, and L4 vs L3; breakdown by weather / wind-shift / ignition-fuel condition.
python scripts/run_experiments.py [--n-eval 30] [--workers 4]
"""
import argparse, json, sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scipy.stats import wilcoxon
from fireline.config import load_config, path
from fireline.data.build import load_grid
from fireline.scenario import make_scenario
from fireline.runner import run_scenario
from fireline.optimiser import STRATEGIES

FUEL_NAME = {10: "tree", 20: "shrub", 30: "grass", 40: "crop"}
_G = {}


def _init(overrides):
    _G["cfg"] = load_config(overrides=overrides)
    _G["grid"], _G["L"] = load_grid()


def _run_seed(s):
    cfg, grid, L = _G["cfg"], _G["grid"], _G["L"]
    sc = make_scenario(L, cfg, s)
    r0, c0 = sc.ignitions[0]
    w = sc.weather[0]
    cond = {"wind_class": "strong (>=7 m/s)" if w["wind_ms"] >= 7 else "moderate (<7 m/s)",
            "shift": "wind shift" if "shift" in sc.notes else "steady wind",
            "dryness": "very dry (RH<20%)" if w["rh_pct"] < 20 else "dry (RH>=20%)",
            "ignition_fuel": FUEL_NAME.get(int(round(L["landcover"][r0, c0])), "other")}
    rows = []
    for st in STRATEGIES:
        m = run_scenario(grid, L, cfg, sc, st, record=False).metrics
        rows.append({"scenario": sc.id, "seed": s, "strategy": st, "notes": sc.notes, **w, **cond, **m})
    # ablation: hazard-aware routing switched off (same scenario)
    import copy
    c0 = copy.deepcopy(cfg); c0["agents"]["route_safety_min"] = 0
    for st in ("baseline", "dynamic"):
        m = run_scenario(grid, L, c0, sc, st, record=False).metrics
        rows.append({"scenario": sc.id, "seed": s, "strategy": st + "__no_route_safety", "notes": sc.notes, **w, **cond, **m})
    return rows


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 2:
        return [float("nan")] * 2
    rng = np.random.default_rng(seed)
    means = rng.choice(x, (n, len(x)), replace=True).mean(1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def paired(d, ref, metrics, lower_better):
    res = {}
    for m in metrics:
        diff = (d[m] - ref[m]).values
        diff = diff[np.isfinite(diff)]
        nz = diff[diff != 0]
        p = float(wilcoxon(nz).pvalue) if len(nz) >= 6 else float("nan")
        better = (diff < 0) if lower_better[m] else (diff > 0)
        worse = (diff > 0) if lower_better[m] else (diff < 0)
        res[m] = {"mean_diff": float(diff.mean()), "median_diff": float(np.median(diff)), "ci95_mean_diff": boot_ci(diff),
                  "better": int(better.sum()), "worse": int(worse.sum()), "ties": int((diff == 0).sum()), "wilcoxon_p": p,
                  "direction": "lower is better" if lower_better[m] else "higher is better"}
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n-eval", type=int, default=0); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    cfg = load_config(); grid, L = load_grid()
    E = cfg["experiments"]
    t0 = time.time()
    from fireline.runner import run_scenario as rs
    tune = []
    for w in [0.0, 2.0, 5.0, 15.0]:
        c2 = load_config(overrides={"optimiser": {"asset_weight": w}})
        b = [rs(grid, L, c2, make_scenario(L, c2, s), "dynamic", record=False, counterfactual=False).metrics for s in range(*E["tuning_seeds"])]
        tune.append({"asset_weight": w, "mean_affected_ha": float(np.mean([m["affected_ha"] for m in b])),
                     "mean_exposed_built": float(np.mean([m["exposed_built_cells"] for m in b]))})
    tdf = pd.DataFrame(tune)
    best = float(tdf.sort_values(["mean_affected_ha", "mean_exposed_built"]).iloc[0]["asset_weight"])
    print("tuning:\n", tdf.to_string(index=False), "\nchosen asset_weight =", best, flush=True)
    lo, hi = E["eval_seeds"]
    if a.n_eval:
        hi = lo + a.n_eval
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=({"optimiser": {"asset_weight": best}},)) as ex:
        rows = [r for rr in ex.map(_run_seed, range(lo, hi)) for r in rr]
    df = pd.DataFrame(rows)
    dur = cfg["scenario"]["duration_steps"] * cfg["grid"]["step_s"] / 60
    df["containment_time_min_censored"] = df["containment_time_min"].fillna(dur)   # not contained -> horizon (censored)
    out = path("results"); out.mkdir(exist_ok=True)
    df.to_csv(out / "experiments.csv", index=False)
    lower = {"affected_ha": True, "burned_ha": True, "protected_ha": False, "containment_time_min_censored": True,
             "exposed_built_cells": True, "water_l": True, "fireline_m": True, "agent_active_h": True, "travel_km": True,
             "units_deployed": True, "resource_cost": True, "protected_per_cost": False, "treated_ha": True}
    metrics = list(lower)
    S = {"n_scenarios": int(hi - lo), "eval_seeds": [lo, hi], "asset_weight": best, "tuning": tune,
         "horizon_min": dur, "strategies": {}, "summary": {}, "paired_tests": {}, "by_condition": []}
    for st in STRATEGIES:
        d = df[df.strategy == st]
        S["strategies"][st] = {m: {"median": float(d[m].median()), "q25": float(d[m].quantile(.25)), "q75": float(d[m].quantile(.75)),
                                   "mean": float(d[m].mean()), "ci95_mean": boot_ci(d[m])} for m in metrics}
        S["strategies"][st]["contained_fraction"] = float(d["contained"].mean())
        S["summary"][st] = {m: f"{d[m].mean():.1f} [{boot_ci(d[m])[0]:.1f}, {boot_ci(d[m])[1]:.1f}]" for m in
                            ["affected_ha", "protected_ha", "units_deployed", "resource_cost", "water_l", "agent_active_h", "travel_km"]}
        S["summary"][st]["contained_share"] = f"{d['contained'].mean():.2f}"
    base = df[df.strategy == "baseline"].set_index("seed")
    for st in ["risk_aware", "dynamic", "resource_optimised"]:
        S["paired_tests"][f"{st}_vs_baseline"] = paired(df[df.strategy == st].set_index("seed"), base, metrics, lower)
    S["paired_tests"]["resource_optimised_vs_dynamic"] = paired(df[df.strategy == "resource_optimised"].set_index("seed"),
                                                                df[df.strategy == "dynamic"].set_index("seed"), metrics, lower)
    S["ablation_route_safety"] = {}
    for st in ("baseline", "dynamic"):
        on = df[df.strategy == st].set_index("seed"); off = df[df.strategy == st + "__no_route_safety"].set_index("seed")
        S["ablation_route_safety"][st] = {"with_safety_mean": {m: float(on[m].mean()) for m in ["affected_ha", "travel_km", "agent_active_h"]},
                                          "without_safety_mean": {m: float(off[m].mean()) for m in ["affected_ha", "travel_km", "agent_active_h"]},
                                          "paired_on_minus_off": paired(on, off, ["affected_ha", "travel_km", "agent_active_h"], lower)}
    S["ablation_route_safety"]["dynamic_vs_baseline_without_safety"] = paired(
        df[df.strategy == "dynamic__no_route_safety"].set_index("seed"), df[df.strategy == "baseline__no_route_safety"].set_index("seed"),
        ["affected_ha", "protected_ha"], lower)
    for cond in ["wind_class", "shift", "dryness", "ignition_fuel"]:
        for val, g in df.groupby(cond):
            row = {"condition": cond, "value": val, "n_scenarios": int(g.seed.nunique())}
            for st in STRATEGIES:
                gg = g[g.strategy == st]
                row[f"{st}: affected"] = round(float(gg.affected_ha.mean()), 1)
                if st != "no_suppression":
                    row[f"{st}: protected"] = round(float(gg.protected_ha.mean()), 1)
            S["by_condition"].append(row)
    S["runtime_s"] = time.time() - t0
    json.dump(S, open(out / "experiments_summary.json", "w"), indent=2, default=float)
    print(pd.DataFrame(S["summary"]).T.to_string())
    for k, v in S["paired_tests"].items():
        print(k, {m: (round(r["mean_diff"], 1), r["better"], r["worse"], round(r["wilcoxon_p"], 4)) for m, r in v.items()})
    print(f"runtime {S['runtime_s']:.0f}s")


if __name__ == "__main__":
    main()
