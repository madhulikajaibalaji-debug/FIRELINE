"""Resource-efficiency experiments (12th-hour task 4): simple (L1 baseline) vs smart (L3 dynamic) dispatch.

1. EQUAL BUDGET: both strategies get the same fleet, for six fleet sizes of increasing relative cost, on the same 30
   evaluation scenarios (seeds 100-129). Paired comparison per fleet.
2. EQUAL PROTECTION TARGET: for each scenario the target is 80 % of the protected area that L1 reaches with the full
   fleet; for each strategy we take the cheapest fleet (of the six) that reaches it and compare that cost (paired).
3. CONDITIONS: results split by wind class and ignition fuel.
4. PARETO: mean protected area vs resource cost (fleet available) for both strategies.
Statistics: bootstrap 95% CI of the mean paired difference (2,000 resamples) and two-sided Wilcoxon signed-rank test
on non-zero differences. SIMULATED outcomes.  python scripts/run_budget_experiments.py [--workers 4]
"""
import argparse, json, sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fireline.config import load_config, path
from fireline.data.build import load_grid
from fireline.scenario import make_scenario
from fireline.runner import run_scenario
from fireline.accounting import resource_cost
from scripts.run_experiments import paired, boot_ci, FUEL_NAME

FLEETS = [{"crew": 1, "engine": 0, "helicopter": 0}, {"crew": 2, "engine": 0, "helicopter": 0},
          {"crew": 2, "engine": 1, "helicopter": 0}, {"crew": 3, "engine": 1, "helicopter": 0},
          {"crew": 3, "engine": 2, "helicopter": 0}, {"crew": 3, "engine": 2, "helicopter": 1}]
STRATS = ["baseline", "dynamic"]
_G = {}


def _init():
    _G["cfg"] = load_config(); _G["grid"], _G["L"] = load_grid()


def _run(s):
    cfg, grid, L = _G["cfg"], _G["grid"], _G["L"]
    rows = []
    base = make_scenario(L, cfg, s)
    r0, c0 = base.ignitions[0]; w = base.weather[0]
    cond = {"wind_class": "strong (>=7 m/s)" if w["wind_ms"] >= 7 else "moderate (<7 m/s)",
            "ignition_fuel": FUEL_NAME.get(int(round(L["landcover"][r0, c0])), "other")}
    for fi, f in enumerate(FLEETS):
        sc = make_scenario(L, cfg, s, fleet=f)
        for st in STRATS:
            m = run_scenario(grid, L, cfg, sc, st, record=False).metrics
            rows.append({"seed": s, "fleet_id": fi, "fleet": f"{f['crew']}C/{f['engine']}E/{f['helicopter']}H",
                         "budget_cost": resource_cost(f, cfg), "strategy": st, **cond,
                         **{k: m[k] for k in ("affected_ha", "protected_ha", "water_l", "units_deployed", "travel_km",
                                              "agent_active_h", "containment_time_min", "resource_cost", "contained")}})
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--n-eval", type=int, default=0)
    a = ap.parse_args()
    cfg = load_config(); lo, hi = cfg["experiments"]["eval_seeds"]
    if a.n_eval:
        hi = lo + a.n_eval
    t0 = time.time()
    with ProcessPoolExecutor(a.workers, initializer=_init) as ex:
        df = pd.DataFrame([r for rr in ex.map(_run, range(lo, hi)) for r in rr])
    df["containment_time_min_censored"] = df["containment_time_min"].fillna(480.0)
    df.to_csv(path("results/budget_experiments.csv"), index=False)
    mets = ["affected_ha", "protected_ha", "water_l", "units_deployed", "travel_km", "agent_active_h", "containment_time_min_censored"]
    lower = {"affected_ha": True, "protected_ha": False, "water_l": True, "units_deployed": True, "travel_km": True,
             "agent_active_h": True, "containment_time_min_censored": True}
    S = {"n_scenarios": int(hi - lo), "fleets": FLEETS, "equal_budget": {}, "pareto": {}, "by_condition": {}}
    for fi, f in enumerate(FLEETS):
        b = df[(df.fleet_id == fi) & (df.strategy == "baseline")].sort_values("seed").reset_index(drop=True)
        d = df[(df.fleet_id == fi) & (df.strategy == "dynamic")].sort_values("seed").reset_index(drop=True)
        S["equal_budget"][b.fleet[0]] = {"budget_cost": float(b.budget_cost[0]),
                                         "means": {st: {m: float(x[m].mean()) for m in mets} for st, x in (("baseline", b), ("dynamic", d))},
                                         "paired_dynamic_minus_baseline": paired(d[mets], b[mets], mets, lower)}
    for st in STRATS:
        x = df[df.strategy == st].groupby("fleet_id").agg(budget_cost=("budget_cost", "first"), protected_ha=("protected_ha", "mean"),
                                                          affected_ha=("affected_ha", "mean"), water_l=("water_l", "mean"))
        S["pareto"][st] = x.reset_index().to_dict("records")
    # equal protection target
    full = len(FLEETS) - 1
    tgt = df[(df.fleet_id == full) & (df.strategy == "baseline")].set_index("seed")["protected_ha"] * 0.8
    need = {}
    for st in STRATS:
        out = []
        for s in sorted(df.seed.unique()):
            x = df[(df.seed == s) & (df.strategy == st)].sort_values("budget_cost")
            ok = x[x.protected_ha >= tgt[s] - 1e-9]
            out.append({"seed": s, "min_cost": float(ok.budget_cost.iloc[0]) if len(ok) else float("nan"),
                        "units": int(ok.units_deployed.iloc[0]) if len(ok) else -1, "reached": bool(len(ok))})
        need[st] = pd.DataFrame(out)
    both = need["baseline"].reached & need["dynamic"].reached
    diff = (need["dynamic"].min_cost - need["baseline"].min_cost)[both]
    from scipy.stats import wilcoxon
    nz = diff[diff != 0]
    S["equal_protection_target"] = {
        "target": "80% of the protected area L1 reaches with the full fleet (per scenario)",
        "scenarios_target_reached": {st: int(need[st].reached.sum()) for st in STRATS},
        "mean_min_cost": {st: float(need[st].min_cost[both].mean()) for st in STRATS},
        "paired_cost_dynamic_minus_baseline": {"mean": float(diff.mean()), "ci95": boot_ci(diff.values),
                                               "cheaper": int((diff < 0).sum()), "dearer": int((diff > 0).sum()), "same": int((diff == 0).sum()),
                                               "wilcoxon_p": float(wilcoxon(nz).pvalue) if len(nz) >= 6 else float("nan")}}
    for cond in ("wind_class", "ignition_fuel"):
        x = df[df.fleet_id == full].pivot_table(index=cond, columns="strategy", values=["affected_ha", "protected_ha"], aggfunc="mean")
        x.columns = [f"{a}|{b}" for a, b in x.columns]
        S["by_condition"][cond] = x.round(1).reset_index().to_dict("records")
    S["runtime_s"] = time.time() - t0
    json.dump(S, open(path("results/budget_summary.json"), "w"), indent=1, default=float)
    for k, v in S["equal_budget"].items():
        p = v["paired_dynamic_minus_baseline"]["affected_ha"]
        print(k, "affected dyn-base", round(p["mean_diff"], 1), [round(c, 1) for c in p["ci95_mean_diff"]], "p", round(p["wilcoxon_p"], 4), p["better"], p["worse"])
    print(json.dumps(S["equal_protection_target"], indent=1)); print("runtime", round(S["runtime_s"]))


if __name__ == "__main__":
    main()
