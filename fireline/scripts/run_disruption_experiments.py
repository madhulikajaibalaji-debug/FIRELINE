"""12th-hour mission (THE WIND SHIFT): original vs dynamically adapted strategy under IDENTICAL disruptions.

For every evaluation scenario (seeds 100-129, the same as run_experiments.py) and strategy (L1 baseline, L3 dynamic,
L4 resource-optimised), the incident runs to the disruption step once; from that identical state it continues twice
with the same disruption (wind reversal, wind x1.5, failure of the most capable engaged unit, secondary ignition >=
1.5 km away): 'original' (stale plan) and 'adapted' (autonomous replanning). See fireline/disruption.py.

Paired differences (adapted - original): bootstrap 95% CI of the mean (2,000 resamples, seed 0) and the two-sided
Wilcoxon signed-rank test on the non-zero differences (scipy.stats.wilcoxon), as in run_experiments.py.
SIMULATED outcomes. python scripts/run_disruption_experiments.py [--n-eval 30] [--workers 4] [--at-step 18]
"""
import argparse, json, sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fireline.config import load_config, path
from fireline.data.build import load_grid
from fireline.scenario import make_scenario
from fireline.disruption import Disruption, run_disruption, run_until
from scripts.run_experiments import paired, boot_ci

STRATS = ["baseline", "dynamic", "resource_optimised"]
_G = {}


def _init(at_step):
    _G["cfg"] = load_config(); _G["grid"], _G["L"] = load_grid(); _G["at"] = at_step


def _run_seed(s):
    cfg, grid, L = _G["cfg"], _G["grid"], _G["L"]
    sc = make_scenario(L, cfg, s)
    d = Disruption(at_step=_G["at"], seed=s)
    rows = []
    for st in STRATS:
        pre = run_until(grid, L, cfg, sc, st, d.at_step)
        for mode in ("original", "adapted"):
            m = run_disruption(grid, L, cfg, sc, st, d, mode, pre)["metrics"]
            ev = m.pop("event")
            m.update(seed=s, wind_ms_before=ev["old_weather"]["wind_ms"], wind_ms_after=ev["new_weather"]["wind_ms"],
                     failed_unit=ev.get("failed_unit", {}).get("id"), secondary_ignition=str(ev.get("secondary_ignition")))
            rows.append(m)
    return rows


METRICS = ["affected_ha", "additional_affected_after_disruption_ha", "protected_ha", "water_after_disruption_l",
           "travel_after_disruption_km", "agent_h_after_disruption", "units_deployed", "resource_cost",
           "utilisation_after", "secondary_first_unit_min", "containment_time_min", "protected_per_cost"]
LOWER = {"affected_ha": True, "additional_affected_after_disruption_ha": True, "protected_ha": False,
         "water_after_disruption_l": True, "travel_after_disruption_km": True, "agent_h_after_disruption": True,
         "units_deployed": True, "resource_cost": True, "utilisation_after": False, "secondary_first_unit_min": True,
         "containment_time_min": True, "protected_per_cost": False}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n-eval", type=int, default=0); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--at-step", type=int, default=18)
    a = ap.parse_args()
    cfg = load_config()
    lo, hi = cfg["experiments"]["eval_seeds"]
    if a.n_eval:
        hi = lo + a.n_eval
    t0 = time.time()
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.at_step,)) as ex:
        rows = [r for rr in ex.map(_run_seed, range(lo, hi)) for r in rr]
    df = pd.DataFrame(rows)
    out = Path(path("results")); out.mkdir(exist_ok=True)
    df.to_csv(out / "disruption_experiments.csv", index=False)
    S = {"n_scenarios": int(hi - lo), "eval_seeds": [lo, hi], "disruption": Disruption(at_step=a.at_step).to_dict(),
         "definition": "original = pre-disruption plan on its stale picture (old weather, new fire known only after the "
                       "60-min dispatch delay, no fleet re-evaluation); adapted = immediate autonomous replanning "
                       "across all fronts. Identical physics, weather, failure and ignition.",
         "summary": {}, "paired_adapted_minus_original": {}, "replan_ms": {}, "checks": {}}
    for st in STRATS:
        for mode in ("original", "adapted"):
            d = df[(df.strategy == st) & (df["mode"] == mode)].sort_values("seed")
            S["summary"][f"{st}|{mode}"] = {m: {"mean": float(np.nanmean(d[m].astype(float))), "ci95": boot_ci(d[m].astype(float))} for m in METRICS}
        o = df[(df.strategy == st) & (df["mode"] == "original")].sort_values("seed").reset_index(drop=True)
        ad = df[(df.strategy == st) & (df["mode"] == "adapted")].sort_values("seed").reset_index(drop=True)
        mets = [m for m in METRICS if m not in ("secondary_first_unit_min", "containment_time_min")]
        S["paired_adapted_minus_original"][st] = paired(ad[mets].astype(float), o[mets].astype(float), mets, LOWER)
        rm = ad["replan_ms"].astype(float)
        S["replan_ms"][st] = {"median": float(rm.median()), "max": float(rm.max()), "mean": float(rm.mean())}
        S["checks"][st] = {"failed_unit_never_reused": bool((~df[df.strategy == st]["failed_unit_used_after"].astype(bool)).all()),
                           "secondary_reached_by_a_unit_original": int(o["secondary_first_unit_min"].notna().sum()),
                           "secondary_reached_by_a_unit_adapted": int(ad["secondary_first_unit_min"].notna().sum()),
                           "median_minutes_to_first_unit_on_secondary_original": float(o["secondary_first_unit_min"].median()),
                           "median_minutes_to_first_unit_on_secondary_adapted": float(ad["secondary_first_unit_min"].median())}
    S["runtime_s"] = time.time() - t0
    json.dump(S, open(out / "disruption_summary.json", "w"), indent=1, default=float)
    for st in STRATS:
        p = S["paired_adapted_minus_original"][st]
        print(st, "additional affected adapted-original:", round(p["additional_affected_after_disruption_ha"]["mean_diff"], 1),
              p["additional_affected_after_disruption_ha"]["ci95_mean_diff"], "p=", p["additional_affected_after_disruption_ha"]["wilcoxon_p"],
              "better/worse", p["additional_affected_after_disruption_ha"]["better"], p["additional_affected_after_disruption_ha"]["worse"],
              "replan ms", S["replan_ms"][st])
    print("runtime", round(S["runtime_s"]), "s")


if __name__ == "__main__":
    main()
