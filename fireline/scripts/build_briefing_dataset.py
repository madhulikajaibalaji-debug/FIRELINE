"""Build the incident-briefing instruction dataset used with Adaption AI (text, SIMULATED source).

Each row = one incident snapshot from the Fireline simulator (random ignition / fire-season weather / fleet, stepped
to a random time with the L3 planner, ensemble forecast, recommendations, simulated alerts):
    prompt      = facts_to_prompt(facts)     (numbers from the simulation)
    completion  = template_briefing(facts)   (deterministic reference briefing)
Splits by SEED RANGE so nothing leaks: train seeds 1000-1239 (uploaded to Adaption), holdout seeds 2000-2039
(never uploaded; used to evaluate Adaption-generated briefings). Experiment seeds 0-9 / 100-129 are not used.
    python scripts/build_briefing_dataset.py [--n-train 240] [--n-holdout 40]
"""
import argparse, json, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd

_G = {}


def _init():
    from fireline.config import load_config
    from fireline.data.build import load_grid
    _G["cfg"] = load_config(); _G["grid"], _G["L"] = load_grid()


def _row(args):
    seed, split = args
    from fireline.scenario import make_scenario
    from fireline.live import IncidentSession
    from fireline import recommend, alerts
    from fireline.briefing import incident_facts, facts_to_prompt, template_briefing
    cfg, grid, L = _G["cfg"], _G["grid"], _G["L"]
    rng = np.random.default_rng(seed)
    fleet = {"crew": int(rng.integers(1, 5)), "engine": int(rng.integers(0, 3)), "helicopter": int(rng.integers(0, 2))}
    sc = make_scenario(L, cfg, seed, fleet=fleet, duration=48)
    S = IncidentSession(grid, L, cfg, sc, "dynamic")
    S.step(int(rng.integers(6, 30)))
    fc = S.forecast(members=8, seed=seed)
    recs = recommend.build(S, fc)
    al = alerts.evaluate_alerts(grid, L, fc, S.sim.state.t_min, S.sim.state.state)
    f = incident_facts(S, fc, recs, al)
    return {"id": f"brief-{seed}", "split": split, "seed": seed, "data_type": "simulated (Fireline physics + forecast)",
            "prompt": facts_to_prompt(f), "completion": template_briefing(f), "facts_json": json.dumps(f)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n-train", type=int, default=240); ap.add_argument("--n-holdout", type=int, default=40)
    ap.add_argument("--workers", type=int, default=4); a = ap.parse_args()
    jobs = [(s, "train") for s in range(1000, 1000 + a.n_train)] + [(s, "holdout") for s in range(2000, 2000 + a.n_holdout)]
    with ProcessPoolExecutor(a.workers, initializer=_init) as ex:
        rows = list(ex.map(_row, jobs))
    df = pd.DataFrame(rows)
    out = Path(__file__).resolve().parents[1] / "data/processed/adaption"
    out.mkdir(parents=True, exist_ok=True)
    df[df.split == "train"].drop(columns=["facts_json"]).to_csv(out / "briefing_train.csv", index=False)
    df[df.split == "holdout"].to_csv(out / "briefing_holdout.csv", index=False)
    print(f"train {int((df.split=='train').sum())} rows, holdout {int((df.split=='holdout').sum())} rows -> {out}")


if __name__ == "__main__":
    main()
