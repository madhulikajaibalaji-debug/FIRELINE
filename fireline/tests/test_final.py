"""Tests for the final-pass features: forecast, area accounting + counterfactual, L4 optimiser, live session,
recommendations, alerts, FIRMS key handling, ignition-model plumbing, Hour-12 inspection, end-to-end."""
import json, os, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fireline.config import load_config
from fireline.data.build import load_grid
from fireline.sim.engine import Simulator, Weather, FUEL, BURNING, BURNED, WET, FIRELINE
from fireline.scenario import make_scenario
from fireline.runner import run_scenario
from fireline.forecast import ensemble_forecast
from fireline.accounting import area_breakdown, treated_mask, protected_mask
from fireline.optimiser import fleet_sweep, choose_min_fleet, pareto_front, enumerate_fleets
from fireline.agents import AgentManager
from fireline.live import IncidentSession
from fireline import recommend, alerts

CFG = load_config()
GRID, L = load_grid()
DEMO = dict(ignition=(40, 44), base_weather=dict(wind_ms=8.0, wind_from_deg=78.0, temp_c=25.0, rh_pct=21.0))


@pytest.fixture(scope="module")
def session():
    sc = make_scenario(L, CFG, 1, **DEMO, duration=30)
    S = IncidentSession(GRID, L, CFG, sc, "dynamic")
    S.step(9)
    return S


# ---------------- forecast ----------------
def test_forecast_probabilities_and_monotone_area(session):
    fc = session.forecast(members=8)
    hs = fc["horizons_min"]
    assert hs == [10, 30, 60, 120, 240]
    means = [fc["area"][h]["mean_ha"] for h in hs]
    assert all(b >= a - 1e-9 for a, b in zip(means, means[1:])), means
    for h in hs:
        p = fc["prob"][h]
        assert p.min() >= 0 and p.max() <= 1
        assert fc["area"][h]["p10_ha"] <= fc["area"][h]["mean_ha"] + 1e-9 <= fc["area"][h]["p90_ha"] + 2e-9
        assert fc["area"][h]["confidence"] in ("high", "medium", "low")
    # cells affected now are affected in every member at every horizon (burned cells never un-burn)
    now = np.isin(session.sim.state.state, (BURNING, BURNED))
    assert (fc["prob"][10][now] == 1).all()


def test_forecast_member0_matches_deterministic_simulator(session):
    fc = ensemble_forecast(session.sim, CFG, horizons_min=[60], members=1)
    s = session.sim.clone()
    for _ in range(6):
        s.step(session.sim.state.weather)
    det = np.isin(s.state.state, (BURNING, BURNED))
    assert np.array_equal(fc["prob"][60] == 1, det)


def test_forecast_does_not_mutate_live_state(session):
    before = session.sim.state.state.copy(); t = session.sim.state.t_min
    ensemble_forecast(session.sim, CFG, members=4)
    assert np.array_equal(before, session.sim.state.state) and session.sim.state.t_min == t


# ---------------- area accounting ----------------
def test_area_breakdown_no_double_counting():
    st = np.full((4, 4), FUEL, np.uint8); st[0, 0] = BURNING; st[0, 1] = BURNED; st[1, 1] = FIRELINE; st[2, 2] = WET
    cf = np.full((4, 4), BURNED, np.uint8)
    a = area_breakdown(st, 1.0, cf, treated_mask(st))
    assert a["burned_ha"] == 1 and a["burning_ha"] == 1 and a["affected_ha"] == 2
    assert a["treated_ha"] == 2
    assert a["protected_ha"] == 16 - 2 - 2          # treated cells are never counted as saved
    assert a["net_reduction_ha"] == 14


def test_counterfactual_is_matched_no_suppression_run():
    sc = make_scenario(L, CFG, 105)
    ref = run_scenario(GRID, L, CFG, sc, "no_suppression", record=False).metrics
    r = run_scenario(GRID, L, CFG, sc, "dynamic", record=True)
    assert r.metrics["counterfactual_affected_ha"] == ref["affected_ha"]
    assert r.frames_cf is not None and r.frames_cf.shape == r.frames_state.shape
    assert 0 <= r.metrics["protected_ha"] <= r.metrics["counterfactual_affected_ha"]
    assert r.metrics["affected_ha"] == r.metrics["burned_ha"] + r.metrics["burning_ha"]
    assert r.metrics["horizon_min"] == sc.duration_steps * 10


def test_protected_mask_cells_are_unburned_untreated_fuel():
    sc = make_scenario(L, CFG, 104)
    r = run_scenario(GRID, L, CFG, sc, "dynamic")
    tr = np.zeros(GRID.shape, bool)
    for f in r.frames_state:
        tr = treated_mask(f, tr)
    pm = protected_mask(r.frames_state[-1], r.frames_cf[-1], tr)
    assert (r.frames_state[-1][pm] == FUEL).all() and not (pm & tr).any()
    assert pm.sum() == r.metrics["protected_ha"]


# ---------------- L4 optimiser ----------------
def test_enumerate_fleets_count():
    assert len(list(enumerate_fleets({"crew": 3, "engine": 2, "helicopter": 1}))) == 4 * 3 * 2 - 1


def test_fleet_sweep_choice_meets_target_and_pareto(session):
    sw = fleet_sweep(session.sim.clone(), session.mgr, CFG, steps=6, what_if_extra=True)
    rows = sw["rows"]
    ch, best, need = choose_min_fleet(rows, 0.9)
    assert ch["protected_ha"] >= need - 1e-9 and not ch["what_if_extra"]
    full_cost = max(r["cost"] for r in rows if not r["what_if_extra"])
    assert ch["cost"] <= full_cost
    cheaper_ok = [r for r in rows if not r["what_if_extra"] and r["cost"] < ch["cost"] and r["protected_ha"] >= need - 1e-9]
    assert not cheaper_ok
    front = pareto_front([r for r in rows if not r["what_if_extra"]])
    for r in front:
        assert not any(o["cost"] <= r["cost"] and o["protected_ha"] >= r["protected_ha"] and
                       (o["cost"] < r["cost"] or o["protected_ha"] > r["protected_ha"]) for o in rows if not o["what_if_extra"])
    assert sum(1 for r in rows if r["what_if_extra"]) == 3


def test_sweep_does_not_mutate_live_session(session):
    snap = json.dumps(session.mgr.snapshot()); st = session.sim.state.state.copy()
    fleet_sweep(session.sim, session.mgr, CFG, steps=3)
    assert json.dumps(session.mgr.snapshot()) == snap and np.array_equal(st, session.sim.state.state)


def test_reserved_units_are_never_tasked():
    sc = make_scenario(L, CFG, 104)
    r = run_scenario(GRID, L, CFG, sc, "resource_optimised")
    assert r.l4_history, "L4 must record its fleet decision"
    active = r.l4_history[0]["fleet"]
    # count distinct units of each kind that received tasks: never more than the chosen fleet allows at that time
    tasked = {}
    for d in r.decisions:
        if d.get("agent") != "FLEET" and "reason" in d and d["t_min"] < (r.l4_history[1]["t_min"] if len(r.l4_history) > 1 else 1e9):
            tasked.setdefault(d["agent"][:3], set()).add(d["agent"])
    for kind, key in (("crew", "CRE"), ("engine", "ENG"), ("helicopter", "HEL")):
        assert len(tasked.get(key, ())) <= active[kind]
    assert r.metrics["units_deployed"] <= sum(sc.fleet.values())


def test_set_active_fleet():
    m = AgentManager(GRID, L, CFG, {"crew": 3, "engine": 2, "helicopter": 1})
    m.set_active_fleet({"crew": 1, "engine": 0, "helicopter": 1})
    assert sum(not a.reserved for a in m.agents) == 2 and all(not a.available for a in m.agents if a.reserved)


# ---------------- live session ----------------
def test_live_session_matches_batch_runner():
    sc = make_scenario(L, CFG, 104)
    r = run_scenario(GRID, L, CFG, sc, "dynamic", record=False).metrics
    S = IncidentSession(GRID, L, CFG, sc, "dynamic"); S.step(sc.duration_steps)
    k = S.kpis()
    assert k["affected_ha"] == r["affected_ha"] and k["protected_ha"] == r["protected_ha"]
    assert S.done


def test_weather_change_applies_to_strategy_and_counterfactual():
    sc = make_scenario(L, CFG, 1, **DEMO, duration=24)
    A = IncidentSession(GRID, L, CFG, sc, "dynamic"); B = IncidentSession(GRID, L, CFG, sc, "dynamic")
    A.step(6); B.step(6)
    B.set_weather(wind_from_deg=258.0, wind_ms=12.0)
    A.step(12); B.step(12)
    assert B.cf.state.weather.wind_from_deg == 258.0 and B.sim.state.weather.wind_from_deg == 258.0
    assert not np.array_equal(A.cf.state.state, B.cf.state.state)
    assert B.events and B.events[-1]["event"] == "weather change"


def test_projections_ordered(session):
    pj = session.projections([30, 120])
    assert [p["horizon_min"] for p in pj] == [30, 120]
    for p in pj:
        assert p["protected_ha"] <= p["without_suppression_ha"]


# ---------------- recommendations + alerts ----------------
def test_recommendations_are_evidence_backed(session):
    recs = recommend.build(session, session.forecast(members=6))
    assert recs and all({"title", "detail", "evidence", "priority"} <= set(r) for r in recs)
    assert any(r["kind"] == "forecast" for r in recs)


def test_alert_levels_from_forecast():
    lab, n = alerts.built_clusters(L)
    assert n > 0
    zero = {"horizons_min": [10, 30, 60, 120, 240], "prob": {h: np.zeros(GRID.shape) for h in [10, 30, 60, 120, 240]},
            "median_arrival_min": np.full(GRID.shape, np.nan)}
    assert alerts.evaluate_alerts(GRID, L, zero, 0.0) == []
    one = {"horizons_min": zero["horizons_min"], "prob": {h: np.ones(GRID.shape) for h in zero["horizons_min"]},
           "median_arrival_min": np.full(GRID.shape, 30.0)}
    al = alerts.evaluate_alerts(GRID, L, one, 0.0)
    assert len(al) == n and all(a["level"] == "EVACUATE" for a in al)
    assert all(a["cap"]["status"] == "Exercise" and "SIMULATION" in a["cap"]["note"] for a in al)


# ---------------- FIRMS key handling (never stored, never printed) ----------------
def test_fetch_firms_requires_key_and_never_prints_it(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "FIRMS_MAP_KEY"}
    envfile = ROOT / ".env"
    had = envfile.exists()
    if not had:
        p = subprocess.run([sys.executable, "scripts/fetch_firms.py", "--start", "2024-01-01", "--end", "2024-01-01"],
                           cwd=ROOT, env=env, capture_output=True, text=True)
        assert p.returncode != 0 and "FIRMS_MAP_KEY is not set" in (p.stderr + p.stdout)
    src = (ROOT / "scripts/fetch_firms.py").read_text()
    assert '"--key"' not in src and "print(key" not in src
    gi = (ROOT / ".gitignore").read_text()
    assert ".env" in gi


# ---------------- ignition model plumbing ----------------
def test_ignition_feature_builders_have_no_future_leakage():
    sys.path.insert(0, str(ROOT / "scripts"))
    import importlib
    tim = importlib.import_module("train_ignition_model")
    months = list(pd.period_range("2013-01", "2015-12", freq="M").to_timestamp())
    df = pd.DataFrame({"latitude": [11.995, 11.995], "longitude": [76.005, 76.005],
                       "acq_date": pd.to_datetime(["2014-03-10", "2015-03-02"])})
    C = tim.monthly_counts(df, (76, 11, 77, 12), 0.01, months)
    assert C.sum() == 2 and C[months.index(pd.Timestamp("2014-03-01")), 0, 0] == 1
    prev1, prev12, clim = tim.dynamic_features(C, months)
    i13, i14, i15 = (months.index(pd.Timestamp(f"{y}-03-01")) for y in (2013, 2014, 2015))
    assert clim[i13, 0, 0] == 0 and clim[i14, 0, 0] == 0          # 2014 climatology only sees 2013
    assert clim[i15, 0, 0] > 0                                     # 2015 sees 2014
    assert prev1[i14, 0, 0] == 0 and prev1[i14 + 1, 0, 0] > 0      # previous-month feature lags by one month


def test_ignition_map_if_trained():
    from fireline.models.ignition import load_ignition_map
    m = load_ignition_map()
    if m is None:
        pytest.skip("FIRMS ignition model not trained in this checkout (fallback = uniform ignitions)")
    assert m["prob"].shape == (12,) + GRID.shape and m["prob"].min() >= 0 and m["prob"].max() <= 1
    rep = json.load(open(ROOT / "reports/ignition_model_metrics.json"))
    assert rep["results"]["lightgbm"]["test"]["positives"] > 0


def test_burn_probability_accepts_ignition_weights():
    from fireline.vulnerability import burn_probability
    w = np.zeros(GRID.shape); w[40, 44] = 1.0
    bp, _ = burn_probability(GRID, L, CFG, Weather(8, 78, 25, 21), n_runs=3, steps=6, seed=0, ignition_weights=w)
    assert bp[40, 44] == 1.0


# ---------------- Hour-12 ----------------
def test_hour12_inspect_on_synthetic_points(tmp_path):
    lon, lat = 76.64, 11.40
    pd.DataFrame({"latitude": [lat, lat + 0.001], "longitude": [lon, lon], "acq_date": ["2024-03-01", "2024-03-02"],
                  "confidence": ["h", "n"]}).to_csv(tmp_path / "pts.csv", index=False)
    p = subprocess.run([sys.executable, str(ROOT / "scripts/hour12_inspect.py"), str(tmp_path)], cwd=tmp_path, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    rep = json.loads(p.stdout)
    assert rep["files"][0]["kind"] == "table" and isinstance(rep["files"][0]["point_column_mapping"], dict)


# ---------------- end-to-end ----------------
def test_end_to_end_all_strategies_same_scenario():
    sc = make_scenario(L, CFG, 110)
    res = {s: run_scenario(GRID, L, CFG, sc, s, record=False).metrics for s in
           ["no_suppression", "baseline", "risk_aware", "dynamic", "resource_optimised"]}
    cf = res["no_suppression"]["affected_ha"]
    for s, m in res.items():
        assert m["counterfactual_affected_ha"] == cf
        assert m["affected_ha"] <= cf + 1e-9 or s == "no_suppression"
    assert res["no_suppression"]["units_deployed"] == 0
