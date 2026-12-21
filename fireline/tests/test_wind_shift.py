"""12th-hour mission THE WIND SHIFT: operational constraints and adaptation (fireline/disruption.py, live.py)."""
import sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fireline.config import load_config
from fireline.data.build import load_grid
from fireline.sim.engine import BURNING, BURNED
from fireline.scenario import make_scenario
from fireline.live import IncidentSession
from fireline.disruption import Disruption, run_disruption, run_until, new_weather
from fireline.optimiser import fire_fronts, make_strategy
from fireline.agents import AgentManager

CFG = load_config()
GRID, L = load_grid()
DEMO = dict(ignition=(40, 44), base_weather=dict(wind_ms=6.0, wind_from_deg=78.0, temp_c=25.0, rh_pct=25.0))


@pytest.fixture(scope="module")
def disrupted():
    sc = make_scenario(L, CFG, 1, **DEMO, duration=30)
    S = IncidentSession(GRID, L, CFG, sc, "dynamic")
    S.step(10)
    before = {"t": S.t, "burnt": np.isin(S.sim.state.state, (BURNING, BURNED)).copy(),
              "units": len(S.mgr.agents), "pos": {a.id: (a.r, a.c) for a in S.mgr.agents},
              "water": sum(a.water_used_l for a in S.mgr.agents), "travel": sum(a.travel_m for a in S.mgr.agents),
              "wind": S.current_weather().to_dict()}
    R = S.disrupt(Disruption(wind_speed_factor=1.5, seed=1))
    return S, before, R


def test_no_restart_and_burnt_area_kept(disrupted):
    S, b, R = disrupted
    assert S.t == b["t"] and S.sim.state.t_min == b["t"] * 10
    burnt_now = np.isin(S.sim.state.state, (BURNING, BURNED))
    assert (burnt_now | ~b["burnt"]).all()                       # nothing burnt was restored
    S.step(3)
    assert S.t == b["t"] + 3


def test_wind_reversed_and_faster_from_now_on(disrupted):
    S, b, R = disrupted
    w = R["event"]["new_weather"]
    assert abs(((w["wind_from_deg"] - b["wind"]["wind_from_deg"]) % 360) - 180) < 1e-6
    assert w["wind_ms"] == pytest.approx(b["wind"]["wind_ms"] * 1.5)
    assert all(abs(((x["wind_from_deg"] - b["wind"]["wind_from_deg"]) % 360) - 180) < 1e-6 for x in S.weather[b["t"]:])


def test_failed_unit_never_reused_and_no_new_units(disrupted):
    S, b, R = disrupted
    fid = R["event"]["failed_unit"]["id"]
    S.step(5)
    a = next(x for x in S.mgr.agents if x.id == fid)
    assert a.failed and a.target is None and not a.available
    assert all(d.get("agent") != fid or d.get("action") == "failed" for d in S.mgr.log if d.get("t_min", 0) > R["event"]["t_min"])
    assert len(S.mgr.agents) == b["units"]                         # no resources added
    assert S.mgr.fleet_counts()[a.kind] == sum(1 for x in S.mgr.agents if x.kind == a.kind) - 1


def test_consumption_preserved_and_no_teleport(disrupted):
    S, b, R = disrupted
    assert sum(x.water_used_l for x in S.mgr.agents) >= b["water"]
    assert sum(x.travel_m for x in S.mgr.agents) >= b["travel"]
    # the recorded positions at the disruption step equal the positions just before it (no jump)
    snap = {s["id"]: (s["r"], s["c"]) for s in S.agent_frames[b["t"]]}
    assert snap == b["pos"]


def test_secondary_ignition_and_reassessment(disrupted):
    S, b, R = disrupted
    r, c = R["event"]["secondary_ignition"]
    assert not b["burnt"][r, c]
    assert R["reassess_ms"] > 0 and R["replan"] is not None and R["replan"]["replan_ms"] >= 0
    assert set(R["comparison"]) == {"original", "adapted"}
    assert R["forecast_after"] is not R["forecast_before"]


def test_multi_front_coverage_assigns_both_fires():
    sc = make_scenario(L, CFG, 3, ignition=(20, 20), base_weather=dict(wind_ms=5.0, wind_from_deg=90.0, temp_c=26.0, rh_pct=25.0), duration=24)
    d = Disruption(at_step=8, wind_reverse=False, wind_speed_factor=1.0, fail_unit=None, secondary_ignition=(48, 50), seed=3)
    pre = run_until(GRID, L, CFG, sc, "dynamic", d.at_step)
    out = run_disruption(GRID, L, CFG, sc, "dynamic", d, "adapted", pre)
    m = out["metrics"]
    assert m["secondary_first_unit_min"] is not None and m["secondary_first_unit_min"] <= 30


def test_original_and_adapted_share_identical_pre_disruption_state():
    sc = make_scenario(L, CFG, 105)
    d = Disruption(at_step=6, seed=105)
    pre = run_until(GRID, L, CFG, sc, "baseline", d.at_step)
    snap = pre[0].state.state.copy()
    o = run_disruption(GRID, L, CFG, sc, "baseline", d, "original", pre)["metrics"]
    a = run_disruption(GRID, L, CFG, sc, "baseline", d, "adapted", pre)["metrics"]
    assert (pre[0].state.state == snap).all()                      # shared pre-state is never modified
    assert o["affected_at_disruption_ha"] == a["affected_at_disruption_ha"]
    assert o["event"]["secondary_ignition"] == a["event"]["secondary_ignition"]
    assert o["event"].get("failed_unit", {}).get("id") == a["event"].get("failed_unit", {}).get("id")
    assert not o["failed_unit_used_after"] and not a["failed_unit_used_after"]
