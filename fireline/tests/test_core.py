import numpy as np
import pytest
from fireline.config import load_config
from fireline.data.build import load_grid
from fireline.grid import GridSpec
from fireline.sim.engine import Simulator, Weather, FUEL, BURNING, BURNED, NONBURN, FIRELINE
from fireline.agents import AgentManager
from fireline.scenario import make_scenario
from fireline.runner import run_scenario, containment
from fireline.features import slope_aspect

CFG = load_config()
GRID, L = load_grid()


def test_grid_spec_matches_pdf_constraints():
    assert GRID.shape == (64, 64) and GRID.cell_m == 100.0 and CFG["grid"]["step_s"] == 600
    assert GRID.epsg == 32643  # UTM 43N for Ooty
    for k in ("elevation", "slope", "landcover", "burnable", "r0"):
        assert L[k].shape == (64, 64) and np.isfinite(L[k].astype(float)).all()


def test_aoi_is_configurable():
    g = GridSpec.from_config(CFG, center_lon=-120.5, center_lat=38.0)
    assert g.epsg == 32610 and g.shape == (64, 64)


def test_slope_aspect_on_synthetic_plane():
    y = np.arange(64)[:, None] * np.ones((1, 64))  # elevation increases southward by 1 m per row
    s, a = slope_aspect(y * 10.0, 100.0)
    assert np.allclose(s[5:-5, 5:-5], np.degrees(np.arctan(0.1)), atol=1e-6)
    assert np.allclose(a[5:-5, 5:-5], 0.0, atol=1e-6) or np.allclose(a[5:-5, 5:-5], 360.0, atol=1e-6)  # faces north


def _flat_layers(r0=2.0):
    lay = {k: np.zeros((64, 64)) for k in ("slope", "aspect")}
    lay.update(r0=np.full((64, 64), r0), load=np.full((64, 64), 0.4), mx=np.full((64, 64), 0.15),
               residence=np.full((64, 64), 10.0), wind_sens=np.ones((64, 64)), burnable=np.ones((64, 64), bool))
    return lay


def test_downwind_spreads_further_than_upwind():
    sim = Simulator(GRID, _flat_layers(), CFG)
    sim.reset([(32, 32)], Weather(8, 270, 30, 20))   # wind from west -> pushes east
    for _ in range(12):
        sim.step()
    burned = np.argwhere(sim.state.state != FUEL)
    assert burned[:, 1].max() - 32 > 32 - burned[:, 1].min()


def test_nonburnable_never_burns_and_state_is_conserved():
    lay = _flat_layers(); lay["burnable"][:, 40] = False
    sim = Simulator(GRID, lay, CFG)
    sim.reset([(32, 30)], Weather(10, 270, 32, 10))
    for _ in range(24):
        sim.step()
        assert (sim.state.state[:, 40] == NONBURN).all()
        assert set(np.unique(sim.state.state)) <= {0, 1, 2, 3, 4, 5}


def test_deterministic_with_same_inputs():
    sc = make_scenario(L, CFG, 101)
    a = run_scenario(GRID, L, CFG, sc, "dynamic", record=False).metrics
    b = run_scenario(GRID, L, CFG, sc, "dynamic", record=False).metrics
    a.pop("compute_s"); b.pop("compute_s")
    assert a == b


def test_drier_and_windier_burns_more():
    def burned(w):
        sim = Simulator(GRID, L, CFG); sim.reset([(40, 44)], w)
        for _ in range(24):
            sim.step()
        return int(((sim.state.state == BURNING) | (sim.state.state == BURNED)).sum())
    assert burned(Weather(9, 78, 30, 15)) >= burned(Weather(3, 78, 22, 45))


def test_fireline_blocks_low_intensity_fire():
    lay = _flat_layers(r0=0.5)
    sim = Simulator(GRID, lay, CFG)
    sim.reset([(32, 30)], Weather(2, 270, 25, 40))
    for r in range(64):
        sim.build_fireline(r, 33)
    for _ in range(36):
        sim.step()
    assert not ((sim.state.state[:, 34:] == BURNING) | (sim.state.state[:, 34:] == BURNED)).any()


def test_agents_respect_constraints():
    sc = make_scenario(L, CFG, 104)
    r = run_scenario(GRID, L, CFG, sc, "dynamic")
    for frame in r.agents:
        targets = [tuple(a["target"][:2]) for a in frame if a["target"]]
        assert len(targets) == len(set(targets)), "duplicate assignment"
        for a in frame:
            assert 0 <= a["r"] < 64 and 0 <= a["c"] < 64
            assert a["capacity"] >= 0
            if a["status"] == "cooldown":
                assert a["target"] is None


def test_containment_definitions():
    c = containment([1, 2, 0, 0, 0, 0], [1, 2, 1, 1, 0, 0], quiet=3, step_min=10)
    assert c["contained"] and c["containment_time_min"] == 20 and c["extinguish_time_min"] == 50
    c = containment([1, 1, 1, 1], [1, 1, 1, 1], quiet=3, step_min=10)
    assert not c["contained"] and np.isnan(c["containment_time_min"])
