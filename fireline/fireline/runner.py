"""One experiment runner and one results format.

run_scenario() owns the loop:  plan (optimiser) -> agents act through the simulator -> simulator advances 10 min
-> metrics recorded -> repeat. The dashboard and the experiment scripts both call this; neither re-implements science.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import json
import time
import numpy as np

from fireline.sim.engine import Simulator, BURNING, BURNED, FIRELINE, WET, NEIGH, shift
from fireline.agents import AgentManager
from fireline.optimiser import make_strategy
from fireline.scenario import Scenario
from fireline.accounting import area_breakdown, treated_mask, resource_cost


@dataclass
class RunResult:
    scenario: dict
    strategy: str
    frames_state: np.ndarray        # (T+1, H, W) uint8 fire state per 10-minute step
    frames_intensity: np.ndarray    # (T+1, H, W) float32 kW/m
    agents: list                    # per frame: list of agent snapshots
    decisions: list                 # assignment log
    new_ignitions: list
    weather: list
    metrics: dict
    forecast_last: np.ndarray | None = None
    frames_cf: np.ndarray | None = None      # matched no-suppression counterfactual, same steps
    l4_history: list | None = None

    def save(self, path_prefix):
        np.savez_compressed(f"{path_prefix}.npz", state=self.frames_state, intensity=self.frames_intensity)
        with open(f"{path_prefix}.json", "w") as f:
            json.dump({"scenario": self.scenario, "strategy": self.strategy, "agents": self.agents,
                       "decisions": self.decisions, "new_ignitions": self.new_ignitions, "weather": self.weather,
                       "metrics": self.metrics}, f, default=float)


def containment(new_ign: list, burning_counts: list, quiet: int, step_min: float):
    """Separate the four fire phases (docs/METHODS.md):
    active fire exists     : burning cells > 0
    spreading              : new cells ignited during the step
    spread contained       : from step t on, no new ignitions until the end, observed for >= `quiet` steps
    extinguished           : burning cells == 0
    Containment time = end of the last step in which the fire spread (only if contained by the definition above)."""
    T = len(new_ign)
    spread_steps = [i for i, n in enumerate(new_ign) if n > 0]
    last = spread_steps[-1] + 1 if spread_steps else 0
    contained = (T - last) >= quiet
    ext = next((i + 1 for i, b in enumerate(burning_counts) if b == 0), None)
    return {"contained": bool(contained),
            "containment_time_min": float(last * step_min) if contained else float("nan"),
            "extinguished": ext is not None,
            "extinguish_time_min": float(ext * step_min) if ext is not None else float("nan")}


def advance(sim, mgr, strat, ctx, w, cfg):
    """ONE 10-minute step of the closed loop. Shared by run_scenario() and the live dashboard session."""
    step_min = cfg["grid"]["step_s"] / 60
    sim.state.weather = w
    if mgr.agents and (sim.state.state == BURNING).any() and sim.state.t_min >= cfg["agents"]["dispatch_delay_min"]:
        strat.plan(sim, mgr, ctx)
    if sim.state.t_min >= cfg["agents"]["dispatch_delay_min"]:
        mgr.step(sim, step_min)
    return sim.step(w)


def run_scenario(grid, layers, cfg, scenario: Scenario, strategy: str, record: bool = True,
                 counterfactual: bool = True) -> RunResult:
    """Runs `strategy` and, in lockstep, the matched no-suppression counterfactual (same ignition, weather sequence
    and duration; the simulator is deterministic) so protected area is measured against the same fire."""
    t0 = time.perf_counter()
    sim = Simulator(grid, layers, cfg)
    sim.reset([tuple(x) for x in scenario.ignitions], scenario.weather_at(0))
    cf = None
    if counterfactual and strategy != "no_suppression":
        cf = Simulator(grid, layers, cfg)
        cf.reset([tuple(x) for x in scenario.ignitions], scenario.weather_at(0))
    treated = treated_mask(sim.state.state)
    frames_cf = [cf.state.state.copy()] if cf is not None else None
    mgr = AgentManager(grid, layers, cfg, scenario.fleet if strategy != "no_suppression" else {})
    strat = make_strategy(strategy, cfg)
    step_min = cfg["grid"]["step_s"] / 60
    frames_s, frames_i, snaps, burning_counts = [sim.state.state.copy()], [sim.state.intensity.astype(np.float32)], [mgr.snapshot()], []
    ctx = {}
    for t in range(scenario.duration_steps):
        w = scenario.weather_at(t)
        advance(sim, mgr, strat, ctx, w, cfg)
        treated = treated_mask(sim.state.state, treated)
        if cf is not None:
            cf.step(w)
        burning_counts.append(int((sim.state.state == BURNING).sum()))
        if record:
            frames_s.append(sim.state.state.copy()); frames_i.append(sim.state.intensity.astype(np.float32)); snaps.append(mgr.snapshot())
            if cf is not None:
                frames_cf.append(cf.state.state.copy())
    s = sim.state.state
    burned = (s == BURNING) | (s == BURNED)
    near_burn = np.zeros_like(burned)
    for dr, dc, _ in NEIGH:
        near_burn |= shift(burned, dr, dc, False)
    built = layers["built"] > 0
    hours = scenario.duration_steps * step_min / 60
    m = {
        "burned_ha": float(burned.sum() * (grid.cell_m ** 2) / 1e4),
        "exposed_built_cells": int((built & near_burn).sum()),
        "fireline_m": float(sum(a.line_cells for a in mgr.agents) * grid.cell_m),
        "water_l": float(sum(a.water_used_l for a in mgr.agents)),
        "agent_active_h": float(sum(a.active_min for a in mgr.agents) / 60),
        "travel_km": float(sum(a.travel_m for a in mgr.agents) / 1000),
        "cells_extinguished": int(sum(a.cells_extinguished for a in mgr.agents)),
        "refused_assignments": int(sum(a.refused for a in mgr.agents)),
        "reassignments": int(sum(1 for d in mgr.log if d.get("reassigned"))),
        "spread_rate_ha_h": float(burned.sum() * (grid.cell_m ** 2) / 1e4 / hours),
        "compute_s": float(time.perf_counter() - t0),
    }
    m.update(containment(sim.state.new_ignitions, burning_counts, cfg["containment"]["quiet_steps"], step_min))
    cell_ha = grid.cell_m ** 2 / 1e4
    ab = area_breakdown(sim.state.state, cell_ha, cf.state.state if cf is not None else None, treated)
    if strategy == "no_suppression":
        ab.update(counterfactual_affected_ha=ab["affected_ha"], protected_ha=0.0, net_reduction_ha=0.0)
    elif cf is None:
        ab.update(counterfactual_affected_ha=float("nan"), protected_ha=float("nan"), net_reduction_ha=float("nan"))
    m.update({k: v for k, v in ab.items()})
    m["horizon_min"] = float(scenario.duration_steps * step_min)
    dep = mgr.fleet_counts(deployed_only=True) if mgr.agents else {"crew": 0, "engine": 0, "helicopter": 0}
    m["units_available"] = int(len(mgr.agents))
    m["units_deployed"] = int(sum(dep.values()))
    m["deployed_crew"], m["deployed_engine"], m["deployed_helicopter"] = dep["crew"], dep["engine"], dep["helicopter"]
    m["resource_cost"] = resource_cost(dep, cfg)
    m["protected_per_cost"] = m["protected_ha"] / m["resource_cost"] if m["resource_cost"] else float("nan")
    m["protected_per_agent_h"] = m["protected_ha"] / m["agent_active_h"] if m["agent_active_h"] else float("nan")
    m["compute_s"] = float(time.perf_counter() - t0)
    return RunResult(scenario.to_dict(), strategy, np.array(frames_s), np.array(frames_i), snaps, mgr.log,
                     sim.state.new_ignitions, scenario.weather, m, ctx.get("forecast_arrival_min"),
                     np.array(frames_cf) if frames_cf is not None else None, getattr(strat, "history", None))
