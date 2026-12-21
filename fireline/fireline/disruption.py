"""12th-hour mission "THE WIND SHIFT": disruptions applied to a RUNNING incident, without restarting it.

A disruption (one event, applied at one step) can combine:
  * wind reversal (wind direction + 180 deg) and a wind-speed increase, from that step to the end;
  * failure of one firefighting unit (permanently out of service; what it already used stays counted);
  * a secondary ignition in a separate region of the grid.
Burned cells stay burned, no unit is added, units keep their positions, water and cooldowns.

Two ways of continuing after the same disruption are compared (`run_disruption`):
  original : the containment plan in force before the disruption keeps running on the picture it had: the planner's
             forecasts still use the pre-disruption weather and the Level 4 fleet is not re-evaluated (to it, the wind
             has not changed). The new fire enters its picture only through the standard detection + dispatch delay
             (agents.dispatch_delay_min, 60 min), like the first fire did. The failed unit is still lost.
  adapted  : autonomous replanning: the disruption is detected, forecasts and risk are recomputed with the new
             weather, every available unit is re-planned immediately across ALL fire fronts (multi-fire coverage
             rule in optimiser.RiskAware), and Level 4 re-evaluates its fleet.
Everything else (fire physics, weather actually experienced, units, failure, ignition) is identical, so the
difference is the effect of adapting. All of this is SIMULATED.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import time
import numpy as np
from scipy import ndimage

from fireline.sim.engine import Simulator, Weather, BURNING, BURNED, FUEL
from fireline.agents import AgentManager
from fireline.optimiser import make_strategy, fire_fronts
from fireline.accounting import area_breakdown, treated_mask, resource_cost
from fireline.runner import containment


@dataclass
class Disruption:
    at_step: int = 18                      # 180 min into the 8-h incident (default)
    wind_reverse: bool = True              # wind direction + 180 deg
    wind_speed_factor: float = 1.5         # new wind = old * factor + add
    wind_speed_add: float = 0.0
    fail_unit: str | None = "auto"         # unit id, "auto" (the most capable unit that is engaged) or None
    secondary_ignition: object = "auto"    # (row, col), "auto" (seeded pick in a separate region) or None
    min_separation_cells: int = 15         # "auto" ignition at least 1.5 km from any burnt or burning cell
    seed: int = 0

    def to_dict(self):
        d = asdict(self)
        if isinstance(d["secondary_ignition"], tuple):
            d["secondary_ignition"] = list(d["secondary_ignition"])
        return d


def pick_failed_unit(mgr: AgentManager) -> str | None:
    """Deterministic choice: the most capable unit (highest intensity limit) that is currently engaged; if none is
    engaged, the most capable available unit. Ties broken by id."""
    live = [a for a in mgr.agents if not a.failed]
    if not live:
        return None
    engaged = [a for a in live if a.target is not None]
    pool = engaged or live
    return sorted(pool, key=lambda a: (-a.max_kw_m, a.id))[0].id


def pick_secondary_ignition(sims, layers, min_sep: int, seed: int):
    """A burnable, unburnt cell at least `min_sep` cells from every burnt/burning cell of every given simulation,
    away from the grid edge. Seeded, so paired runs get the same cell."""
    rng = np.random.default_rng(10_000 + seed)
    H, W = layers["burnable"].shape
    near = np.zeros((H, W), bool)
    for s in sims:
        near |= np.isin(s.state.state, (BURNING, BURNED))
    far = ~ndimage.binary_dilation(near, iterations=min_sep) if near.any() else np.ones((H, W), bool)
    ok = far & layers["burnable"].astype(bool)
    for s in sims:
        ok &= s.state.state == FUEL
    ok[:5, :] = ok[-5:, :] = False
    ok[:, :5] = ok[:, -5:] = False
    cand = np.argwhere(ok)
    if not len(cand):
        return pick_secondary_ignition(sims, layers, min_sep - 5, seed) if min_sep > 5 else None
    return tuple(map(int, cand[rng.integers(len(cand))]))


def new_weather(w: dict, d: Disruption) -> dict:
    w = dict(w)
    if d.wind_reverse:
        w["wind_from_deg"] = (w["wind_from_deg"] + 180.0) % 360.0
    w["wind_ms"] = float(w["wind_ms"] * d.wind_speed_factor + d.wind_speed_add)
    return w


def apply_disruption(sim, cf, mgr, weather: list, d: Disruption, layers) -> dict:
    """Apply `d` NOW to a running incident (strategy run `sim`, its counterfactual `cf`, the fleet `mgr` and the
    remaining weather list, edited in place from the current step). Returns the event record."""
    t = sim.state.step
    old = dict(weather[min(t, len(weather) - 1)])
    for i in range(t, len(weather)):
        weather[i] = new_weather(weather[i], d)
    ev = {"t_min": float(sim.state.t_min), "step": int(t), "event": "12th-hour disruption",
          "old_weather": old, "new_weather": dict(weather[min(t, len(weather) - 1)])}
    uid = pick_failed_unit(mgr) if d.fail_unit == "auto" else d.fail_unit
    if uid:
        a = mgr.fail_unit(uid, sim.state.t_min, reason="12th-hour disruption: unit failure (out of service, not reusable)")
        ev["failed_unit"] = {"id": a.id, "kind": a.kind, "was_engaged": True if a.tasks else False, "r": a.r, "c": a.c}
    ig = d.secondary_ignition
    if ig == "auto":
        ig = pick_secondary_ignition([s for s in (sim, cf) if s is not None], layers, d.min_separation_cells, d.seed)
    if ig is not None:
        r, c = int(ig[0]), int(ig[1])
        for s in (sim, cf):
            if s is not None and s.state.state[r, c] == FUEL:
                s.state.weather = Weather(**weather[min(t, len(weather) - 1)])
                s._spread_fields(s.state.weather, force=True)
                s._ignite(np.array([r]), np.array([c]))
        ev["secondary_ignition"] = [r, c]
    return ev


def _component_mask(state, cell):
    """Burnt/burning area connected to `cell` (8-neighbour, joined within 2 cells), widened by 3 cells."""
    fire = np.isin(state, (BURNING, BURNED))
    lab, _ = ndimage.label(ndimage.binary_dilation(fire, iterations=2), structure=np.ones((3, 3)))
    k = lab[cell]
    if k == 0:
        return np.zeros_like(fire)
    return ndimage.binary_dilation(lab == k, iterations=3)


def run_disruption(grid, layers, cfg, scenario, strategy: str, d: Disruption, mode: str = "adapted",
                   pre_state=None) -> dict:
    """Run `scenario` with `strategy`, apply `d` at `d.at_step`, continue to the end in `mode` ('original' or
    'adapted'). A matched no-suppression counterfactual gets the same disruption (wind and ignition).
    pre_state: optional (sim, cf, mgr, strat, ctx, weather) at the disruption step, to share the identical
    pre-disruption history between modes (it is cloned, never modified)."""
    import copy
    step_min = cfg["grid"]["step_s"] / 60
    cell_ha = grid.cell_m ** 2 / 1e4
    if pre_state is None:
        pre_state = run_until(grid, layers, cfg, scenario, strategy, d.at_step)
    sim0, cf0, mgr0, strat0, ctx0, weather0, burning0 = pre_state
    sim, cf, mgr = sim0.clone(), cf0.clone(), mgr0.clone()
    strat, ctx, weather = copy.deepcopy(strat0), dict(ctx0), [dict(w) for w in weather0]
    burning_counts = list(burning0)
    stale_w = Weather(**weather[min(d.at_step, len(weather) - 1)])
    aff_before = float(np.isin(sim.state.state, (BURNING, BURNED)).sum() * cell_ha)
    res_before = {"water_l": float(sum(a.water_used_l for a in mgr.agents)),
                  "travel_km": float(sum(a.travel_m for a in mgr.agents) / 1000),
                  "agent_active_h": float(sum(a.active_min for a in mgr.agents) / 60)}
    ev = apply_disruption(sim, cf, mgr, weather, d, layers)
    orig_ign = tuple(scenario.ignitions[0])
    sec = tuple(ev["secondary_ignition"]) if ev.get("secondary_ignition") else None
    treated = treated_mask(sim.state.state)
    replan_ms, first_on_secondary, front_counts = None, None, []
    for t in range(d.at_step, scenario.duration_steps):
        w = Weather(**weather[t])
        sim.state.weather = w
        plan_now = mgr.agents and (sim.state.state == BURNING).any() and sim.state.t_min >= cfg["agents"]["dispatch_delay_min"]
        if plan_now:
            if mode == "original":
                c2 = ctx
                c2.pop("exclude_mask", None)
                aware = sim.state.t_min - ev["t_min"] >= cfg["agents"]["dispatch_delay_min"]
                if sec is not None and not aware:
                    ex = _component_mask(sim.state.state, sec)
                    if ex[orig_ign]:
                        ex = None                    # the fires merged: the original plan now sees one fire
                    c2["exclude_mask"] = ex
                sim.state.weather = stale_w          # planner's picture = pre-disruption weather
                strat.plan(sim, mgr, c2)
                sim.state.weather = w
            else:
                ctx.pop("exclude_mask", None)
                t0 = time.perf_counter()
                if t == d.at_step:
                    # autonomous response: everyone available is re-planned now, whatever the strategy level
                    rp = getattr(strat, "replan_all", None)
                    if rp is not None:
                        strat.replan_all = True
                    strat.plan(sim, mgr, ctx)
                    if rp is not None:
                        strat.replan_all = rp
                    replan_ms = (time.perf_counter() - t0) * 1000
                else:
                    strat.plan(sim, mgr, ctx)
        if sim.state.t_min >= cfg["agents"]["dispatch_delay_min"]:
            mgr.step(sim, step_min)
        sim.step(w)
        cf.step(w)
        treated = treated_mask(sim.state.state, treated)
        burning_counts.append(int((sim.state.state == BURNING).sum()))
        if sec is not None and first_on_secondary is None:
            sm = _component_mask(sim.state.state, sec)
            if not sm[orig_ign] and any(a.target is not None and sm[a.target[0], a.target[1]] for a in mgr.agents):
                first_on_secondary = float(sim.state.t_min - ev["t_min"])
        _, nf, _ = fire_fronts(sim)
        front_counts.append(nf)
    ab = area_breakdown(sim.state.state, cell_ha, cf.state.state, treated)
    dep = mgr.fleet_counts(deployed_only=True)
    m = dict(ab)
    m.update(containment(sim.state.new_ignitions, burning_counts, cfg["containment"]["quiet_steps"], step_min))
    m.update({
        "mode": mode, "strategy": strategy, "scenario": scenario.id,
        "affected_at_disruption_ha": aff_before,
        "additional_affected_after_disruption_ha": float(ab["affected_ha"] - aff_before),
        "water_l": float(sum(a.water_used_l for a in mgr.agents)),
        "travel_km": float(sum(a.travel_m for a in mgr.agents) / 1000),
        "agent_active_h": float(sum(a.active_min for a in mgr.agents) / 60),
        "water_after_disruption_l": float(sum(a.water_used_l for a in mgr.agents)) - res_before["water_l"],
        "travel_after_disruption_km": float(sum(a.travel_m for a in mgr.agents) / 1000) - res_before["travel_km"],
        "agent_h_after_disruption": float(sum(a.active_min for a in mgr.agents) / 60) - res_before["agent_active_h"],
        "units_deployed": int(sum(dep.values())), "resource_cost": resource_cost(dep, cfg),
        "units_available_after": int(sum(1 for a in mgr.agents if not a.failed)),
        "utilisation_after": float(np.mean([a.active_min > 0 for a in mgr.agents if not a.failed])) if mgr.agents else 0.0,
        "replan_ms": replan_ms, "secondary_first_unit_min": first_on_secondary,
        "max_simultaneous_fronts": int(max(front_counts) if front_counts else 0),
        "failed_unit_used_after": any(a.failed and a.target is not None for a in mgr.agents),
        "event": ev,
    })
    m["protected_per_cost"] = m["protected_ha"] / m["resource_cost"] if m["resource_cost"] else float("nan")
    return {"metrics": m, "sim": sim, "cf": cf, "mgr": mgr}


def run_until(grid, layers, cfg, scenario, strategy, steps):
    """The identical pre-disruption history: run `steps` steps and return the live objects."""
    from fireline.runner import advance
    sim = Simulator(grid, layers, cfg); sim.reset([tuple(x) for x in scenario.ignitions], scenario.weather_at(0))
    cf = Simulator(grid, layers, cfg); cf.reset([tuple(x) for x in scenario.ignitions], scenario.weather_at(0))
    mgr = AgentManager(grid, layers, cfg, scenario.fleet)
    strat = make_strategy(strategy, cfg)
    ctx, weather, burning = {}, [dict(w) for w in scenario.weather], []
    for t in range(steps):
        w = Weather(**weather[t])
        advance(sim, mgr, strat, ctx, w, cfg)
        cf.step(w)
        burning.append(int((sim.state.state == BURNING).sum()))
    return sim, cf, mgr, strat, ctx, weather, burning
