"""Live incident session for the command-centre dashboard.

The dashboard steps THIS object one 10-minute step at a time (no pre-recorded playback). Each step uses the same
runner.advance() as the experiments. A matched no-suppression counterfactual is stepped in lockstep with the same
weather, so protected area is always measured against the same fire. Weather can be changed mid-incident; the change
applies to both the strategy run and its counterfactual from the current step on.
"""
from __future__ import annotations
import numpy as np

from fireline.sim.engine import Simulator, Weather, BURNING, BURNED
from fireline.agents import AgentManager, COOLDOWN, IDLE
from fireline.optimiser import make_strategy, fleet_sweep, choose_min_fleet, pareto_front, Dynamic, _rollout
from fireline.runner import advance
from fireline.accounting import area_breakdown, treated_mask, resource_cost
from fireline.forecast import ensemble_forecast
from fireline.disruption import Disruption, apply_disruption, run_disruption
from fireline import alerts as alerts_mod


class IncidentSession:
    def __init__(self, grid, layers, cfg, scenario, strategy="dynamic"):
        self.grid, self.L, self.cfg, self.scenario, self.strategy_name = grid, layers, cfg, scenario, strategy
        ign = [tuple(x) for x in scenario.ignitions]
        w0 = scenario.weather_at(0)
        self.sim = Simulator(grid, layers, cfg); self.sim.reset(ign, w0)
        self.cf = Simulator(grid, layers, cfg); self.cf.reset(ign, w0)
        self.mgr = AgentManager(grid, layers, cfg, scenario.fleet if strategy != "no_suppression" else {})
        self.strat = make_strategy(strategy, cfg)
        self.ctx = {}
        self.weather = [dict(w) for w in scenario.weather]
        self.treated = treated_mask(self.sim.state.state)
        self.step_min = cfg["grid"]["step_s"] / 60
        self.cell_ha = grid.cell_m ** 2 / 1e4
        self.frames, self.cf_frames, self.agent_frames, self.kpi_log = [], [], [], []
        self.events = []
        self.weather_comparison = None
        self.disruption_report = None
        self.burning_counts = []
        self.autonomous = True             # detect changes and re-plan every unit at once
        self._seen = None
        self.replan_log = []
        self._fc_cache = {}
        self._record()

    # ------------------------------------------------------------------ control
    @property
    def t(self):
        return self.sim.state.step

    @property
    def done(self):
        return self.t >= len(self.weather)

    def current_weather(self) -> Weather:
        return Weather(**self.weather[min(self.t, len(self.weather) - 1)])

    def set_weather(self, **changes):
        """Change weather from the current step to the end (both runs). Logged as an event. Keeps the forecast made
        with the OLD weather and the one with the NEW weather from the same state (before/after comparison)."""
        old_w = self.current_weather().to_dict()
        before = self.forecast(members=12, seed=1)
        for i in range(self.t, len(self.weather)):
            self.weather[i].update({k: float(v) for k, v in changes.items()})
        self.events.append({"t_min": self.sim.state.t_min, "event": "weather change", **changes})
        self._fc_cache.clear()
        after = self.forecast(members=12, seed=1)
        self.weather_comparison = {"t_min": self.sim.state.t_min, "old": old_w, "new": self.current_weather().to_dict(),
                                   "before": before, "after": after}

    def step(self, n=1):
        for _ in range(n):
            if self.done:
                break
            w = Weather(**self.weather[self.t])
            trig = self._detect_change(w)
            if trig and self.autonomous:
                self._replan_now(w, trig)
            advance(self.sim, self.mgr, self.strat, self.ctx, w, self.cfg)
            self.burning_counts.append(int((self.sim.state.state == BURNING).sum()))
            self.cf.step(w)
            self.treated = treated_mask(self.sim.state.state, self.treated)
            self._record()
        self._fc_cache.clear()

    # ------------------------------------------------------------------ 12th hour: disruptions + autonomy
    def _signature(self, w):
        from fireline.optimiser import fire_fronts
        _, nf, _ = fire_fronts(self.sim)
        return {"wind_from": w.wind_from_deg, "wind_ms": w.wind_ms, "fronts": nf,
                "failed": tuple(a.id for a in self.mgr.agents if a.failed)}

    def _detect_change(self, w):
        """Autonomous monitor: returns the reasons to re-plan everything now (wind turned >= 30 deg or changed by
        >= 3 m/s, a new fire front appeared, a unit failed), or [] if nothing changed."""
        sig = self._signature(w)
        prev, self._seen = self._seen, sig
        if prev is None:
            return []
        why = []
        if abs((sig["wind_from"] - prev["wind_from"] + 180) % 360 - 180) >= self.cfg["optimiser"]["l4_rewind_deg"]:
            why.append("wind direction changed")
        if abs(sig["wind_ms"] - prev["wind_ms"]) >= self.cfg["optimiser"]["l4_rewind_ms"]:
            why.append("wind speed changed")
        if sig["fronts"] > prev["fronts"]:
            why.append("new fire front")
        if len(sig["failed"]) > len(prev["failed"]):
            why.append("unit failure")
        return why

    def _replan_now(self, w, why):
        import time as _t
        if not self.mgr.agents or self.sim.state.t_min < self.cfg["agents"]["dispatch_delay_min"]:
            return None
        before = {a.id: (list(a.target) if a.target else None) for a in self.mgr.agents}
        t0 = _t.perf_counter()
        self.sim.state.weather = w
        rp = getattr(self.strat, "replan_all", None)
        if rp is not None:
            self.strat.replan_all = True
        self.strat.plan(self.sim, self.mgr, self.ctx)
        if rp is not None:
            self.strat.replan_all = rp
        ms = (_t.perf_counter() - t0) * 1000
        after = {a.id: (list(a.target) if a.target else None) for a in self.mgr.agents}
        rec = {"t_min": float(self.sim.state.t_min), "reasons": why, "replan_ms": round(ms, 1),
               "changes": [{"unit": k, "before": before[k], "after": after[k]} for k in after if before[k] != after[k]]}
        self.replan_log.append(rec)
        self.mgr.log.append({"t_min": self.sim.state.t_min, "agent": "AUTONOMY", "target": None, "action": "replan",
                             "reassigned": bool(rec["changes"]), "reason": f"autonomous re-plan ({', '.join(why)}): "
                             f"{len(rec['changes'])} unit task(s) changed in {ms:.0f} ms"})
        return rec

    def disrupt(self, d: Disruption | None = None, compare: bool = True):
        """Apply the 12th-hour disruption NOW without restarting. Before applying it to the live incident, the
        original (stale plan) and adapted continuations are both run from this identical state to the end, under
        the identical disruption, for the performance comparison. Then the live incident gets the disruption,
        is reassessed (forecast, burn probability, settlements at risk) and re-planned autonomously."""
        import time as _t, copy as _c
        d = d or Disruption()
        d.at_step = self.t
        fc_before = self.forecast(members=12, seed=1)
        al_before = alerts_mod.evaluate_alerts(self.grid, self.L, fc_before, self.sim.state.t_min, self.sim.state.state)
        comp = None
        if compare and not self.done:
            pre = (self.sim, self.cf, self.mgr, self.strat, self.ctx, self.weather, self.burning_counts)
            sc = _c.copy(self.scenario); sc.duration_steps = len(self.weather)
            if d.secondary_ignition == "auto":
                from fireline.disruption import pick_secondary_ignition
                d.secondary_ignition = pick_secondary_ignition([self.sim, self.cf], self.L, d.min_separation_cells, d.seed)
            if d.fail_unit == "auto":
                from fireline.disruption import pick_failed_unit
                d.fail_unit = pick_failed_unit(self.mgr)
            comp = {}
            for mode in ("original", "adapted"):
                m = run_disruption(self.grid, self.L, self.cfg, sc, self.strategy_name, d, mode, pre)["metrics"]
                m.pop("event", None)
                comp[mode] = m
        t0 = _t.perf_counter()
        ev = apply_disruption(self.sim, self.cf, self.mgr, self.weather, d, self.L)
        self._fc_cache.clear()
        fc_after = self.forecast(members=12, seed=1)
        al_after = alerts_mod.evaluate_alerts(self.grid, self.L, fc_after, self.sim.state.t_min, self.sim.state.state)
        reassess_ms = (_t.perf_counter() - t0) * 1000
        w = self.current_weather()
        rec = self._replan_now(w, ["12th-hour disruption"])
        self._seen = self._signature(w)
        self.events.append({"t_min": self.sim.state.t_min, "event": "12th-hour disruption",
                            "wind_from_deg": w.wind_from_deg, "wind_ms": w.wind_ms,
                            "failed_unit": ev.get("failed_unit", {}).get("id"), "secondary_ignition": ev.get("secondary_ignition")})
        self.weather_comparison = {"t_min": self.sim.state.t_min, "old": ev["old_weather"], "new": ev["new_weather"],
                                   "before": fc_before, "after": fc_after}
        self.disruption_report = {"event": ev, "disruption": d.to_dict(), "reassess_ms": round(reassess_ms, 1),
                                  "replan": rec, "alerts_before": al_before, "alerts_after": al_after,
                                  "forecast_before": fc_before, "forecast_after": fc_after, "comparison": comp}
        return self.disruption_report

    def _record(self):
        self.frames.append(self.sim.state.state.copy())
        self.cf_frames.append(self.cf.state.state.copy())
        self.agent_frames.append(self.mgr.snapshot())
        self.kpi_log.append(self.kpis())

    # ------------------------------------------------------------------ read-outs
    def kpis(self) -> dict:
        s = self.sim.state
        ab = area_breakdown(s.state, self.cell_ha, self.cf.state.state, self.treated)
        A = self.mgr.agents
        status = {"available": sum(1 for a in A if not a.reserved and a.status == IDLE and a.target is None),
                  "deployed": sum(1 for a in A if a.target is not None),
                  "cooldown": sum(1 for a in A if a.status == COOLDOWN),
                  "reserve": sum(1 for a in A if a.reserved)}
        q = self.cfg["containment"]["quiet_steps"]
        recent = s.new_ignitions[-q:]
        burning = int((s.state == BURNING).sum())
        if burning == 0 and s.step > 0:
            control = "extinguished"
        elif len(recent) >= q and sum(recent) == 0:
            control = "spread contained"
        else:
            control = "spreading"
        dep = self.mgr.fleet_counts(deployed_only=True)
        out = dict(ab)
        out.update({"t_min": float(s.t_min), "control": control, "units_total": len(A), **{f"units_{k}": v for k, v in status.items()},
                    "units_ever_deployed": int(sum(dep.values())), "resource_cost_deployed": resource_cost(dep, self.cfg),
                    "water_l": float(sum(a.water_used_l for a in A)), "travel_km": float(sum(a.travel_m for a in A) / 1000),
                    "agent_active_h": float(sum(a.active_min for a in A) / 60),
                    "fireline_m": float(sum(a.line_cells for a in A) * self.grid.cell_m),
                    "max_intensity_kw_m": float(s.intensity.max()), "new_cells_last_step": int(s.new_ignitions[-1]) if s.new_ignitions else 0})
        out["protected_per_cost"] = out["protected_ha"] / out["resource_cost_deployed"] if out["resource_cost_deployed"] else 0.0
        return out

    def forecast(self, members=None, seed=0):
        key = ("fc", self.t, members, seed)
        if key not in self._fc_cache:
            w = self.current_weather()
            self.sim.state.weather = w
            self._fc_cache[key] = ensemble_forecast(self.sim, self.cfg, members=members, seed=seed, weather=w)
        return self._fc_cache[key]

    def projections(self, horizons=None):
        """Deterministic projections (weather held at the current value) at each horizon:
        without_suppression = the counterfactual fire (never suppressed) continued;
        with_strategy       = the current incident with the current strategy and fleet continued (Level 3 planner
                              for look-ahead, or no suppression if the session has no units)."""
        horizons = horizons or self.cfg["forecast"]["horizons_min"]
        key = ("proj", self.t, tuple(horizons))
        if key in self._fc_cache:
            return self._fc_cache[key]
        w = self.current_weather()
        out = []
        for h in horizons:
            n = max(1, int(round(h / self.step_min)))
            cf = self.cf.clone()
            for _ in range(n):
                cf.step(w)
            sim = self.sim.clone(); sim.state.weather = w
            st, _, tr = _rollout(sim, self.mgr if self.mgr.agents else None, self.cfg, n,
                                 fleet=self.mgr.fleet_counts() if not hasattr(self.strat, "active") or self.strat.active is None else self.strat.active)
            cf_aff = np.isin(cf.state.state, (BURNING, BURNED))
            aff = np.isin(st, (BURNING, BURNED))
            prot = cf_aff & (st == 1) & ~(tr | self.treated)
            out.append({"horizon_min": h, "without_suppression_ha": float(cf_aff.sum() * self.cell_ha),
                        "with_strategy_ha": float(aff.sum() * self.cell_ha), "protected_ha": float(prot.sum() * self.cell_ha)})
        self._fc_cache[key] = out
        return out

    def fleet_analysis(self, what_if_extra=True):
        key = ("sweep", self.t)
        if key not in self._fc_cache:
            sim = self.sim.clone(); sim.state.weather = self.current_weather()
            sw = fleet_sweep(sim, self.mgr, self.cfg, what_if_extra=what_if_extra)
            chosen, best, need = choose_min_fleet(sw["rows"], self.cfg["optimiser"]["l4_target_fraction"])
            sw.update(chosen=chosen, full_fleet_protected_ha=best, target_ha=need, pareto=pareto_front([r for r in sw["rows"] if not r["what_if_extra"]]))
            self._fc_cache[key] = sw
        return self._fc_cache[key]
