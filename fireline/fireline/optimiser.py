"""Containment strategies. Every strategy implements plan(sim, manager, ctx) and acts ONLY through
AgentManager.assign(), so whatever it decides is executed inside the simulator.

Level 1  baseline      nearest feasible burning perimeter cell, idle agents only, agents in ID order.
Level 2  risk_aware    Hungarian assignment maximising protected value per hour (ha-equivalent / h), using a
                       no-suppression forecast to place firelines/wet lines ahead of the fire; idle agents only.
Level 3  dynamic       Level 2 + replanning every step for all non-cooldown agents, with hysteresis.
Level 4  resource_optimised  smallest-cost fleet reaching a protection target by look-ahead simulation, then L3.

Objective (Levels 2-3), in consistent units:
    score(agent, cell) = value(cell) [ha-equivalent] / (eta(agent, cell) + work_time(agent, action)) [h]
    value = A_cell * (1 + w_asset * exposed cells protected) * spread weight
where A_cell = 1 ha, w_asset = ha-equivalents per exposed built-up-adjacent cell (config), and the spread weight is
the number of unburned fuel neighbours (attack) or 1 (line/wet). Infeasible pairs (capability, resources, the fire
arriving before the work is done) are excluded, never penalised.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy import ndimage

from fireline.sim.engine import FUEL, BURNING, WET, FIRELINE

BIG = 1e9


def fire_fronts(sim, arr=None, join_cells=2):
    """Separate fire fronts. A front = burning cells (plus, if given, the cells the no-suppression forecast says
    they reach) joined if within `join_cells` cells of each other. Returns (labels, n, info) where info[k] has the
    front's burning cells, forecast growth (cells) and exposed cells threatened."""
    st = sim.state.state
    burning = st == BURNING
    region = burning | (np.isfinite(arr) if arr is not None else False)
    lab, n = ndimage.label(ndimage.binary_dilation(region, iterations=join_cells), structure=np.ones((3, 3)))
    lab = np.where(region, lab, 0)
    info = {}
    for k in range(1, n + 1):
        m = lab == k
        b = int((m & burning).sum())
        if b == 0:
            continue
        g = int((m & np.isfinite(arr)).sum()) if arr is not None else 0
        info[k] = {"burning_cells": b, "growth_cells": g,
                   "exposed_threatened": int((m & (sim.L["exposure"] > 0)).sum()),
                   "centroid": [float(x) for x in np.argwhere(m & burning).mean(0)]}
    return lab, len(info), info


class Strategy:
    name = "none"
    level = 0

    def plan(self, sim, mgr, ctx: dict):
        return []


class NoSuppression(Strategy):
    name = "no_suppression"
    level = 0


class Baseline(Strategy):
    name = "baseline"
    level = 1

    def plan(self, sim, mgr, ctx):
        perim, fuel_n = sim.perimeter()
        ex = ctx.get("exclude_mask")
        if ex is not None:
            perim = perim & ~ex
        cells = np.argwhere(perim)
        if not len(cells):
            return []
        decisions = []
        for a in mgr.agents:
            if a.status != "idle" or a.target is not None:
                continue
            act = "drop" if a.kind == "helicopter" else "attack"
            t = mgr.travel.times_from(a.kind, a.r, a.c, mgr.blocked(sim))
            # targets themselves are burning (blocked); use the best neighbouring approach time
            tt = ndimage.minimum_filter(np.where(np.isfinite(t), t, BIG), size=3)
            order = np.argsort(tt[cells[:, 0], cells[:, 1]])
            for j in order:
                r, c = map(int, cells[j])
                if tt[r, c] >= BIG:
                    break
                taken = any(b.target and b.target[:2] == (r, c) for b in mgr.agents if b is not a)
                if taken or not mgr.feasible(a, sim, r, c, act):
                    continue
                if mgr.assign(a, sim, r, c, act, score=-tt[r, c] / 3600, reason="nearest feasible perimeter cell"):
                    decisions.append((a.id, r, c, act))
                    break
        return decisions


class RiskAware(Strategy):
    name = "risk_aware"
    level = 2
    replan_all = False

    def __init__(self, cfg):
        self.cfg = cfg
        O = cfg["optimiser"]
        self.h, self.w_asset, self.margin, self.gain = O["horizon_steps"], O["asset_weight"], O["safety_margin_min"], O["reassign_gain"]

    def _values(self, sim, ctx):
        L = sim.L
        arr = sim.forecast(self.h)                     # minutes from now, no suppression
        ctx["forecast_arrival_min"] = arr
        exposed = L["exposure"] > 0
        # exposed cells the fire would reach within the horizon
        threatened = exposed & np.isfinite(arr)
        # protected value of stopping the fire at a cell: exposed cells within 300 m that it would reach later
        k = np.ones((7, 7))
        thr_count = ndimage.convolve(threatened.astype(float), k, mode="constant")
        perim, fuel_n = sim.perimeter()
        return arr, thr_count, perim, fuel_n

    def plan(self, sim, mgr, ctx):
        arr, thr_count, perim, fuel_n = self._values(sim, ctx)
        st = sim.state.state
        cand = []
        line_cells = np.argwhere(np.isfinite(arr) & (st == FUEL) & (arr > 0))
        for r, c in line_cells:
            cand.append((int(r), int(c), "ahead", 1.0 * (1 + self.w_asset * thr_count[r, c])))
        for r, c in np.argwhere(perim):
            cand.append((int(r), int(c), "attack", float(fuel_n[r, c]) * (1 + self.w_asset * thr_count[r, c])))
        ex = ctx.get("exclude_mask")
        if ex is not None:                                  # cells this planner does not know about (stale picture)
            cand = [x for x in cand if not ex[x[0], x[1]]]
        if not cand:
            return []
        cand.sort(key=lambda x: -x[3])
        lab, nfront, finfo = fire_fronts(sim, arr)
        ctx["fronts"] = finfo
        if nfront >= 2 and self.cfg["optimiser"].get("multi_front", True):
            # keep the best candidates of EVERY front, so a small new fire is not crowded out of the shortlist
            per = max(250 // nfront, 40)
            keep, seen = [], {}
            for x in cand:
                k = lab[x[0], x[1]]
                if seen.get(k, 0) < per:
                    keep.append(x); seen[k] = seen.get(k, 0) + 1
            cand = keep
        else:
            cand = cand[:250]
        agents = [a for a in mgr.agents if a.available and (self.replan_all or (a.status == "idle" and a.target is None))]
        if not agents:
            return []
        S = np.full((len(agents), len(cand)), -BIG)
        act_of = {}
        blocked = mgr.blocked(sim)
        for i, a in enumerate(agents):
            t = mgr.travel.times_from(a.kind, a.r, a.c, blocked)
            tt = ndimage.minimum_filter(np.where(np.isfinite(t), t, BIG), size=3) if a.kind != "helicopter" else t
            for j, (r, c, kind, val) in enumerate(cand):
                if kind == "ahead":
                    act = {"crew": "line", "engine": "wet", "helicopter": "drop"}[a.kind]
                    eta_s = t[r, c] if np.isfinite(t[r, c]) else BIG
                else:
                    act = "drop" if a.kind == "helicopter" else "attack"
                    eta_s = tt[r, c]
                if eta_s >= BIG or not mgr.feasible(a, sim, r, c, act):
                    continue
                work = mgr.work_minutes(a, act)
                if kind == "ahead" and eta_s / 60 + work + self.margin >= arr[r, c]:
                    continue                                   # fire would arrive first: infeasible
                hours = (eta_s / 60 + work) / 60.0
                S[i, j] = val / max(hours, 1 / 60)
                act_of[(i, j)] = act
        rows, cols = linear_sum_assignment(-S)
        forced = set()
        if nfront >= 2 and self.cfg["optimiser"].get("multi_front", True):
            before = dict(zip(rows.tolist(), cols.tolist()))
            rows, cols = self._cover_fronts(S, rows, cols, agents, cand, lab, finfo, mgr)
            forced = {int(i) for i, j in zip(rows, cols) if before.get(int(i)) != int(j)}
        out = []
        for i, j in zip(rows, cols):
            if S[i, j] <= -BIG / 2:
                continue
            a = agents[i]
            r, c, kind, val = cand[j]
            if self.replan_all and a.target is not None:
                same = a.target[:2] == (r, c)
                cur_ok = mgr.feasible(a, sim, a.target[0], a.target[1], a.target[2])
                if same or (cur_ok and S[i, j] < self.gain * max(a.target_score, 1e-9) and i not in forced):
                    continue
                prev = a.target
                a.target = None  # release before reassigning
            else:
                prev = None
            why = f"{kind}: value {val:.1f} ha-eq, {S[i, j]:.1f} ha-eq/h" + (f" (replaces {list(prev)})" if prev else "")
            if i in forced:
                why = f"multi-fire coverage: only unit sent to fire front {int(lab[r, c])}; " + why
            if mgr.assign(a, sim, r, c, act_of[(i, j)], score=S[i, j], reason=why):
                if prev is not None:
                    mgr.log[-1]["reassigned"] = True
                out.append((a.id, r, c, act_of[(i, j)]))
        return out


    def _cover_fronts(self, S, rows, cols, agents, cand, lab, finfo, mgr):
        """Multi-fire coordination. Hungarian assignment maximises total value per hour, which can send every unit
        to the larger fire. Rule: every growing front gets at least one unit if some unit can reach it: for each
        uncovered front (largest forecast growth first) the agent with the best feasible score for that front is
        moved there, provided its current front keeps at least one unit. Units already working a front count."""
        front_of = np.array([lab[c[0], c[1]] for c in cand])
        assign = dict(zip(rows.tolist(), cols.tolist()))
        assign = {i: j for i, j in assign.items() if S[i, j] > -BIG / 2}
        def covered():
            cov = {}
            for i, j in assign.items():
                cov.setdefault(int(front_of[j]), []).append(i)
            for a in mgr.agents:                                  # units busy elsewhere (not in this round)
                if a.target is not None and a not in agents:
                    k = int(lab[a.target[0], a.target[1]])
                    cov.setdefault(k, []).append(-1)
            return cov
        used_cols = set(assign.values())
        for k in sorted(finfo, key=lambda k: -finfo[k]["growth_cells"] - finfo[k]["burning_cells"]):
            cov = covered()
            if cov.get(k):
                continue
            cols_k = [j for j in range(len(cand)) if front_of[j] == k and j not in used_cols]
            best = None
            for i in range(len(agents)):
                ki = int(front_of[assign[i]]) if i in assign else None
                if ki is not None and len(cov.get(ki, [])) <= 1:
                    continue                                      # would uncover its own front
                for j in cols_k:
                    if S[i, j] > -BIG / 2 and (best is None or S[i, j] > best[0]):
                        best = (S[i, j], i, j)
            if best is not None:
                _, i, j = best
                if i in assign:
                    used_cols.discard(assign[i])
                assign[i] = j; used_cols.add(j)
        r = np.array(sorted(assign), dtype=int)
        return r, np.array([assign[i] for i in r], dtype=int)


class Dynamic(RiskAware):
    name = "dynamic"
    level = 3
    replan_all = True


def make_strategy(name: str, cfg: dict) -> Strategy:
    return {"no_suppression": lambda: NoSuppression(), "baseline": lambda: Baseline(),
            "risk_aware": lambda: RiskAware(cfg), "dynamic": lambda: Dynamic(cfg),
            "resource_optimised": lambda: ResourceOptimised(cfg)}[name]()


STRATEGIES = ["no_suppression", "baseline", "risk_aware", "dynamic", "resource_optimised"]


# ---------------------------------------------------------------------------------------------------------------
# Level 4: resource-efficient (constrained) strategy
# ---------------------------------------------------------------------------------------------------------------
def _rollout(sim, mgr, cfg, steps, fleet=None, strategy_cls=None):
    """Simulated look-ahead: copy the current state, run `steps` with weather held at the current value
    (persistence: no knowledge of scripted future changes). Returns the final fire state and the manager copy."""
    from fireline.sim.engine import BURNING as _B
    s = sim.clone()
    w = s.state.weather
    m = mgr.clone() if mgr is not None else None
    strat = (strategy_cls or Dynamic)(cfg)
    if m is not None and fleet is not None:
        m.set_active_fleet(fleet)
    step_min = cfg["grid"]["step_s"] / 60
    treated = np.isin(s.state.state, (WET, FIRELINE))
    for _ in range(steps):
        if m is not None and (s.state.state == _B).any():
            strat.plan(s, m, {})
            m.step(s, step_min)
        s.step(w)
        treated |= np.isin(s.state.state, (WET, FIRELINE))
    return s.state.state, m, treated


def enumerate_fleets(avail: dict, extra: bool = False):
    import itertools
    rng = [range(avail.get(k, 0) + (1 if extra else 0) + 1) for k in ("crew", "engine", "helicopter")]
    for c, e, h in itertools.product(*rng):
        if c + e + h:
            yield {"crew": c, "engine": e, "helicopter": h}


def fleet_sweep(sim, mgr, cfg, steps=None, what_if_extra=False):
    """Evaluate every fleet subset (and optionally +1 of each type) by look-ahead simulation.
    protected_ha = cells that burn in the no-suppression look-ahead but stay unburned, untreated fuel with this fleet.
    Returns rows sorted by cost, plus the no-suppression look-ahead area. Exhaustive over a small discrete set,
    so the selection is optimal ONLY for this set, this horizon and the persistence-weather assumption."""
    from fireline.accounting import resource_cost
    from fireline.sim.engine import BURNING as _B, BURNED as _D
    steps = steps or cfg["optimiser"]["l4_lookahead_steps"]
    cf_state, _, _ = _rollout(sim, None, cfg, steps)
    cf_aff = np.isin(cf_state, (_B, _D))
    avail = mgr.fleet_counts()
    rows = []
    for f in enumerate_fleets(avail):
        st, m, tr = _rollout(sim, mgr, cfg, steps, fleet=f)
        rows.append(_row(f, st, m, tr, cf_aff, cfg, extra=False))
    if what_if_extra:
        for kind in ("crew", "engine", "helicopter"):
            m0 = mgr.clone(); m0.add_unit(kind)
            f = dict(avail); f[kind] += 1
            st, m, tr = _rollout(sim, m0, cfg, steps, fleet=f)
            rows.append(_row(f, st, m, tr, cf_aff, cfg, extra=kind))
    rows.sort(key=lambda r: (r["cost"], -r["protected_ha"]))
    return {"steps": steps, "horizon_min": steps * cfg["grid"]["step_s"] / 60,
            "no_suppression_affected_ha": float(cf_aff.sum() * sim.grid.cell_m ** 2 / 1e4), "rows": rows}


def _row(f, st, m, tr, cf_aff, cfg, extra):
    from fireline.accounting import resource_cost
    from fireline.sim.engine import BURNING as _B, BURNED as _D
    cell_ha = m.grid.cell_m ** 2 / 1e4
    prot = float((cf_aff & (st == FUEL) & ~tr).sum() * cell_ha)
    cost = resource_cost(f, cfg)
    return {"fleet": dict(f), "units": int(sum(f.values())), "cost": cost, "protected_ha": prot,
            "affected_ha": float(np.isin(st, (_B, _D)).sum() * cell_ha), "treated_ha": float(tr.sum() * cell_ha),
            "water_l": float(sum(a.water_used_l for a in m.agents)), "ha_per_cost": prot / cost if cost else 0.0,
            "what_if_extra": extra}


def pareto_front(rows):
    """Non-dominated rows: no other row has lower-or-equal cost AND higher-or-equal protection (one strictly)."""
    front = []
    for r in rows:
        dom = any((o["cost"] <= r["cost"] and o["protected_ha"] >= r["protected_ha"]) and
                  (o["cost"] < r["cost"] or o["protected_ha"] > r["protected_ha"]) for o in rows)
        if not dom:
            front.append(r)
    return sorted(front, key=lambda r: r["cost"])


def choose_min_fleet(rows, target_fraction):
    within = [r for r in rows if not r["what_if_extra"]]
    best = max(r["protected_ha"] for r in within)
    need = target_fraction * best
    ok = [r for r in within if r["protected_ha"] >= need - 1e-9]
    ok.sort(key=lambda r: (r["cost"], -r["protected_ha"]))
    return ok[0], best, need


class ResourceOptimised(Dynamic):
    """Level 4. Minimise resource cost subject to protecting >= target_fraction of what the full available fleet
    would protect over the look-ahead horizon. Fleet chosen by exhaustive look-ahead over all fleet subsets
    (23 for the default 3 crew / 2 engine / 1 helicopter); active units are then tasked by the Level 3 planner.
    Re-evaluated when the wind changes beyond the configured thresholds. Unused units stay in reserve."""
    name = "resource_optimised"
    level = 4

    def __init__(self, cfg):
        super().__init__(cfg)
        O = cfg["optimiser"]
        self.frac, self.dd, self.dv = O["l4_target_fraction"], O["l4_rewind_deg"], O["l4_rewind_ms"]
        self.eval_w = None
        self.active = None
        self.history = []

    def _changed(self, w):
        if self.eval_w is None:
            return True
        d = abs((w.wind_from_deg - self.eval_w.wind_from_deg + 180) % 360 - 180)
        return d >= self.dd or abs(w.wind_ms - self.eval_w.wind_ms) >= self.dv

    def plan(self, sim, mgr, ctx):
        w = sim.state.weather
        if self._changed(w):
            sweep = fleet_sweep(sim, mgr, self.cfg)
            row, best, need = choose_min_fleet(sweep["rows"], self.frac)
            prev = self.active
            self.active, self.eval_w = row["fleet"], w
            ev = {"t_min": sim.state.t_min, "fleet": row["fleet"], "cost": row["cost"], "protected_ha": row["protected_ha"],
                  "full_fleet_protected_ha": best, "target_ha": need, "wind_ms": w.wind_ms, "wind_from_deg": w.wind_from_deg,
                  "reason": "initial deployment" if prev is None else "wind change: fleet re-evaluated",
                  "previous": prev, "sweep": sweep}
            self.history.append(ev)
            ctx["l4"] = ev
            mgr.log.append({"t_min": sim.state.t_min, "agent": "FLEET", "target": None, "action": "fleet",
                            "reassigned": prev is not None and prev != row["fleet"],
                            "reason": f"{ev['reason']}: deploy {row['fleet']} (cost {row['cost']:.0f}) protects "
                                      f"{row['protected_ha']:.0f} ha of {best:.0f} ha (full fleet) in {sweep['horizon_min']:.0f}-min look-ahead"})
        mgr.set_active_fleet(self.active)
        return super().plan(sim, mgr, ctx)
