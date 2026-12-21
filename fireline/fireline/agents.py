"""Firefighting agents and the AgentManager (coordinator).

Agents never edit the fire arrays directly: every effect goes through Simulator.extinguish / build_fireline / wet.
Simulated suppression is a simplified model of capability, NOT a prediction of real-world firefighting effectiveness.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from fireline.sim.engine import NEIGH, FUEL, BURNING, WET

IDLE, MOVING, WORKING, COOLDOWN, FAILED = "idle", "moving", "working", "cooldown", "failed"
ACTIONS = {"crew": ("line", "attack"), "engine": ("wet", "attack"), "helicopter": ("drop",)}
WORK_MIN = {"line": None, "attack": None, "wet": 10.0, "drop": 2.0}


@dataclass
class Agent:
    id: str
    kind: str
    r: int
    c: int
    base: tuple
    max_kw_m: float
    capacity: float                    # crew: cells before rest; engine/heli: litres of water
    capacity_max: float
    status: str = IDLE
    cooldown_left: float = 0.0
    target: tuple | None = None        # (r, c, action)
    target_score: float = 0.0
    path: list = field(default_factory=list)
    work_left: float = 0.0
    travel_m: float = 0.0
    water_used_l: float = 0.0
    line_cells: int = 0
    cells_extinguished: int = 0
    active_min: float = 0.0
    refused: int = 0
    reserved: bool = False             # held in reserve by a resource-limiting strategy (not dispatched)
    tasks: int = 0                     # assignments accepted (a unit with tasks > 0 counts as deployed)
    reroutes: int = 0
    failed: bool = False               # permanently out of service (12th-hour unit failure); never reused

    @property
    def available(self):
        return self.status not in (COOLDOWN, FAILED) and not self.reserved and not self.failed

    def snapshot(self):
        return {"id": self.id, "kind": self.kind, "r": self.r, "c": self.c, "status": self.status,
                "target": list(self.target) if self.target else None, "capacity": round(self.capacity, 1),
                "cooldown_left": round(self.cooldown_left, 1), "travel_km": round(self.travel_m / 1000, 3),
                "reserved": self.reserved, "water_used_l": round(self.water_used_l, 1), "tasks": self.tasks,
                "reroutes": self.reroutes, "failed": self.failed, "path": [list(map(int, p)) for p in self.path]}


class TravelModel:
    """Travel time (seconds) from an agent's cell to every cell, per agent type. Burning cells are impassable."""

    def __init__(self, grid, layers, cfg):
        self.grid, self.L, self.cfg = grid, layers, cfg
        H, W = grid.shape
        self.H, self.W = H, W
        slope = np.radians(layers["slope"])
        lc = np.rint(layers["landcover"]).astype(int)
        water = lc == 80
        # Tobler (1993) hiking function, off-path factor 0.6, isotropic approximation: km/h
        crew_v = 6.0 * np.exp(-3.5 * np.abs(np.tan(slope) + 0.05)) * 0.6
        crew_v[water] = 0
        ec = cfg["agents"]["engine"]
        # No road data in the public stand-in set (organiser roads would replace this): engines drive at full speed on
        # open, gentle terrain (shrub/grass/crop/built/bare, slope <= max) and slowly through gentle tree cover
        # (ESTIMATED estate/plantation tracks, forest_speed_kmh). Steep cells (> max slope) and water are impassable.
        gentle = (layers["slope"] <= ec["max_slope_deg"]) & ~water
        eng_v = np.where(gentle & np.isin(lc, [20, 30, 40, 50, 60]), ec["speed_kmh"], 0.0)
        eng_v = np.where(gentle & (lc == 10), ec.get("forest_speed_kmh", 0.0), eng_v)
        self.speed = {"crew": crew_v, "engine": eng_v}
        self._idx = np.arange(H * W).reshape(H, W)
        self.slow = None                                # hazard mask set by AgentManager.blocked()

    def times_from(self, kind: str, r: int, c: int, blocked: np.ndarray) -> np.ndarray:
        H, W = self.H, self.W
        if kind == "helicopter":
            v = self.cfg["agents"]["helicopter"]["speed_kmh"] / 3.6
            rr, cc = np.mgrid[0:H, 0:W]
            return np.hypot(rr - r, cc - c) * self.grid.cell_m / v
        v = self.speed[kind].copy() / 3.6  # m/s
        if self.slow is not None:                      # cells the fire is predicted to reach soon: avoid (not forbidden)
            v[self.slow] /= self.cfg["agents"].get("hazard_penalty", 4.0)
        v[blocked] = 0
        v[r, c] = max(v[r, c], 0.5)
        rows, cols, w = [], [], []
        for dr, dc, _ in NEIGH:
            d = self.grid.cell_m * np.hypot(dr, dc)
            src = self._idx[max(0, -dr):H - max(0, dr), max(0, -dc):W - max(0, dc)]
            dst = self._idx[max(0, dr):H - max(0, -dr), max(0, dc):W - max(0, -dc)]
            vs = v.ravel()[src.ravel()]; vd = v.ravel()[dst.ravel()]
            ok = (vs > 0) & (vd > 0)
            rows.append(src.ravel()[ok]); cols.append(dst.ravel()[ok])
            w.append(d * 0.5 * (1 / vs[ok] + 1 / vd[ok]))
        g = csr_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(H * W, H * W))
        dist, pred = dijkstra(g, indices=self._idx[r, c], return_predecessors=True)
        self._last_pred = pred
        return dist.reshape(H, W)

    def path_to(self, kind, r, c, tr, tc, blocked):
        if kind == "helicopter":
            return [(tr, tc)]
        self.times_from(kind, r, c, blocked)
        pred, node, out = self._last_pred, self._idx[tr, tc], []
        if pred[node] < 0 and node != self._idx[r, c]:
            return None
        while node != self._idx[r, c] and node >= 0:
            out.append(divmod(int(node), self.W)); node = pred[node]
        return out[::-1]


class AgentManager:
    """Holds all agents, validates assignments (no duplicates, no infeasible actions) and executes them each step."""

    def __init__(self, grid, layers, cfg, fleet: dict | None = None, seed: int = 0):
        self.grid, self.L, self.cfg = grid, layers, cfg
        self.travel = TravelModel(grid, layers, cfg)
        self.agents: list[Agent] = []
        self.log: list[dict] = []
        A = cfg["agents"]
        fleet = {k: v["count"] for k, v in A.items() if isinstance(v, dict)} if fleet is None else fleet
        bases = self._bases()
        i = 0
        for kind in ("crew", "engine", "helicopter"):
            for n in range(int(fleet.get(kind, 0))):
                b = bases[i % len(bases)]; i += 1
                cap = A["crew"]["cells_before_rest"] if kind == "crew" else A[kind]["water_l"]
                self.agents.append(Agent(f"{kind[:3].upper()}-{n+1}", kind, b[0], b[1], b, A[kind]["max_kw_m"], cap, cap))

    def _bases(self):
        """Staging bases: built-up cells (settlements/roads) if present, else grid corners. Deterministic."""
        built = np.argwhere(self.L["built"] > 0)
        if len(built):
            order = np.lexsort((built[:, 1], built[:, 0]))
            pts = [tuple(map(int, built[order[j]])) for j in np.linspace(0, len(order) - 1, min(4, len(order))).astype(int)]
        else:
            H, W = self.grid.shape
            pts = [(0, 0), (0, W - 1), (H - 1, 0), (H - 1, W - 1)]
        return pts

    def blocked(self, sim):
        """Burning cells are impassable for ground units. Side effect: refreshes the travel model's hazard mask
        (cells the fire is predicted to reach within `route_safety_min`), which routes avoid by a time penalty."""
        self.travel.slow = self.hazard(sim)
        return sim.state.state == BURNING

    def hazard(self, sim):
        key = (id(sim.state), sim.state.step, int(sim.state.state.sum()))
        if getattr(self, "_hz_key", None) != key:
            mins = self.cfg["agents"].get("route_safety_min", 0)
            if mins and (sim.state.state == BURNING).any():
                arr = sim.forecast(max(1, int(np.ceil(mins / (self.cfg["grid"]["step_s"] / 60)))))
                self._hz = np.isfinite(arr) & (arr <= mins)
            else:
                self._hz = np.zeros(self.grid.shape, bool)
            self._hz_key = key
        return self._hz

    def work_minutes(self, agent: Agent, action: str) -> float:
        A = self.cfg["agents"]
        if action in ("line", "attack") and agent.kind == "crew":
            return A["crew"]["line_min_per_cell"]
        if action == "attack":
            return 10.0
        return WORK_MIN[action]

    def feasible(self, agent: Agent, sim, r, c, action) -> bool:
        st, I = sim.state.state[r, c], sim.state.intensity[r, c]
        if action not in ACTIONS[agent.kind] or not agent.available:
            return False
        if action == "line":
            return st == FUEL and agent.capacity >= 1
        if action == "wet":
            return st in (FUEL, WET) and agent.capacity >= self.cfg["agents"]["engine"]["water_per_cell_l"]
        if action == "attack":
            need = self.cfg["agents"]["engine"]["water_per_cell_l"] if agent.kind == "engine" else 0
            return st == BURNING and I <= agent.max_kw_m and agent.capacity >= max(need, 1)
        if action == "drop":
            return st in (BURNING, FUEL, WET) and agent.capacity > 0 and (st != BURNING or I <= agent.max_kw_m)
        return False

    def assign(self, agent: Agent, sim, r, c, action, score=0.0, reason="") -> bool:
        taken = {(a.target[0], a.target[1]) for a in self.agents if a.target and a is not agent}
        if (r, c) in taken or not self.feasible(agent, sim, r, c, action):
            agent.refused += 1
            return False
        blocked = self.blocked(sim)
        attack_ground = action == "attack" and agent.kind != "helicopter"
        if attack_ground:
            # direct attack is done from the edge: route to the burning target cell, then stop one cell short
            blocked = blocked.copy(); blocked[r, c] = False
        path = self.travel.path_to(agent.kind, agent.r, agent.c, r, c, blocked)
        if path is None:
            agent.refused += 1
            return False
        if attack_ground and path and tuple(path[-1]) == (r, c):
            path = path[:-1]
        changed = agent.target is not None and agent.target[:2] != (r, c)
        agent.target, agent.target_score, agent.path = (r, c, action), score, path
        agent.status = MOVING if path else WORKING
        agent.work_left = self.work_minutes(agent, action)
        agent.tasks += 1
        self.log.append({"t_min": sim.state.t_min, "agent": agent.id, "target": [r, c], "action": action,
                         "score": round(float(score), 3), "reassigned": changed, "reason": reason})
        return True

    def step(self, sim, minutes: float):
        A = self.cfg["agents"]
        blocked = self.blocked(sim)
        for a in self.agents:
            budget = minutes * 60.0
            if a.failed:
                continue
            if a.status == COOLDOWN:
                a.cooldown_left -= minutes
                if a.cooldown_left <= 0:
                    a.status, a.cooldown_left, a.capacity = IDLE, 0.0, a.capacity_max
                continue
            if a.target is None:
                continue
            a.active_min += minutes
            # invalidate targets the fire made impossible
            tr, tc, act = a.target
            if not self.feasible(a, sim, tr, tc, act) and not (act == "drop" and a.capacity > 0):
                a.target, a.path, a.status = None, [], IDLE
                continue
            # move along the path within the time budget
            v = None
            while a.path and budget > 0:
                nr, nc = a.path[0]
                if a.kind != "helicopter" and blocked[nr, nc]:
                    # fire moved onto the route: re-route to the same target, drop the task only if no route exists
                    b2 = blocked.copy(); b2[tr, tc] = False
                    np_ = self.travel.path_to(a.kind, a.r, a.c, tr, tc, b2) if A.get("reroute", True) else None
                    # only keep the task if the detour is short; otherwise release the unit so the planner can re-task it
                    if np_ is not None and len(np_) > A.get("reroute_max_ratio", 1.5) * len(a.path) + 2:
                        np_ = None
                    if np_ and act == "attack" and tuple(np_[-1]) == (tr, tc):
                        np_ = np_[:-1]
                    if np_ is None or (np_ and blocked[np_[0]]):
                        a.target, a.path, a.status = None, [], IDLE
                        break
                    a.path = np_; a.reroutes += 1
                    if not a.path:
                        break
                    continue
                d = self.grid.cell_m * np.hypot(nr - a.r, nc - a.c)
                if a.kind == "helicopter":
                    sp = A["helicopter"]["speed_kmh"] / 3.6
                else:
                    sp = 0.5 * (self.travel.speed[a.kind][a.r, a.c] + self.travel.speed[a.kind][nr, nc]) / 3.6
                    sp = max(sp, 0.05)
                t = d / sp
                if t > budget:
                    # partial move is not represented on the grid; keep remaining budget for next step
                    budget = 0
                    break
                budget -= t
                a.travel_m += d
                a.r, a.c = nr, nc
                a.path.pop(0)
            if a.target is None:
                continue
            if a.path:
                a.status = MOVING
                continue
            # at target: work
            a.status = WORKING
            a.work_left -= budget / 60.0
            if a.work_left > 0:
                continue
            self._execute(a, sim)

    def _execute(self, a: Agent, sim):
        A = self.cfg["agents"]
        r, c, act = a.target
        ok = False
        if act == "line":
            ok = sim.build_fireline(r, c)
            if ok:
                a.line_cells += 1; a.capacity -= 1
        elif act == "attack":
            if self.feasible(a, sim, r, c, act):
                ok = sim.extinguish(r, c)
                if ok:
                    a.cells_extinguished += 1
                    if a.kind == "engine":
                        a.capacity -= A["engine"]["water_per_cell_l"]; a.water_used_l += A["engine"]["water_per_cell_l"]
                    else:
                        a.capacity -= 1
        elif act == "wet":
            if self.feasible(a, sim, r, c, act):
                ok = sim.wet(r, c, A["helicopter"]["wet_duration_min"])
                a.capacity -= A["engine"]["water_per_cell_l"]; a.water_used_l += A["engine"]["water_per_cell_l"]
        elif act == "drop":
            H = A["helicopter"]
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < self.grid.ny and 0 <= cc < self.grid.nx:
                        if sim.state.state[rr, cc] == BURNING and sim.state.intensity[rr, cc] <= a.max_kw_m:
                            ok |= sim.extinguish(rr, cc); a.cells_extinguished += 1
                        else:
                            ok |= sim.wet(rr, cc, H["wet_duration_min"])
            a.water_used_l += a.capacity; a.capacity = 0
        self.log.append({"t_min": sim.state.t_min, "agent": a.id, "target": [r, c], "action": act + ("_done" if ok else "_failed")})
        a.target, a.path, a.status = None, [], IDLE
        self._maybe_cooldown(a)

    def _maybe_cooldown(self, a: Agent):
        A = self.cfg["agents"]
        if a.kind == "crew" and a.capacity < 1:
            a.status, a.cooldown_left = COOLDOWN, A["crew"]["rest_min"]
        elif a.kind == "engine" and a.capacity < A["engine"]["water_per_cell_l"]:
            back = self.grid.cell_m * np.hypot(a.r - a.base[0], a.c - a.base[1]) / (A["engine"]["speed_kmh"] / 3.6) / 60
            a.travel_m += 2 * self.grid.cell_m * np.hypot(a.r - a.base[0], a.c - a.base[1])
            a.status, a.cooldown_left = COOLDOWN, A["engine"]["refill_min"] + 2 * back
        elif a.kind == "helicopter" and a.capacity <= 0:
            d = self.grid.cell_m * np.hypot(a.r - a.base[0], a.c - a.base[1])
            back = d / (A["helicopter"]["speed_kmh"] / 3.6) / 60
            a.travel_m += 2 * d
            a.status, a.cooldown_left = COOLDOWN, A["helicopter"]["turnaround_min"] + 2 * back

    def snapshot(self):
        return [a.snapshot() for a in self.agents]

    def clone(self) -> "AgentManager":
        """Copy for look-ahead rollouts: agents and log are copied, the (read-only) travel model is shared."""
        import copy as _copy
        m = AgentManager.__new__(AgentManager)
        m.__dict__.update(self.__dict__)
        m.agents = [_copy.deepcopy(a) for a in self.agents]
        m.log = list(self.log)
        return m

    def add_unit(self, kind: str) -> Agent:
        """Add one unit of `kind` at a staging base (used for what-if 'one more unit' sweeps)."""
        A = self.cfg["agents"]
        n = sum(1 for a in self.agents if a.kind == kind)
        bases = self._bases()
        b = bases[len(self.agents) % len(bases)]
        cap = A["crew"]["cells_before_rest"] if kind == "crew" else A[kind]["water_l"]
        a = Agent(f"{kind[:3].upper()}-{n+1}", kind, b[0], b[1], b, A[kind]["max_kw_m"], cap, cap)
        self.agents.append(a)
        return a

    def fleet_counts(self, deployed_only=False) -> dict:
        """deployed_only=False: units that can still be used (failed units excluded).
        deployed_only=True : units that were ever tasked (failed units included: their use is preserved)."""
        out = {"crew": 0, "engine": 0, "helicopter": 0}
        for a in self.agents:
            if deployed_only:
                if a.tasks > 0:
                    out[a.kind] += 1
            elif not a.failed:
                out[a.kind] += 1
        return out

    def fail_unit(self, unit_id: str, t_min: float, reason: str = "unit failure") -> Agent:
        """Take one unit out of service for good. Its position, travel, water and work so far are kept (resource
        consumption is preserved); its current task is dropped and it can never be assigned again."""
        a = next(x for x in self.agents if x.id == unit_id)
        prev = a.target
        a.failed, a.status, a.target, a.path, a.work_left, a.reserved = True, FAILED, None, [], 0.0, False
        self.log.append({"t_min": t_min, "agent": a.id, "target": list(prev) if prev else None, "action": "failed",
                         "reassigned": False, "reason": reason})
        return a

    def set_active_fleet(self, fleet: dict):
        """Reserve every unit beyond fleet[kind] (engaged units are kept first). Reserved units drop their task."""
        for kind in ("crew", "engine", "helicopter"):
            units = [a for a in self.agents if a.kind == kind and not a.failed]
            units.sort(key=lambda a: (a.target is None, a.id))
            for i, a in enumerate(units):
                keep = i < int(fleet.get(kind, 0))
                if not keep and a.target is not None and a.status != COOLDOWN:
                    a.target, a.path, a.status = None, [], IDLE
                a.reserved = not keep
