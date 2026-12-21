"""Fire spread simulator: a Rothermel-structured, semi-empirical cellular automaton on the canonical grid.

What is physics and what is assumed (see docs/METHODS.md):
- Structure follows Rothermel (1972): R = R0 * eta_M * (1 + phi_w + phi_s), with the Rothermel moisture-damping
  polynomial and a slope term proportional to tan^2(slope).
- R0, fuel load, moisture of extinction and residence time per land-cover class are ESTIMATED (config 'fuels');
  WorldCover gives no fuel-bed depth, particle size or surface-area-to-volume ratio, so the full Rothermel
  reaction-intensity calculation is NOT performed.
- Wind and slope effects are combined as vectors; spread around the head follows an ellipse with the
  Anderson (1983) length-to-breadth ratio. Fireline intensity uses Byram (1959): I = H * w * R.
- Dead fuel moisture: Simard (1968) equilibrium moisture with a 1-hour time lag. Live fuel moisture, spotting
  and crown fire are not modelled.

SimState is the single source of truth for the fire. Agents change it only through Simulator methods.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import copy
import numpy as np

from fireline.features import emc_simard, moisture_damping

NONBURN, FUEL, BURNING, BURNED, WET, FIRELINE = 0, 1, 2, 3, 4, 5
STATE_NAMES = {0: "non-burnable", 1: "unburned fuel", 2: "burning", 3: "burned", 4: "wetted (suppressed)", 5: "fireline"}
# 8 neighbours: (dr, dc, azimuth deg clockwise from north). Row 0 is north.
NEIGH = [(-1, 0, 0.0), (-1, 1, 45.0), (0, 1, 90.0), (1, 1, 135.0), (1, 0, 180.0), (1, -1, 225.0), (0, -1, 270.0), (-1, -1, 315.0)]


def shift(a: np.ndarray, dr: int, dc: int, fill=0):
    """out[r, c] = a[r - dr, c - dc] (moves values by +dr rows, +dc cols), zero-filled at edges."""
    out = np.full_like(a, fill)
    H, W = a.shape
    rs, re = max(dr, 0), H + min(dr, 0)
    cs, ce = max(dc, 0), W + min(dc, 0)
    out[rs:re, cs:ce] = a[rs - dr:re - dr, cs - dc:ce - dc]
    return out


@dataclass
class Weather:
    wind_ms: float = 5.0        # 10 m wind speed
    wind_from_deg: float = 270  # meteorological: direction wind blows FROM
    temp_c: float = 28.0
    rh_pct: float = 25.0

    def to_dict(self):
        return dict(self.__dict__)


@dataclass
class SimState:
    step: int
    t_min: float
    state: np.ndarray
    burn_left: np.ndarray
    wet_left: np.ndarray
    progress: np.ndarray          # (8, H, W) metres the fire in a burning cell has advanced toward neighbour k
    intensity: np.ndarray         # kW/m of burning cells
    arrival_min: np.ndarray       # time each cell ignited (NaN = never)
    fmc: float
    new_ignitions: list = field(default_factory=list)   # per step
    weather: Weather = field(default_factory=Weather)

    def copy(self):
        return copy.deepcopy(self)


class Simulator:
    def __init__(self, grid, layers: dict, cfg: dict):
        self.grid, self.L, self.cfg = grid, layers, cfg
        self.P = cfg["physics"]
        self.cell = grid.cell_m
        self.dist = np.array([self.cell * (np.hypot(dr, dc)) for dr, dc, _ in NEIGH])
        self.step_min = cfg["grid"]["step_s"] / 60.0
        self.state: SimState | None = None
        self._cache_key = None

    # ---------------- state management ----------------
    def reset(self, ignitions: list[tuple[int, int]], weather: Weather) -> SimState:
        H, W = self.grid.shape
        st = np.where(self.L["burnable"], FUEL, NONBURN).astype(np.uint8)
        self.state = SimState(0, 0.0, st, np.zeros((H, W)), np.zeros((H, W)), np.zeros((8, H, W)),
                              np.zeros((H, W)), np.full((H, W), np.nan),
                              emc_simard(weather.temp_c, weather.rh_pct), [], weather)
        self._spread_fields(weather, force=True)
        for r, c in ignitions:
            self._ignite(np.array([r]), np.array([c]))
        return self.state

    def clone(self) -> "Simulator":
        s = Simulator.__new__(Simulator)
        s.__dict__.update(self.__dict__)
        s.state = self.state.copy()
        s._fields = self._fields
        return s

    # ---------------- physics ----------------
    def _spread_fields(self, w: Weather, force=False):
        key = (round(w.wind_ms, 3), round(w.wind_from_deg, 2), round(self.state.fmc, 4))
        if not force and key == self._cache_key:
            return
        P, L = self.P, self.L
        u_mid = w.wind_ms * 60.0 * P["midflame_wind_factor"]                 # m/min
        phi_w = P["wind_coeff"] * u_mid ** P["wind_exp"] * L["wind_sens"]
        push = np.radians((w.wind_from_deg + 180.0) % 360.0)
        phi_s = P["slope_coeff"] * np.tan(np.radians(L["slope"])) ** 2
        up = np.radians((L["aspect"] + 180.0) % 360.0)
        vx = phi_w * np.sin(push) + phi_s * np.sin(up)
        vy = phi_w * np.cos(push) + phi_s * np.cos(up)
        phi = np.hypot(vx, vy)
        head = np.arctan2(vx, vy)
        eta = moisture_damping(self.state.fmc, L["mx"]) / np.maximum(moisture_damping(P["reference_fmc"], L["mx"]), 1e-6)
        r_head = L["r0"] * eta * (1.0 + phi)                                  # m/min
        u_eff_mph = (phi / (P["wind_coeff"] * np.maximum(L["wind_sens"], 0.1))) ** (1.0 / P["wind_exp"]) / 26.8224
        lb = 0.936 * np.exp(0.2566 * u_eff_mph) + 0.461 * np.exp(-0.1548 * u_eff_mph) - 0.397
        lb = np.clip(lb, 1.0, P["max_lb_ratio"])
        ecc = np.sqrt(np.maximum(lb ** 2 - 1, 0)) / lb
        # Rate at which the elliptical front advances along each neighbour direction = the ellipse's support
        # function (its furthest extent in that direction), for an ellipse grown from the ignition point at its
        # rear focus. This avoids the classic 8-neighbour CA artefact where a head fire slightly off a grid
        # direction stalls.
        a = r_head / (1 + ecc)
        b = a * np.sqrt(np.maximum(1 - ecc ** 2, 0))
        cf = a * ecc
        rk = np.empty((8,) + r_head.shape)
        for k, (_, _, az) in enumerate(NEIGH):
            th = np.radians(az) - head
            rk[k] = np.maximum(cf * np.cos(th) + np.sqrt((a * np.cos(th)) ** 2 + (b * np.sin(th)) ** 2), 0.0)
        self._fields = {"r_head": r_head, "rk": rk, "intensity": P["heat_content_kj_kg"] * L["load"] * r_head / 60.0,
                        "head_deg": (np.degrees(head) + 360) % 360, "lb": lb, "ecc": ecc}
        self._cache_key = key

    def _ignite(self, r, c, rate=None):
        """rate: local front spread rate (m/min) with which the fire ENTERS each cell. Byram intensity uses the
        local rate, so head-fire cells are intense while flank/backing cells are not (None = head rate, used for
        the initial point ignition: conservative)."""
        s = self.state
        ok = s.state[r, c] == FUEL
        r, c = r[ok], c[ok]
        if rate is not None:
            rate = np.asarray(rate)[ok]
        s.state[r, c] = BURNING
        # A cell stays "burning" (actively spreading) until the front has had time to cross it on the flanks,
        # not only for the flaming residence time; otherwise slow fuels could never pass fire across a 100 m cell.
        f = self._fields
        flank = np.maximum(f["r_head"][r, c] * np.sqrt(np.maximum(1 - f["ecc"][r, c] ** 2, 0)) / (1 + f["ecc"][r, c]), 0.05)
        s.burn_left[r, c] = np.minimum(self.L["residence"][r, c] + self.cell / flank, self.P.get("max_active_min", 360))
        s.arrival_min[r, c] = s.t_min
        s.progress[:, r, c] = 0.0
        if rate is None:
            s.intensity[r, c] = self._fields["intensity"][r, c]
        else:
            s.intensity[r, c] = self.P["heat_content_kj_kg"] * self.L["load"][r, c] * rate / 60.0
        return len(r)

    def step(self, weather: Weather | None = None) -> int:
        """Advance one 10-minute step. Returns the number of newly ignited cells."""
        s = self.state
        w = weather or s.weather
        s.weather = w
        # dead fuel moisture relaxes toward equilibrium with a 1-hour time lag
        emc = emc_simard(w.temp_c, w.rh_pct)
        s.fmc = emc + (s.fmc - emc) * np.exp(-self.step_min / (60.0 * self.P["fmc_timelag_h"]))
        self._spread_fields(w)
        rk = self._fields["rk"]
        rmax = float(rk[:, s.state == BURNING].max()) if (s.state == BURNING).any() else 0.0
        n_sub = max(1, int(np.ceil(rmax * self.step_min / (0.9 * self.cell))))   # CFL: < 1 cell per sub-step
        dt = self.step_min / n_sub
        new = 0
        breach = self.P["fireline_breach_kw_m"]
        for _ in range(n_sub):
            burning = s.state == BURNING
            if not burning.any():
                break
            ign = np.zeros_like(burning)
            ign_rate = np.zeros(burning.shape)
            for k, (dr, dc, _) in enumerate(NEIGH):
                s.progress[k][burning] += rk[k][burning] * dt
                reached = burning & (s.progress[k] >= self.dist[k])
                if not reached.any():
                    continue
                tgt = shift(reached, dr, dc, False) & (s.state == FUEL)
                # a high-intensity fire can cross a 100 m fireline and ignite the cell beyond it
                hot = reached & (s.intensity > breach)
                if hot.any():
                    over_line = shift(hot, dr, dc, False) & (s.state == FIRELINE)
                    tgt |= shift(over_line, dr, dc, False) & (s.state == FUEL)
                ign |= tgt
                ign_rate[tgt] = np.maximum(ign_rate[tgt], rk[k][tgt])     # rate of the front travelling in direction k
            rr, cc = np.nonzero(ign)
            new += self._ignite(rr, cc, ign_rate[rr, cc])
            s.burn_left[burning] -= dt
            out = burning & (s.burn_left <= 0)
            s.state[out] = BURNED
            s.intensity[out] = 0.0
            s.t_min += dt
        else:
            pass
        # finish the step clock if fire died out early
        s.t_min = (s.step + 1) * self.step_min
        # wetted cells dry out
        wet = s.state == WET
        s.wet_left[wet] -= self.step_min
        dry = wet & (s.wet_left <= 0)
        s.state[dry] = FUEL
        s.step += 1
        s.new_ignitions.append(int(new))
        return new

    # ---------------- interventions (the only way agents change the fire) ----------------
    def extinguish(self, r: int, c: int) -> bool:
        s = self.state
        if s.state[r, c] != BURNING:
            return False
        s.state[r, c] = BURNED
        s.intensity[r, c] = 0.0
        s.burn_left[r, c] = 0.0
        s.progress[:, r, c] = 0.0
        return True

    def build_fireline(self, r: int, c: int) -> bool:
        s = self.state
        if s.state[r, c] != FUEL:
            return False
        s.state[r, c] = FIRELINE
        return True

    def wet(self, r: int, c: int, minutes: float) -> bool:
        s = self.state
        if s.state[r, c] == FUEL:
            s.state[r, c] = WET
            s.wet_left[r, c] = minutes
            return True
        if s.state[r, c] == WET:
            s.wet_left[r, c] = max(s.wet_left[r, c], minutes)
            return True
        return False

    # ---------------- queries ----------------
    def perimeter(self) -> np.ndarray:
        s = self.state.state
        fuel_n = np.zeros(s.shape, int)
        for dr, dc, _ in NEIGH:
            fuel_n += shift((s == FUEL).astype(int), -dr, -dc)
        return (s == BURNING) & (fuel_n > 0), fuel_n

    def forecast(self, steps: int) -> np.ndarray:
        """Arrival time (minutes from now) of the fire at each cell with NO further suppression. NaN = not reached."""
        sim = self.clone()
        t0 = sim.state.t_min
        before = ~np.isnan(sim.state.arrival_min)
        for _ in range(steps):
            sim.step(sim.state.weather)
        arr = sim.state.arrival_min - t0
        arr[before] = np.nan
        return arr

    @property
    def fields(self):
        return self._fields
