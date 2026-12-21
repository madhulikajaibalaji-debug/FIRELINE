"""Scenario = everything that must be identical between paired strategy runs."""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
import numpy as np

from fireline.sim.engine import Weather


@dataclass
class Scenario:
    id: str
    seed: int
    ignitions: list
    weather: list            # one Weather dict per 10-minute step (hourly inputs are held constant within the hour)
    fleet: dict
    duration_steps: int
    notes: str = ""

    def weather_at(self, step: int) -> Weather:
        return Weather(**self.weather[min(step, len(self.weather) - 1)])

    def to_dict(self):
        return asdict(self)


def make_scenario(layers, cfg, seed: int, fleet=None, ignition=None, base_weather: dict | None = None,
                  wind_shift: tuple | None = None, duration=None) -> Scenario:
    """Seeded synthetic scenario. Weather is a SYNTHETIC scenario input (ranges in config), not observed weather."""
    rng = np.random.default_rng(seed)
    S = cfg["scenario"]
    n = duration or S["duration_steps"]
    if ignition is None:
        ok = np.argwhere(layers["burnable"][6:-6, 6:-6]) + 6
        ignition = tuple(map(int, ok[rng.integers(len(ok))]))
    if base_weather is None:
        base_weather = dict(wind_ms=float(rng.uniform(*S["wind_ms"])), wind_from_deg=float(rng.uniform(0, 360)),
                            temp_c=float(rng.uniform(*S["temp_c"])), rh_pct=float(rng.uniform(*S["rh_pct"])))
        if rng.random() < S["wind_shift_prob"]:
            wind_shift = (int(rng.integers(6, 19)), float(rng.choice([-1, 1]) * rng.uniform(60, 135)))
    weather = []
    for t in range(n):
        w = dict(base_weather)
        if wind_shift and t >= wind_shift[0]:
            w["wind_from_deg"] = (w["wind_from_deg"] + wind_shift[1]) % 360
        weather.append(w)
    fleet = fleet or {k: v["count"] for k, v in cfg["agents"].items() if isinstance(v, dict)}
    note = f"wind shift {wind_shift[1]:+.0f} deg at step {wind_shift[0]}" if wind_shift else "steady wind"
    return Scenario(f"s{seed}", seed, [list(ignition)], weather, fleet, n, note)
