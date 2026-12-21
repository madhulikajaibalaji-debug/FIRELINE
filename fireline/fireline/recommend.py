"""Explainable recommendations. Every statement is computed from the live simulation state, the ensemble forecast,
the deterministic projections or the fleet look-ahead sweep; each item carries the numbers it is based on.
Nothing here is a rule of thumb that ignores the simulation."""
from __future__ import annotations
import numpy as np
from scipy import ndimage

from fireline.sim.engine import BURNING, BURNED, FUEL

COMPASS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


def compass(deg):
    return COMPASS[int(((deg % 360) + 22.5) // 45) % 8]


def priority_zones(session, fc, horizon=60, top=3):
    """Connected areas forecast to burn by `horizon` (p >= 0.3), ranked by value at risk:
    value = expected new burned ha + asset_weight x exposed (built-up or adjacent) cells in the zone."""
    st = session.sim.state.state
    p = fc["prob"][horizon] * (st == FUEL)
    lab, n = ndimage.label(p >= 0.3, structure=np.ones((3, 3)))
    w = max(session.cfg["optimiser"]["asset_weight"], 1.0)
    zones = []
    for k in range(1, n + 1):
        m = lab == k
        exp = int((session.L["exposure"][m] > 0).sum())
        val = float(p[m].sum() + w * exp)
        arr = fc["median_arrival_min"][m]
        rr, cc = np.nonzero(m)
        r0, c0 = int(rr.mean()), int(cc.mean())
        lon, lat = session.grid.lonlat_of_cell(r0, c0)
        zones.append({"row": r0, "col": c0, "lon": lon, "lat": lat, "cells": int(m.sum()), "expected_ha": float(p[m].sum()),
                      "exposed_cells": exp, "value": val, "eta_min": float(np.nanmin(arr)) if np.isfinite(arr).any() else None})
    zones.sort(key=lambda z: -z["value"])
    return zones[:top]


def build(session, fc=None, sweep=None, proj=None):
    k = session.kpis()
    fc = fc or session.forecast()
    recs = []
    w = session.current_weather()
    head = session.sim.fields["head_deg"]
    burning = session.sim.state.state == BURNING
    # 1. where next
    if burning.any():
        hd = float(np.degrees(np.arctan2(np.sin(np.radians(head[burning])).mean(), np.cos(np.radians(head[burning])).mean())) % 360)
        a30, a60 = fc["area"][30], fc["area"][60]
        recs.append({"kind": "forecast", "priority": 1,
                     "title": f"Fire is moving {compass(hd)} (head direction {hd:.0f} deg)",
                     "detail": f"Expected new area: +{a30['new_mean_ha']:.0f} ha in 30 min, +{a60['new_mean_ha']:.0f} ha in 60 min "
                               f"(P10-P90 total {a60['p10_ha']:.0f}-{a60['p90_ha']:.0f} ha; confidence {a60['confidence']}).",
                     "evidence": f"{fc['members']}-member ensemble, wind {w.wind_ms:.0f} m/s from {w.wind_from_deg:.0f} deg"})
    # 2. priority zones
    for i, z in enumerate(priority_zones(session, fc)):
        recs.append({"kind": "zone", "priority": 2,
                     "title": f"Priority zone {i+1}: row {z['row']}, col {z['col']} ({z['lat']:.4f} N, {z['lon']:.4f} E)",
                     "detail": f"{z['expected_ha']:.0f} ha expected to burn within 60 min, {z['exposed_cells']} built-up/adjacent cells, "
                               f"earliest median arrival {z['eta_min']:.0f} min." if z["eta_min"] is not None else
                               f"{z['expected_ha']:.0f} ha expected within 60 min.",
                     "evidence": "ensemble probability >= 0.3 by 60 min, ranked by expected ha + asset weight x exposed cells"})
    # 3. unit tasks (from the optimiser's own log)
    last = {}
    for d in session.mgr.log:
        if d.get("agent") != "FLEET" and "reason" in d:
            last[d["agent"]] = d
    for a in session.mgr.agents:
        if a.target is not None and a.id in last:
            d = last[a.id]
            recs.append({"kind": "assignment", "priority": 3,
                         "title": f"{a.id}: {a.target[2]} at row {a.target[0]}, col {a.target[1]}",
                         "detail": d["reason"], "evidence": f"assigned at t={d['t_min']:.0f} min by the {session.strategy_name} planner"})
    # 4. minimum fleet and marginal value (look-ahead sweep)
    if sweep is not None:
        ch, best = sweep["chosen"], sweep["full_fleet_protected_ha"]
        full = max((r for r in sweep["rows"] if not r["what_if_extra"]), key=lambda r: r["units"])
        recs.append({"kind": "fleet", "priority": 2,
                     "title": f"Minimum fleet: {ch['fleet']['crew']} crew, {ch['fleet']['engine']} engine, {ch['fleet']['helicopter']} helicopter "
                              f"(cost {ch['cost']:.0f} vs {full['cost']:.0f} for all units)",
                     "detail": f"Protects {ch['protected_ha']:.0f} ha in the next {sweep['horizon_min']:.0f} min vs {best:.0f} ha with the best fleet "
                               f"(target {session.cfg['optimiser']['l4_target_fraction']:.0%}). Keep the rest in reserve.",
                     "evidence": f"{len([r for r in sweep['rows'] if not r['what_if_extra']])} fleet options simulated, weather held at current forecast"})
        extras = [r for r in sweep["rows"] if r["what_if_extra"]]
        if extras:
            bx = max(extras, key=lambda r: r["protected_ha"])
            gain = bx["protected_ha"] - full["protected_ha"]
            if gain >= max(5.0, 0.1 * max(full["protected_ha"], 1)):
                recs.append({"kind": "request", "priority": 1,
                             "title": f"Request one more {bx['what_if_extra']}: +{gain:.0f} ha protected in {sweep['horizon_min']:.0f} min",
                             "detail": "Available units are not enough for the best outcome. If no extra unit is available, "
                                       "prioritise the top zone and the settlement-facing flank.",
                             "evidence": "what-if look-ahead with one additional unit of each type"})
    # 5. safety
    hot = session.sim.state.intensity[burning]
    if hot.size and hot.max() > session.cfg["agents"]["crew"]["max_kw_m"]:
        share = float((hot > session.cfg["agents"]["engine"]["max_kw_m"]).mean())
        recs.append({"kind": "safety", "priority": 1,
                     "title": f"Peak intensity {hot.max():.0f} kW/m: crews only on flanks/rear and pre-built line",
                     "detail": f"{share:.0%} of the burning front is above engine capability (1700 kW/m); "
                               "use the helicopter or lines ahead of the fire there.",
                     "evidence": "Byram intensity from the simulator; capability limits from config"})
    # 6. weather changes
    ev = [e for e in session.events if e["event"] == "weather change"]
    if ev:
        e = ev[-1]
        recs.append({"kind": "weather", "priority": 1, "title": f"Weather changed at t={e['t_min']:.0f} min: plan re-evaluated",
                     "detail": "Forecast, priority zones and fleet sweep above use the new weather. The dynamic planner re-tasks units every step "
                               "when the new target scores at least 20% better.",
                     "evidence": ", ".join(f"{k}={v}" for k, v in e.items() if k not in ("t_min", "event"))})
    recs.sort(key=lambda r: r["priority"])
    return recs
