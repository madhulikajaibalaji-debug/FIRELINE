"""SIMULATED evacuation alerts. Nothing is sent to any phone.

For every built-up cluster (WorldCover class 50 cells, connected) the ensemble forecast gives the probability that
fire reaches the cluster or its 100 m buffer by each horizon and the median arrival time. Alert levels (team rule,
documented in docs/METHODS.md, not an official standard):
    EVACUATE  p >= 0.5 within 60 min
    WARNING   p >= 0.3 within 120 min
    WATCH     p >= 0.1 within 240 min
Each alert is formatted like a Common Alerting Protocol (CAP 1.2) message body so it could be handed to an
authority's alerting gateway. Real delivery in India is done by authorities through NDMA's CAP-based Integrated
Alert System (SACHET: geo-targeted SMS; cell broadcast being rolled out) - a hackathon demo cannot and does not
send real alerts.
"""
from __future__ import annotations
import numpy as np
from scipy import ndimage

LEVELS = [("EVACUATE", 60, 0.5, "Immediate"), ("WARNING", 120, 0.3, "Expected"), ("WATCH", 240, 0.1, "Future")]


def built_clusters(layers):
    lab, n = ndimage.label(layers["built"] > 0, structure=np.ones((3, 3)))
    return lab, n


def evaluate_alerts(grid, layers, forecast: dict, t_min: float, now_state=None):
    lab, n = built_clusters(layers)
    out = []
    for k in range(1, n + 1):
        cells = lab == k
        zone = ndimage.binary_dilation(cells, np.ones((3, 3)))
        rr, cc = np.nonzero(cells)
        lon, lat = grid.lonlat_of_cell(int(rr.mean()), int(cc.mean())) if hasattr(grid, "lonlat_of_cell") else (None, None)
        probs = {h: float(forecast["prob"][h][zone].max()) for h in forecast["horizons_min"]}
        arr = forecast["median_arrival_min"][zone]
        eta = float(np.nanmin(arr)) if np.isfinite(arr).any() else None
        already = bool(now_state is not None and np.isin(now_state[zone], (2, 3)).any())
        if already:
            eta = 0.0
        level = None
        for name, h, p, urgency in LEVELS:
            hh = max([x for x in forecast["horizons_min"] if x <= h], default=None)
            if already or (hh is not None and probs[hh] >= p):
                level = (name, h, p, urgency)
                break
        if level is None:
            continue
        name, h, p, urgency = level
        out.append({"zone_id": f"Z{k}", "cells": int(cells.sum()), "row": int(rr.mean()), "col": int(cc.mean()),
                    "lon": lon, "lat": lat, "level": name, "eta_min": eta, "prob_by_horizon": probs, "fire_in_zone": already,
                    "cap": {"status": "Exercise", "msgType": "Alert", "scope": "Public", "category": "Fire", "event": "Wildfire",
                            "urgency": urgency, "severity": "Severe" if name == "EVACUATE" else "Moderate",
                            "certainty": "Likely" if probs[max(forecast['horizons_min'])] >= 0.5 else "Possible",
                            "headline": f"SIMULATED {name}: wildfire may reach settlement zone Z{k}"
                                        + (f" in ~{eta:.0f} min" if eta is not None else ""),
                            "instruction": {"EVACUATE": "Leave now by the route away from the smoke; follow official instructions.",
                                            "WARNING": "Prepare to leave; keep vehicles ready and phones charged.",
                                            "WATCH": "Stay alert to official updates."}[name],
                            "area": {"circle": f"{lat:.5f},{lon:.5f} 0.5" if lat is not None else None},
                            "sent_at_sim_min": t_min, "note": "SIMULATION ONLY - not sent"}})
    order = {"EVACUATE": 0, "WARNING": 1, "WATCH": 2}
    return sorted(out, key=lambda a: (order[a["level"]], a["eta_min"] if a["eta_min"] is not None else 1e9))
