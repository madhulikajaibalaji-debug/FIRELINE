"""Grounded incident briefings (situation reports) and alert text.

The numbers ALWAYS come from the simulation, forecast, accounting and optimiser. Language models (Adaption AI, see
fireline/adaption_ai.py) may only rephrase them; `check_grounding` rejects any generated text containing a number
that is not among the facts, and the deterministic template below is the offline fallback and the reference answer
used to build the training dataset.
"""
from __future__ import annotations
import re

from fireline.recommend import compass

ALLOWED_CONSTANTS = {10, 30, 60, 120, 240, 100, 1, 2, 3}   # horizons, cell size, ordinal words in templates


def incident_facts(session, fc, recs=None, alerts=None) -> dict:
    k = session.kpis()
    w = session.current_weather()
    a60, a120 = fc["area"][60], fc["area"][120]
    f = {
        "t_min": int(k["t_min"]), "status": k["control"],
        "affected_ha": round(k["affected_ha"]), "burned_ha": round(k["burned_ha"]), "burning_ha": round(k["burning_ha"]),
        "protected_ha": round(k["protected_ha"]), "no_suppression_now_ha": round(k["counterfactual_affected_ha"]),
        "forecast_60_mean_ha": round(a60["mean_ha"]), "forecast_60_p10_ha": round(a60["p10_ha"]), "forecast_60_p90_ha": round(a60["p90_ha"]),
        "forecast_120_mean_ha": round(a120["mean_ha"]), "forecast_120_p10_ha": round(a120["p10_ha"]), "forecast_120_p90_ha": round(a120["p90_ha"]),
        "forecast_confidence": a120["confidence"],
        "wind_ms": round(w.wind_ms), "wind_from_deg": round(w.wind_from_deg), "wind_from": compass(w.wind_from_deg), "rh_pct": round(w.rh_pct),
        "temp_c": round(w.temp_c), "max_intensity_kw_m": round(k["max_intensity_kw_m"]),
        "units_deployed": k["units_deployed"], "units_total": k["units_total"], "units_reserve": k["units_reserve"],
        "water_kl": round(k["water_l"] / 1000, 1),
    }
    burning = session.sim.state.state == 2
    if burning.any():
        import numpy as np
        hd = session.sim.fields["head_deg"][burning]
        f["head_toward"] = compass(float(np.degrees(np.arctan2(np.sin(np.radians(hd)).mean(), np.cos(np.radians(hd)).mean())) % 360))
    else:
        f["head_toward"] = "none"
    f["priorities"] = [r["title"] for r in (recs or []) if r["kind"] in ("zone", "fleet", "request", "safety")][:4]
    f["alerts"] = [{"zone": a["zone_id"], "level": a["level"], "eta_min": None if a["eta_min"] is None else round(a["eta_min"]),
                    "fire_in_zone": a["fire_in_zone"]} for a in (alerts or [])]
    return f


def facts_to_prompt(f: dict) -> str:
    lines = [f"Wildfire incident status at T+{f['t_min']} min. Write a concise situation report for the incident commander "
             "using ONLY these numbers:"]
    for k, v in f.items():
        if k not in ("priorities", "alerts"):
            lines.append(f"- {k}: {v}")
    for p in f["priorities"]:
        lines.append(f"- priority: {p}")
    for a in f["alerts"]:
        lines.append(f"- alert: zone {a['zone']} {a['level']}" + (" (fire in zone)" if a["fire_in_zone"] else
                                                                  (f" ETA {a['eta_min']} min" if a["eta_min"] is not None else "")))
    return "\n".join(lines)


def template_briefing(f: dict) -> str:
    s = [f"SITREP T+{f['t_min']} min. Status: {f['status']}.",
         f"Affected {f['affected_ha']} ha ({f['burned_ha']} ha burned, {f['burning_ha']} ha burning); "
         f"without suppression it would be {f['no_suppression_now_ha']} ha, so {f['protected_ha']} ha are protected so far.",
         f"Weather: wind {f['wind_ms']} m/s from {f['wind_from']} ({f['wind_from_deg']} deg), RH {f['rh_pct']}%, {f['temp_c']} C.",
         (f"Fire head moving {f['head_toward']}; peak intensity {f['max_intensity_kw_m']} kW/m." if f['head_toward'] != "none"
          else "No active fire front."),
         f"Forecast without further suppression: {f['forecast_60_mean_ha']} ha in 60 min (range {f['forecast_60_p10_ha']}-{f['forecast_60_p90_ha']}), "
         f"{f['forecast_120_mean_ha']} ha in 120 min (range {f['forecast_120_p10_ha']}-{f['forecast_120_p90_ha']}), confidence {f['forecast_confidence']}.",
         f"Resources: {f['units_deployed']} of {f['units_total']} units tasked, {f['units_reserve']} in reserve, {f['water_kl']} kL water used."]
    if f["priorities"]:
        s.append("Priorities: " + "; ".join(f["priorities"]) + ".")
    if f["alerts"]:
        s.append("Alerts (simulated): " + "; ".join(f"{a['zone']} {a['level']}" for a in f["alerts"]) + ".")
    return " ".join(s)


def alert_text(a: dict, f: dict) -> str:
    """Accepts an alert from fireline.alerts (zone_id) or from incident_facts (zone)."""
    a = dict(a, zone=a.get("zone", a.get("zone_id")))
    if a.get("eta_min") is not None:
        a["eta_min"] = round(a["eta_min"])
    when = "Fire is in the area." if a.get("fire_in_zone") else (f"Fire may arrive in about {a['eta_min']} min." if a.get("eta_min") is not None else "")
    act = {"EVACUATE": "Leave now, away from the smoke, and follow official instructions.",
           "WARNING": "Prepare to leave; keep vehicles and phones ready.", "WATCH": "Stay alert to official updates."}[a["level"]]
    return f"[EXERCISE] Wildfire {a['level']} for settlement zone {a['zone']}. {when} {act}"


_NUM = re.compile(r"(?<![A-Za-z])[-+]?\d+(?:\.\d+)?")


def _numbers(obj, out):
    if isinstance(obj, dict):
        for v in obj.values():
            _numbers(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _numbers(v, out)
    elif isinstance(obj, bool):
        return
    elif isinstance(obj, (int, float)):
        out.add(round(float(obj), 1))
    elif isinstance(obj, str):
        for m in _NUM.findall(obj):
            out.add(round(float(m), 1))
    return out


def check_grounding(text: str, facts: dict) -> dict:
    """Every number in `text` must appear in the facts (or be a small allowed constant). Zone ids like Z4 and
    unit ids like ENG-1 are part of identifiers and ignored."""
    allowed = _numbers(facts, set()) | {float(x) for x in ALLOWED_CONSTANTS}
    clean = re.sub(r"\b[A-Z]{1,4}-?\d+\b", " ", text)            # identifiers: Z4, ENG-1, CRE-2
    clean = re.sub(r"T\+(\d+)", r"\1", clean)
    found = [round(abs(float(m)), 1) for m in _NUM.findall(clean)]
    allowed_abs = {abs(x) for x in allowed}
    bad = sorted({n for n in found if n not in allowed_abs})
    return {"ok": not bad, "numbers_checked": len(found), "unsupported_numbers": bad}
