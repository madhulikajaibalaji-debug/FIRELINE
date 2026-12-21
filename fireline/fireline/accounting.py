"""Area accounting with one rule set used everywhere (dashboard, experiments, tests). 1 cell = 100 m x 100 m = 1 ha.

States are mutually exclusive per cell, so nothing is double counted:
    burned_ha        cells in state BURNED (fire has passed)
    burning_ha       cells in state BURNING (active now)
    affected_ha      burned_ha + burning_ha
    treated_ha       cells that were ever fireline or wetted by a unit (tracked separately; NEVER counted as saved)
    counterfactual   the SAME scenario (same ignition, same weather sequence, same duration; the simulator is
                     deterministic, so no extra seed is needed) run with NO suppression, stepped in lockstep.
    protected_ha     cells affected in the counterfactual at the same time that are still unburned FUEL under the
                     strategy and were never treated. This is the matched-counterfactual "area saved" at that time.
    net_reduction_ha counterfactual affected - strategy affected (includes treated cells; reported for transparency)
Projections ("without suppression", "with strategy") always carry their horizon in minutes.
"""
from __future__ import annotations
import numpy as np

from fireline.sim.engine import FUEL, BURNING, BURNED, WET, FIRELINE


def treated_mask(state: np.ndarray, prev: np.ndarray | None = None) -> np.ndarray:
    m = np.isin(state, (WET, FIRELINE))
    return m if prev is None else (m | prev)


def area_breakdown(state, cell_ha, cf_state=None, treated=None) -> dict:
    burned = state == BURNED
    burning = state == BURNING
    out = {"burned_ha": float(burned.sum() * cell_ha), "burning_ha": float(burning.sum() * cell_ha)}
    out["affected_ha"] = out["burned_ha"] + out["burning_ha"]
    tr = treated if treated is not None else treated_mask(state)
    out["treated_ha"] = float(tr.sum() * cell_ha)
    if cf_state is not None:
        cf_aff = np.isin(cf_state, (BURNING, BURNED))
        prot = cf_aff & (state == FUEL) & ~tr
        out["counterfactual_affected_ha"] = float(cf_aff.sum() * cell_ha)
        out["protected_ha"] = float(prot.sum() * cell_ha)
        out["net_reduction_ha"] = out["counterfactual_affected_ha"] - out["affected_ha"]
    return out


def protected_mask(state, cf_state, treated):
    return np.isin(cf_state, (BURNING, BURNED)) & (state == FUEL) & ~treated


def resource_cost(units: dict, cfg) -> float:
    w = cfg["optimiser"]["unit_cost"]
    return float(sum(w[k] * n for k, n in units.items()))
