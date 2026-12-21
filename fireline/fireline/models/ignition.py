"""Load the precomputed AOI fire-activity (ignition proxy) maps written by scripts/train_ignition_model.py.
Returns None when the model has not been trained, so callers fall back to uniform ignitions (documented)."""
from __future__ import annotations
import numpy as np
from fireline.config import path


def load_ignition_map():
    f = path("data/processed/ignition_prob.npz")
    if not f.exists():
        return None
    d = np.load(f, allow_pickle=False)
    return {"prob": d["prob"], "model": str(d["model"]), "note": str(d["note"])}


def ignition_weights(month: int):
    m = load_ignition_map()
    return None if m is None else m["prob"][month - 1]
