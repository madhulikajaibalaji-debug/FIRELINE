"""Derived layers: terrain (slope, aspect, hillshade), fuel properties from land cover, weather derivations."""
from __future__ import annotations
import numpy as np


def slope_aspect(elev: np.ndarray, cell: float):
    """Horn (1981) 3x3 slope (degrees) and aspect (degrees clockwise from north, direction the slope FACES)."""
    z = np.pad(elev, 1, mode="edge")
    a, b, c = z[:-2, :-2], z[:-2, 1:-1], z[:-2, 2:]
    d, f = z[1:-1, :-2], z[1:-1, 2:]
    g, h, i = z[2:, :-2], z[2:, 1:-1], z[2:, 2:]
    dzdx = ((c + 2 * f + i) - (a + 2 * d + g)) / (8 * cell)          # +x = east
    dzdy = ((g + 2 * h + i) - (a + 2 * b + c)) / (8 * cell)          # +row = south, so this is -dz/dnorth
    slope = np.degrees(np.arctan(np.hypot(dzdx, dzdy)))
    # downslope direction vector (east, north) = (-dzdx, +dzdy); aspect = azimuth of downslope
    aspect = (np.degrees(np.arctan2(-dzdx, dzdy)) + 360) % 360
    return slope, aspect


def hillshade(elev: np.ndarray, cell: float, az=315.0, alt=45.0):
    slope, aspect = slope_aspect(elev, cell)
    s, a = np.radians(slope), np.radians(aspect)
    az, alt = np.radians(az), np.radians(alt)
    hs = np.sin(alt) * np.cos(s) + np.cos(alt) * np.sin(s) * np.cos(az - a)
    return np.clip(hs, 0, 1)


def fuel_layers(landcover: np.ndarray, fuels: dict) -> dict:
    """Map WorldCover classes to ESTIMATED fuel properties (see config 'fuels' and docs/METHODS.md)."""
    out = {k: np.zeros(landcover.shape) for k in ("r0", "load", "mx", "residence", "wind_sens")}
    burnable = np.zeros(landcover.shape, bool)
    lc = np.rint(landcover).astype(int)
    for code, p in fuels.items():
        m = lc == code
        out["r0"][m] = p["r0_m_min"]
        out["load"][m] = p["load_kg_m2"]
        out["mx"][m] = p["mx"]
        out["residence"][m] = p["residence_min"]
        out["wind_sens"][m] = p.get("wind_sens", 1.0)
        burnable[m] = p["burnable"]
    out["mx"][out["mx"] == 0] = 0.1
    out["burnable"] = burnable
    return out


def emc_simard(temp_c: float, rh_pct: float) -> float:
    """Equilibrium moisture content (fraction) from Simard (1968), as used in the US NFDRS."""
    t_f = temp_c * 9 / 5 + 32
    h = float(np.clip(rh_pct, 0, 100))
    if h < 10:
        emc = 0.03229 + 0.281073 * h - 0.000578 * h * t_f
    elif h < 50:
        emc = 2.22749 + 0.160107 * h - 0.014784 * t_f
    else:
        emc = 21.0606 + 0.005565 * h ** 2 - 0.00035 * h * t_f - 0.483199 * h
    return max(emc, 1.0) / 100.0


def moisture_damping(m: np.ndarray | float, mx: np.ndarray | float):
    """Rothermel (1972) moisture damping coefficient eta_M."""
    r = np.clip(np.asarray(m) / np.asarray(mx), 0, 1)
    return np.clip(1 - 2.59 * r + 5.11 * r ** 2 - 3.52 * r ** 3, 0, 1)


def exposure_layer(landcover: np.ndarray, radius_cells: int = 1) -> np.ndarray:
    """Built-up cells (WorldCover 50) and the cells next to them: where people and infrastructure are exposed."""
    from scipy import ndimage
    built = np.rint(landcover).astype(int) == 50
    return built.astype(float), ndimage.binary_dilation(built, iterations=radius_cells).astype(float)
