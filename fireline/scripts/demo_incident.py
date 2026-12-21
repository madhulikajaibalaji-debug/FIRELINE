"""Run the dashboard's default incident under all strategies and save the metrics (reports/demo_incident.json)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fireline.config import load_config, path
from fireline.data.build import load_grid
from fireline.scenario import make_scenario
from fireline.runner import run_scenario
from fireline.optimiser import STRATEGIES

cfg = load_config(); grid, L = load_grid()
sc = make_scenario(L, cfg, 1, ignition=(40, 44), base_weather=dict(wind_ms=8.0, wind_from_deg=78.0, temp_c=25.0, rh_pct=21.0),
                   wind_shift=(15, 90.0), duration=48)
out = {"description": "Ignition row 40 col 44; wind 8 m/s from 78°, 25 °C, RH 21 %; +90° wind shift at step 15; 3 crews, 2 engines, 1 helicopter; 480 min.",
       "metrics": {s: run_scenario(grid, L, cfg, sc, s, record=False).metrics for s in STRATEGIES}}
json.dump(out, open(path("reports/demo_incident.json"), "w"), indent=2, default=float)
for s, m in out["metrics"].items():
    print(s, round(m["affected_ha"]), round(m["protected_ha"]), m["units_deployed"], m["water_l"])
