# Final pass report (19 Dec 2026)

## 1. Bugs fixed
1. Ground crews/engines could never directly attack a burning cell (route went into an impassable cell); the L1
   baseline was effectively helicopter-only. Now units attack from the adjacent cell.
2. Every burning cell had head-fire intensity, so crews (≤ 350 kW/m) could never attack flanks. Byram intensity now
   uses the local rate of the front entering each cell.
3. Engines could not enter tree cover (68 % of the AOI) and reached 0–12 % of the grid; now 5 km/h on gentle tree
   cover (estimated estate tracks), 87 % reachable.
4. "burned_ha" counted burning cells too; now burned / burning / affected are separate.
5. FIRMS key was a command-line argument; now only `FIRMS_MAP_KEY` env var or git-ignored `.env`, never printed;
   FIRMS rate limiting handled with a resumable cache.
6. Dashboard KPI labels were cut off; replaced with full-width KPI cards. Results were regenerated after all fixes.

## 2. New features
Ensemble forecast (10/30/60/120/240 min, P10–P90, confidence) · protected area vs matched no-suppression
counterfactual (lockstep, also live) · L4 resource-optimised strategy (minimum-cost fleet, Pareto front, efficiency
curve, +1-unit what-ifs, re-evaluated on wind change) · evidence-backed recommendations · simulated CAP-format
evacuation alerts · live command-centre dashboard (run/pause/step, change weather mid-incident) · FIRMS fire-activity
model (13 years VIIRS, time split) driving the risk map · 5-strategy experiments with bootstrap CIs and
by-condition table · demo-incident report.

## 3. Windows PowerShell
See README.md "Quick start on Windows" and "Reproduce everything".

## 4. Environment variables
`FIRMS_MAP_KEY` (only for re-downloading FIRMS), `ADAPTION_API_KEY` (optional, enables the Adaption AI language layer;
without it the app uses the offline template), `ADAPTION_MODEL` (optional, default gemma-4-26b-a4b-it).

## 5. Datasets, licences, attribution
See DATASETS.md (Copernicus DEM, ESA WorldCover CC BY 4.0, NDWS CC BY 4.0, NASA FIRMS open data with
acknowledgement). All are public stand-ins or supplements until organiser core data arrives.

## 6. Tests
34 tests, all pass (reports/test_results.txt), also from a clean unzip. Not tested automatically: visual layout
(checked by browser screenshots), real-network FIRMS download inside tests (run manually: 1,005 requests, 9,904
detections), runs on Windows (commands written for PowerShell but executed here on Linux).

## 7. Limitations and organiser-data dependencies
See LIMITATIONS.md. Main ones: fuels estimated from land cover, simulator not calibrated, synthetic scenario weather,
fire-activity model is a hotspot proxy with modest skill over climatology, protected area is counted against a
simulated counterfactual, alerts are never sent, organiser core datasets not yet received (switch
`sources.core_source: organiser`, then rerun build_grid, tests, experiments, demo_incident, make_report).

## 9. Addendum: Adaption AI and team suggestions (19 Dec 2026, afternoon)
- Adaption AI (organiser-mandated) is used for the language layer only; the simulator, forecast and optimiser stay
  offline. Grounded incident briefings (every number must come from the simulation, otherwise the offline template is
  shown), alert translation (ta/kn/ml/hi), and Adaptive Data on a 240-row simulated briefing dataset. Results in
  RESULTS.md §5 and METHODS §10.7.
- Team suggestions adopted: SHAP explanations + reliability + thresholds (Explainable AI tab), fire-avoiding routes
  (forecast hazard slows routing, re-route or release), weather change with before/after forecast, settlement
  vulnerability table, map-first command-centre tabs, route-safety ablation. Not adopted: re-tuning models on test
  data (leakage), fuel-load constraints (no data), pre-rendered animation (the live map already animates).
- Tests: 52 pass (reports/test_results.txt) after the 12th-hour round (docs/WIND_SHIFT.md).
