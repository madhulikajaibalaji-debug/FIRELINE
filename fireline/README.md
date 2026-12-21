# Fireline — Autonomous Wildfire Simulation & Containment Intelligence

OOTY HACKS 2026 · Mission 01. A working, offline wildfire decision-support platform on a **64 × 64 grid of
100 m cells advancing in 10-minute steps**, over a configurable area (default: Parsons Valley – Wenlock Downs,
Nilgiris, real Copernicus DEM + ESA WorldCover). It integrates:

- **Data pipeline**: `DatasetAdapter` (inspect → validate → quality → map → reproject/clip/resample → provenance).
- **Predictive AI** (three separate components):
  1. physics **ensemble forecast** of this incident at +10/30/60/120/240 min with P10–P90 and confidence;
  2. **next-day spread model** (LightGBM, trained and tested on the real NDWS dataset, 1 km);
  3. **fire-activity (ignition proxy) model** trained on 13 years of NASA FIRMS VIIRS detections around the Nilgiris,
     whose monthly maps drive the ignition sampling of the risk map (uniform fallback if absent).
- **Physics-based simulation**: Rothermel-structured cellular automaton (terrain, slope, fuel, moisture, wind, weather).
- **Multi-agent coordination**: crews, engines, helicopter with movement, capacity and cooldown constraints.
- **Resource optimisation**: L1 baseline, L2 risk-aware Hungarian assignment, L3 dynamic replanning, and
  **L4 resource-optimised**: the cheapest fleet that keeps ≥ 90 % of the achievable protected area (look-ahead sweep,
  Pareto front, efficiency curve, "one more unit" what-ifs, re-evaluated when the wind changes).
- **Area accounting**: burned / burning / affected / treated, and **protected area against a matched no-suppression
  counterfactual** (same ignition, weather and duration, stepped in lockstep).
- **Command-centre dashboard**: live stepping (no playback), change the weather mid-incident, KPI cards, forecast
  contours, protected cells, explainable recommendations, simulated CAP-format evacuation alerts.
- **Evaluation**: 30 paired scenarios × 5 strategies, bootstrap CIs, Wilcoxon tests, breakdown by condition, routing ablation.
- **Explainable AI**: SHAP for both learned models, calibration (confidence), threshold trade-offs, logged reasons for every unit decision.
- **Hazard-aware routing**: routes avoid cells the fire is predicted to reach within 30 min and re-route when the fire blocks them.
- **Adaption AI** (organiser requirement): grounded AI briefings, Tamil/Kannada/Malayalam alert text, briefing dataset adapted and evaluated on Adaption, offline fallback.

**12th-hour mission THE WIND SHIFT** (wind reversal, unit failure, second fire, autonomous re-planning, original vs adapted): [docs/WIND_SHIFT.md](docs/WIND_SHIFT.md).
Complete documentation (models, all metrics incl. accuracy, data, simulator, results, Adaption): [docs/PROJECT_DOCUMENTATION.md](docs/PROJECT_DOCUMENTATION.md).
Results with every number taken from saved outputs: [docs/RESULTS.md](docs/RESULTS.md).
How to evaluate in 5 minutes: [docs/EVALUATOR_GUIDE.md](docs/EVALUATOR_GUIDE.md).
Requirement-by-requirement status: [docs/TRACEABILITY.md](docs/TRACEABILITY.md).

## Quick start on Windows (PowerShell), offline after install

```powershell
# Python 3.11-3.13 from python.org (tick "Add python.exe to PATH")
cd fireline
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app\streamlit_app.py      # opens http://localhost:8501
python -m pytest -q                     # full test suite (about 1 minute)
```

## Quick start on Linux / macOS

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/streamlit_app.py
python -m pytest -q
```

The repository already contains the processed grid (`data/processed/`), trained models (`models/`), the monthly
ignition maps, reports and experiment results, so the dashboard and the tests run **without internet**.

## Environment variables

| Variable | Needed for | How to set |
|---|---|---|
| `FIRMS_MAP_KEY` | only `scripts/fetch_firms.py` (downloading FIRMS again). Free key: https://firms.modaps.eosdis.nasa.gov/api/map_key/ | PowerShell: `$env:FIRMS_MAP_KEY = "<your key>"` · bash: `export FIRMS_MAP_KEY=<your key>` · or a file `.env` in the repo root containing `FIRMS_MAP_KEY=<your key>` (git-ignored). The key is never written to code, logs or outputs. |

| `ADAPTION_API_KEY` | Adaption AI features (AI briefing, alert translation, `scripts/adaption_pipeline.py`). Register via the organisers' referral link, then Settings → API keys | PowerShell: `$env:ADAPTION_API_KEY = "<key>"` · bash: `export ADAPTION_API_KEY=<key>` · or `ADAPTION_API_KEY=<key>` in `.env` |
| `ADAPTION_MODEL` (optional) | choose the Adaption-served model; default = first model the API lists | as above |

Without these keys everything runs offline; Adaption features fall back to labelled templates.
Streamlit usage statistics are disabled in `.streamlit/config.toml`.

## 12th-hour mission: THE WIND SHIFT

In the dashboard: Command centre → **⚡ 12th-hour mission** → **Trigger disruption NOW** (no restart). Batch evaluation:

```powershell
python scripts\run_disruption_experiments.py   # 30 paired fires, original vs adapted (about 3 min)
python scripts\run_budget_experiments.py       # equal-budget simple vs smart dispatch (about 2 min)
python scripts\make_report.py                  # refresh docs\RESULTS.md
```

## Adaption AI (organiser requirement)

**Giving Fireline the key (Windows).** Any one of these works; the dashboard's sidebar shows which one it found.
1. Easiest: `python -m pip install adaption`, then create `.env` in the project folder (it is git-ignored):
   `Set-Content -Path .env -Value "ADAPTION_API_KEY=<your key>" -Encoding ascii`
2. Paste the key into the sidebar box **Adaption AI key** (kept in memory only).
3. `setx ADAPTION_API_KEY "<your key>"` also works: Fireline reads the Windows user environment directly, so
   terminals or VS Code windows opened before `setx` are no longer a problem.

If the panel still says "not available", open **Why is Adaption AI not connected?** under the briefing panel: it
shows where the key was looked for and whether the `adaption` package imports (the key itself is never shown).

```powershell
$env:ADAPTION_API_KEY = "<your key>"
python scripts\build_briefing_dataset.py            # simulated incident briefings: 240 train + 40 hold-out
python scripts\adaption_pipeline.py check           # connectivity + models
python scripts\adaption_pipeline.py adapt           # credit ESTIMATE only
python scripts\adaption_pipeline.py adapt --yes     # run Adaptive Data on the train split, download, evaluation
python scripts\adaption_pipeline.py translate --yes --languages ta kn ml
python scripts\adaption_pipeline.py eval-briefings  # grounded-briefing evaluation on the 40 hold-out incidents
```
What it is used for and the safeguards: docs/METHODS.md §10.1.

## Reproduce everything from raw data (PowerShell; bash is the same with `/`)

```powershell
python scripts\build_grid.py                                   # raw DEM + WorldCover -> data\processed\grid.npz
python scripts\build_grid.py --lon 76.70 --lat 11.45           # any other AOI (needs DEM/WorldCover covering it)
python scripts\train_spread_model.py --ndws <folder>           # NDWS train/eval/test .zarr -> models\, reports\
$env:FIRMS_MAP_KEY = "<your key>"
python scripts\fetch_firms.py --bbox 76,11,77,12 --start 2013-01-01 --end 2026-09-30   # ~1000 requests, resumable
python scripts\build_regional_features.py --dem <Copernicus_DSM_COG_10_N11_00_E076_00_DEM.tif>
python scripts\train_ignition_model.py                         # -> models\ignition_*, data\processed\ignition_prob.npz
python scripts\run_experiments.py                              # tuning seeds, then 30 paired scenarios x 5 strategies (+ routing ablation)
python scripts\explain_models.py --ndws <folder>               # SHAP, calibration, threshold sweeps -> reports\explain_*.json
python scripts\demo_incident.py                                # dashboard default incident -> reports\demo_incident.json
python -m pytest -q | Tee-Object reports\test_results.txt
python scripts\make_report.py                                  # regenerates docs\RESULTS.md from saved outputs
```

Raw data sources (download once, then everything is offline):

| Data | Get it | Put it in |
|---|---|---|
| Copernicus DEM GLO-30 tile | `https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N11_00_E076_00_DEM/Copernicus_DSM_COG_10_N11_00_E076_00_DEM.tif` | `data/raw/dem/` (AOI clip bundled) |
| ESA WorldCover 2021 v200 tile | `https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N09E075_Map.tif` | `data/raw/worldcover/` (AOI clip bundled; the regional builder reads the tile over HTTP) |
| NDWS (spread training) | Kaggle `fantineh/next-day-wildfire-spread` or Hugging Face `TheRootOf3/next-day-wildfire-spread` | any folder with `train.zarr`, `eval.zarr`, `test.zarr` |
| FIRMS VIIRS S-NPP SP | `scripts/fetch_firms.py` with `FIRMS_MAP_KEY` | `data/raw/firms/` (merged CSV bundled; request cache git-ignored) |

## Organiser data and the Hour-12 dataset

```bash
python scripts/hour12_inspect.py <file-or-folder>        # never changes anything; prints a decision checklist
python scripts/hour12_integrate.py <raster> --layer <name> [--replace elevation|landcover]   # Workflow A: integrate
python scripts/hour12_validate.py <data.zarr> [--map '{"theirs":"ours"}']                   # Workflow B: frozen-model validation
```
Core organiser rasters: put them in `data/raw/organiser/dem/` and `data/raw/organiser/landcover/`, set
`sources.core_source: organiser` in `config/default.yaml`, and rerun `build_grid.py`. See [docs/HOUR12.md](docs/HOUR12.md).

## Repository layout

```
config/default.yaml        every parameter (ESTIMATED values carry ranges)
fireline/grid.py           GridSpec: 64x64, 100 m, auto UTM CRS, row 0 = north
fireline/data/             adapters.py (DatasetAdapter), build.py (grid + provenance + quality)
fireline/features.py       slope/aspect (Horn), fuels from land cover, Simard EMC, Rothermel moisture damping
fireline/sim/engine.py     Simulator + SimState (single source of truth for the fire)
fireline/agents.py         Agent, TravelModel (Dijkstra/Tobler), AgentManager (validation + execution)
fireline/optimiser.py      L1 baseline, L2 risk-aware, L3 dynamic, L4 resource-optimised + fleet sweep / Pareto
fireline/forecast.py       ensemble forecast 10-240 min (physics, distinct from the NDWS model)
fireline/accounting.py     burned / burning / treated / protected area rules (1 cell = 1 ha)
fireline/live.py           IncidentSession: live stepping + lockstep counterfactual for the dashboard
fireline/recommend.py      evidence-backed recommendations
fireline/alerts.py         simulated CAP-format settlement alerts (nothing is sent)
fireline/briefing.py       grounded incident briefings + number check
fireline/adaption_ai.py    Adaption AI client (briefing, translation) with offline fallback
fireline/models/ignition.py  loads the monthly fire-activity maps (None -> uniform fallback)
fireline/scenario.py       Scenario (everything shared by paired runs)
fireline/runner.py         advance() one closed-loop step; run_scenario() -> RunResult (+ counterfactual), containment
fireline/vulnerability.py  Monte Carlo burn probability and vulnerability
fireline/models/           spread_ml.py (features + metrics for the NDWS model)
app/streamlit_app.py       dashboard (display only)
scripts/                   build, train, experiments, hour-12, report
docs/                      METHODS, RESULTS, EVALUATOR_GUIDE, DATASETS, LIMITATIONS, HOUR12, TRACEABILITY
```

## Licences and credits
Copernicus DEM: produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH
2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved. ESA WorldCover 2021 v200
(Zanaga et al. 2022, CC BY 4.0). Next Day Wildfire Spread (Huot et al. 2022, CC BY 4.0). We acknowledge the use of
data from NASA's Fire Information for Resource Management System (FIRMS), part of NASA's ESDIS (VIIRS 375 m:
Schroeder et al. 2014). Full register:
[docs/DATASETS.md](docs/DATASETS.md).
