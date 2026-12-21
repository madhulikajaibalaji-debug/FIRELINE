# Requirement traceability (official PDF "PS1 – The Fireline", 2 pages)

Status: **Done** = implemented and tested · **Partial** = implemented with a stated limitation · **Depends** = needs organiser data.
Test names refer to `tests/test_core.py` (core), `tests/test_final.py` (final) and `tests/test_app.py` (app).

| ID | PDF clause (p.) | Implementation | Evidence | Test | Status |
|---|---|---|---|---|---|
| PS-1 | Platform that models, predicts and visualises spread over complex terrain (1) | whole repo; real Nilgiris DEM (2006–2423 m) | dashboard; RESULTS.md | app: test_dashboard_runs | Done |
| PS-2 | Integrate physics simulation, predictive AI, multi-agent coordination, resource optimisation (1) | `runner.advance()` closed loop; `live.IncidentSession` | experiments; live tab | final: test_live_session_matches_batch_runner | Done |
| PS-3 | Process multi-source environmental data, inconsistencies, reliable environment (1) | `data/adapters.py`, `data/build.py`, `requirements.txt` | reports/data_quality.json, provenance.json, firms_quality.json | core: grid tests; final: test_hour12_inspect_on_synthetic_points | Done |
| PS-4 | Evaluate strategies against a baseline, measurable improvement (1) | `scripts/run_experiments.py` (5 strategies, paired) | results/experiments_summary.json, RESULTS.md | final: test_end_to_end_all_strategies_same_scenario | Done |
| TR-1 | Missing values, duplicates, inconsistent measurements, heterogeneous formats, feature engineering, spatio-temporal integration (1) | RasterAdapter (range checks, nearest fill, reprojection, mode/average resampling), PointsAdapter (aliases, de-duplication, confidence filter), FIRMS loader (dedup, confidence, type, bbox), features.py, regional feature builder | data_quality.json, firms_quality.json | core grid tests; final ignition leakage test | Done |
| TR-2a | Predict ignition probabilities (1) | FIRMS VIIRS fire-activity model (ignition PROXY), `train_ignition_model.py`; monthly AOI maps weight risk Monte Carlo | reports/ignition_model_metrics.json, models/ignition_model_card.json | final: test_ignition_feature_builders_have_no_future_leakage, test_ignition_map_if_trained, test_burn_probability_accepts_ignition_weights | Done (proxy, not verified ignitions; see LIMITATIONS) |
| TR-2b | Propagation patterns (1) | NDWS LightGBM (1 km, next day, real data) + physics ensemble forecast 10–240 min | spread_model_metrics.json; Command centre forecast table | final: forecast tests | Done |
| TR-2c | Vulnerable regions (1) | vulnerability = burn probability × (1 + w·exposure); priority zones; settlement alerts | Risk tab; recommendations | final: test_recommendations_are_evidence_backed, test_alert_levels_from_forecast | Done |
| TR-2d | Changing environmental conditions (1) | live weather change (both runs), L3 replanning, L4 fleet re-evaluation on wind change, scripted wind-shift scenarios | experiments by condition; decision log | final: test_weather_change_applies_to_strategy_and_counterfactual | Done |
| TR-3 | Physics: elevation, slope, vegetation density, moisture, wind direction, weather (1) | `sim/engine.py` | METHODS §5 | core: downwind, drier/windier, non-burnable, fireline | Done (not calibrated) |
| TR-4 | Multi-agent: movement constraints, capacity, cooldown (1) | `agents.py` | decision log | core: test_agents_respect_constraints; final: test_reserved_units_are_never_tasked | Done |
| TR-5 | Resource optimisation prioritising high-risk regions (1) | L2 risk-aware, L3 dynamic, L4 minimum-cost fleet (Pareto, efficiency curve) | experiments; fleet-optimisation panel | final: test_fleet_sweep_choice_meets_target_and_pareto | Done (optimal only within the evaluated set) |
| TR-6 | Visualise progression, risk zones, unit movements, containment operations (1) | `app/streamlit_app.py` command centre | screenshots in demo | app: test_dashboard_live_controls_and_optimisation | Done |
| TR-7 | Compare baseline and optimised under identical initial conditions (1) | `Scenario` shared by every strategy + matched counterfactual | experiments.csv | core: determinism; final: test_counterfactual_is_matched_no_suppression_run | Done |
| DC-0/5 | Datasets provided by organisers; use of core datasets mandatory (2) | `sources.core_source: organiser` switch; Hour-12 scripts | HOUR12.md | final: hour-12 inspect test | Depends (organiser data not yet received; public stand-ins used and labelled) |
| DC-1/2/3 | 64 × 64 grid, 100 m cells, 10-minute interval (2) | config, GridSpec, Simulator.step | — | core: test_grid_spec_matches_pdf_constraints | Done |
| DC-4 | Limited resources and operational constraints (2) | fleet limits, capacities, cooldowns, dispatch delay, reserve | — | core + final agent tests | Done |
| DC-6 | Supplementary datasets allowed (2) | DATASETS.md marks every dataset core / supplementary / used / not used | DATASETS.md | — | Done |
| DC-7 | Core simulation runs offline (2) | no network at runtime; bundled grid, models, maps; telemetry off | run with network off | all tests run offline | Done |
| DC-8 | Software only (2) | — | — | — | Done |
| DC-9 | Specifications come with the data (2) | adapters read specs from files; Hour-12 inspect | HOUR12.md | hour-12 test | Depends |
| EV-1 | Data preprocessing quality (2) | adapters, quality reports | data_quality.json | as TR-1 | Done |
| EV-2 | Predictive model performance (2) | NDWS + FIRMS models, baselines, time/official splits | RESULTS.md | — | Done |
| EV-3 | Simulation consistency (2) | deterministic engine, CFL sub-steps, property tests, live = batch | tests | core + final | Done |
| EV-4 | Resource allocation efficiency (2) | units deployed, cost, protected ha per cost, Pareto | RESULTS.md | final L4 tests | Done |
| EV-5 | Burned area and containment time (2) | accounting + containment definitions | RESULTS.md | core: containment test | Done |
| EV-6 | Resource usage and travel (2) | water, fireline, unit-hours, travel km | RESULTS.md | — | Done |
| EV-7 | Adaptability (2) | wind-shift scenarios, by-condition table, live weather change, Hour-12 | RESULTS.md | final weather test | Done |
| EV-8 | Technical understanding (2) | METHODS.md, LIMITATIONS.md | docs | — | Done |
| DL-1..5 | Working platform, reproducible pipeline, interface, quantitative comparison, code + docs (2) | repo, README (Windows + Linux), scripts, docs | this folder | full suite | Done |
| EO-1 | Measurable reduction in damage with efficient resource use (2) | L2/L3 reduce affected area vs baseline; L4 keeps most of it with fewer units | RESULTS.md | experiments | Done (simulated outcome, not field-validated) |

| ORG-1 | Organiser announcement (not in the PDF): meaningful use of Adaption AI | `fireline/adaption_ai.py`, `fireline/briefing.py`, `scripts/build_briefing_dataset.py`, `scripts/adaption_pipeline.py`, Adaption AI tab, AI briefing panel | reports/adaption/*.json (after running with a key) | tests/test_extensions.py (grounding, fallback, split separation) | Done offline; live runs need ADAPTION_API_KEY |
| TR-5+ | Route planning avoiding predicted fire (teammate item) | `agents.py` hazard mask + re-routing | RESULTS ablation | test_routes_avoid_predicted_fire_zone | Done |
| TR-2+ | Explanations and confidence (teammate item) | `scripts/explain_models.py`, Explainable AI tab | reports/explain_*.json | test_explanations_present_and_consistent | Done |

Not in the PDF and labelled as team additions: the Hour-12 surprise-dataset workflow, evacuation alerts (simulated),
the FIRMS region beyond the AOI, unit cost weights.

## 12th-hour mission "THE WIND SHIFT" (organiser PDF, 2 pages)

Full row-by-row table: [WIND_SHIFT.md](WIND_SHIFT.md). Tests: `tests/test_wind_shift.py` (7 tests).

| ID | PDF item | Implementation | Status |
|---|---|---|---|
| 12H-1 | Wind reversal + stronger wind, unit failure, secondary ignition | `fireline/disruption.py` (`Disruption`, `apply_disruption`) | Done |
| 12H-2 | Dynamic simulation adaptation with state preserved, no restart | `IncidentSession.disrupt()` | Done |
| 12H-3 | Predictive reassessment (propagation, vulnerable regions, risk) | new ensemble forecast + alerts before/after; ignition-proxy map is monthly (not wind-dependent) | Done (see note) |
| 12H-4 | Autonomous reallocation within movement/capacity/cooldown | autonomous monitor + `_replan_now`; all tasks through `AgentManager.assign` | Done |
| 12H-5 | Multi-fire management | `optimiser.fire_fronts` + coverage rule | Done |
| 12H-6 | Dynamic strategy optimisation | L3 per-step re-plan; L4 fleet re-evaluation on wind change | Done |
| 12H-7 | Real-time visualisation | wind arrow, new-ignition star, failed-unit X, contours, alert zones, routes | Done |
| 12H-8 | Original vs adapted under identical disruption | `run_disruption` + `scripts/run_disruption_experiments.py` (30 paired fires) | Done |
| 12H-C | Constraints: no restart, no restoring burned area, consumption preserved, failed units not reused, no extra resources, no teleporting | tests in `tests/test_wind_shift.py` | Done |

## Improvement round (team prompt, 19 Dec 2026 evening)

| Item | Result | Status |
|---|---|---|
| Diagnose models (prevalence, confusion matrix, PR curve, calibration, subsets, leakage) | reports/ignition_improvement.json, reports/explain_*.json, RESULTS §8 | Done (NDWS mirror has no coordinates/dates: no geographic or temporal subsets for the spread model) |
| Improve spread model | +0.009 validation AP, +0.001 test AP: not reliable; current model kept, v2 saved | Done, no adoption |
| Improve fire-activity model | validation gain (0.086 → 0.124) did not hold on test (0.057 → 0.043); current model kept | Done, no adoption |
| Equal-budget and equal-target dispatch experiments, Pareto | `scripts/run_budget_experiments.py`, RESULTS §7 | Done |
| Config consistency | planner `asset_weight` set to the tuned value 0.0 (dashboard used 5.0 before) | Fixed |
