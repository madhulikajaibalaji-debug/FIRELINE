# Fireline — Methods, assumptions and design review

This document is the corrected Phase 1 plan as built. Section 1 records what we changed after a critical review
(a teammate's review plus our own); later sections describe each component, its inputs/outputs, and what is
observed, derived, estimated, synthetic or simulated.

## 1. Critical issue register (review of the original Phase 1 plan)

| ID | Original decision | Problem | Severity | Correction (built) |
|---|---|---|---|---|
| R1 | 6+ ML families incl. three U-Nets, stacking, MLP | Not needed by the PDF; no time to train/evaluate honestly; adds no integration value | High | Two predictive models only: spread (persistence floor, logistic regression, LightGBM) and activity (LR, LightGBM, trains when FIRMS data present). No neural nets. |
| R2 | Physics-guided U-Net feeding simulator output into ML | Mixes 100 m/10-min simulation with 1 km/daily labels; indefensible scale coupling | High | Removed. Spread ML stays at its native 1 km/daily scale. |
| R3 | Architecture shown as boxes and arrows | Interfaces and the single source of truth were undefined | High | `SimState` (one object) is the only fire state; `runner.run_scenario` owns the loop; interfaces in section 3. |
| R4 | Dashboard listed as ten views | Risk of static charts unrelated to the run | High | Every chart reads `RunResult` or a saved report; the dashboard contains no science. |
| R5 | FIRMS hotspots used for labels and for "calibration IoU" | Hotspots are not perimeters or ignitions; IoU against them is invalid | High | FIRMS only labels a *fire-activity proxy*; no simulator calibration claimed; IoU used only where real masks exist (NDWS). |
| R6 | "Rothermel with Anderson fuel models" from WorldCover | WorldCover lacks fuel load, depth, SAV, moisture of extinction | High | Rothermel-*structured* semi-empirical model; every fuel number labelled ESTIMATED with a range; sensitivity tests listed. |
| R7 | "Calibrated against observed progression" | No 100 m progression data for the AOI | High | Claim removed. Simulator is verified by property tests, not calibrated. |
| R8 | Mixed resolutions (9 km, 1 km, 100 m, hourly, 10 min) | Risk of implying resampled data is high-resolution truth | Medium | Native resolution stored per layer in provenance; weather is a scenario input held constant within each hour. |
| R9 | Study area hard-wired | Organiser data may use another region | Medium | AOI is two numbers in `config/default.yaml` (or `--lon/--lat`); UTM CRS chosen automatically; overlap is validated. |
| R10 | Hungarian + MPC lookahead as the main optimiser | Too much for 24 h; objective subtracted hours from risk (unit error) | Medium | Levels L1–L3 built; L4 lookahead left as extension. Objective = ha-equivalent per hour (consistent units). |
| R11 | Containment = "no burning cell touches fuel" | Mixed containment with extinguishment | Medium | Four states defined separately (section 6). |
| R12 | Weights tuned and evaluated on the same runs | Optimistic bias | Medium | Tuning seeds 0–9, evaluation seeds 100–129, never mixed. |
| R13 | Monte Carlo burn probability with ignitions "from the ignition model" | No validated ignition model for the AOI yet | Low | Uniform ignitions by default; hook accepts model probabilities when trained. |
| R14 | Sentinel-2, MCD64A1, OSM, ERA5 all "core" | Cannot all be downloaded and processed in the time left; some hosts unreachable | Medium | Core = DEM + WorldCover (bundled) + NDWS (training). FIRMS/ERA5/OSM adapters ready, optional. |

Where we disagreed with the review: we kept the DatasetAdapter design and the Streamlit + Plotly stack unchanged,
kept Level 3 dynamic replanning (cheap and measurably useful here), and kept logistic regression *and* LightGBM for
spread because the comparison is itself evidence (persistence → LR → LightGBM).

## 2. Model reduction

| Original model | Decision | Reason | Final role |
|---|---|---|---|
| Persistence | Keep | Mandatory floor for spread | Spread baseline |
| Logistic regression | Keep | Transparent baseline | Spread + activity baseline |
| LightGBM | Keep (primary) | Strong on tabular per-pixel features, CPU-fast | Spread + activity primary |
| XGBoost | Remove | Duplicates LightGBM | — |
| Random forest | Remove | Duplicates LightGBM; published RF number kept as reference | — |
| MLP, stacking | Remove | No expected gain, extra tuning | — |
| U-Net / Attention U-Net / physics-guided U-Net | Postpone (research extension) | Training/eval cost; scale coupling problem (R2) | — |
| Vulnerability ML | Replace | Interpretable calculation is more defensible | Monte Carlo burn probability × exposure |

## 3. Architecture and interfaces

```
data/raw (read-only) --DatasetAdapter--> data/processed/grid.npz  (GridSpec + layers, all (64,64))
                                             |                      + provenance.json + reports/data_quality.json
                                             v
scenario.make_scenario(layers, cfg, seed) -> Scenario (ignitions, weather per step, fleet, duration)
                                             |
runner.run_scenario(grid, layers, cfg, scenario, strategy) -> RunResult
    loop each 10-min step:
      optimiser.plan(sim, manager, ctx)        # reads SimState, writes ONLY via manager.assign()
      manager.step(sim, 10)                    # agents move/act; effects ONLY via sim.extinguish/build_fireline/wet
      sim.step(weather_t)                      # fire spreads, SimState updated
      record frame (state, intensity, agent snapshots, decisions)
                                             |
app/streamlit_app.py  (reads RunResult + reports; no science)    scripts/run_experiments.py (paired runs -> results/)
```

Conventions: arrays are `(row, col)` with row 0 = north; cell = 100 m; time step = 600 s; directions in degrees
clockwise from north; wind direction = direction the wind comes FROM. Fire states: 0 non-burnable, 1 unburned fuel,
2 burning, 3 burned, 4 wetted (temporarily non-ignitable), 5 fireline.

Key interfaces:
- `GridSpec.from_config(cfg, lon, lat)`; `build_grid()`; `load_grid() -> (GridSpec, dict[str, ndarray(64,64)])`
- `Simulator.reset(ignitions, weather)`, `.step(weather) -> new_ignitions`, `.forecast(steps) -> arrival_min`,
  `.extinguish(r,c)`, `.build_fireline(r,c)`, `.wet(r,c,min)`, `.perimeter()`
- `AgentManager.feasible(agent, sim, r, c, action)`, `.assign(...) -> bool`, `.step(sim, minutes)`
- `Strategy.plan(sim, manager, ctx)`; strategies: `no_suppression`, `baseline` (L1), `risk_aware` (L2), `dynamic` (L3)
- `RunResult` (frames, agents, decisions, metrics) — the only results format.

## 4. Data and resolution management

| Layer | Source | Native | On grid | Type |
|---|---|---|---|---|
| Elevation | Copernicus DEM GLO-30 | 1 arc-second (~30 m) | area-average to 100 m | observed |
| Slope, aspect, hillshade | from elevation (Horn 3×3) | 100 m | — | derived |
| Land cover | ESA WorldCover 2021 v200 | 10 m | mode to 100 m | observed |
| Fuel properties (R0, load, Mx, residence, wind sensitivity) | lookup from land cover | — | 100 m | **estimated** |
| Built-up exposure | WorldCover class 50 + 1-cell buffer | 10 m → 100 m | — | derived |
| Weather (wind, T, RH) | scenario input (ERA5-Land adapter-ready) | hourly / user | constant within each hour | **synthetic** scenario |
| Dead fuel moisture | Simard (1968) EMC, 1-h time lag | — | scalar | derived |
| Fire state, intensity, arrival | simulator | 100 m, 10 min | — | **simulated** |
| Spread model training data | NDWS | 1 km, daily | kept at 1 km | observed |

Resampling never creates information: 1 km and 9 km sources are never presented as 100 m truth. Hourly weather is
held constant over its six 10-minute steps; we do not invent 10-minute variability.

## 5. Fire simulation (physics-structured, assumptions explicit)

Rate of spread per cell: `R_head = R0 · η_M(M)/η_M(M_ref) · (1 + φ_w + φ_s)` [m/min]
- `η_M` = Rothermel (1972) moisture damping polynomial with moisture of extinction `Mx` (estimated per class).
- `φ_w = c · U_mid^b · s_fuel` with `U_mid = 0.4 · U_10` (m/min). c, b and the fuel wind sensitivity are estimated
  (ranges in config); Rothermel's wind coefficient depends on fuel fineness, which WorldCover does not provide.
- `φ_s = a · tan²(slope)` (Rothermel form; `a` estimated, range 2–10).
- Wind and slope combine as vectors; the fire shape is an ellipse with the Anderson (1983) length-to-breadth ratio
  (capped at 5). The rate toward each of the 8 neighbours is the ellipse's extent in that direction (support
  function of an ellipse grown from its rear focus), which avoids the classic 8-neighbour artefact where a head fire
  stalls when the wind is between grid directions.
- Each cell keeps spreading until its flank front could cross it (`residence + cell / R_flank`, capped 6 h).
- CFL rule: internal sub-steps keep spread below 0.9 cell per sub-step; state is reported every 10 minutes.
- Fireline intensity `I = H · w · R` (Byram 1959), `H = 18 000 kJ/kg`.
- A fireline (100 m cleared cell) stops fire unless the approaching intensity exceeds 4 000 kW/m (estimated).
- Not modelled: spotting, crown fire, live fuel moisture, diurnal and terrain-induced wind changes.

Verification (tests/test_core.py): downwind spreads further than upwind; non-burnable cells never burn; drier and
windier weather burns at least as much; firelines stop low-intensity fire; results are deterministic for a seed.
There is **no calibration** against observed 100 m progression (none is available for the AOI). Sensitivity: the
estimated parameters and their ranges are in `config/default.yaml`; changing them is a one-line override.

## 6. Agents, suppression and containment

| Unit | Movement | Capability (intensity limit) | Resource | Cooldown |
|---|---|---|---|---|
| Ground crew | Dijkstra over Tobler hiking speed × 0.6 off-path; water impassable | build 1 cell of fireline per 20 min; direct attack ≤ 350 kW/m | 6 cells then rest | 30 min rest |
| Engine | 20 km/h on open terrain ≤ 15° slope or built-up; 5 km/h through tree cover ≤ 15° (ESTIMATED estate tracks; no road data) | wet line or attack ≤ 1 700 kW/m | 2 000 L, 500 L per cell | 30 min refill + return trip |
| Helicopter | straight line 150 km/h | 3×3 drop: extinguish ≤ 4 000 kW/m, wet the rest | 1 000 L per sortie | 20 min turnaround + return |

Intensity limits follow the common fire-suppression interpretation of fireline intensity (hand tools, engines,
aircraft); exact values are inputs, not validated effectiveness. Units are dispatched 60 min after ignition
(detection + dispatch delay, estimated). The manager refuses duplicate targets, infeasible actions, unreachable
paths and work during cooldown; burning cells are impassable for ground units. Ground units attack a burning cell
from an adjacent cell (they route to the target and stop one cell short).

Fire phases (separate, `runner.containment`):
1. **Active fire**: at least one burning cell.
2. **Spreading**: new cells ignited during the step.
3. **Spread contained**: from step t to the end, no new ignitions, observed for ≥ 3 steps (30 min).
   **Containment time** = end of the last step with spread.
4. **Extinguished**: no burning cells. Reported separately (extinguish time).
Runs not contained within the horizon are reported as not contained; in aggregate statistics they are censored at
the horizon and labelled as such.

## 7. Optimisation levels

| Level | Objective | Constraints | Inputs | Output | Cost |
|---|---|---|---|---|---|
| L1 baseline | minimise travel time to a burning perimeter cell (agents in ID order) | feasibility, no duplicates | perimeter, travel times | assignments | O(A · N log N) |
| L2 risk-aware | maximise Σ value/(eta + work) [ha-eq/h] via Hungarian assignment | feasibility, no duplicates, fire must not arrive before work ends (+10 min margin) | 1-h no-suppression forecast, exposure, perimeter | assignments of idle units | forecast + Dijkstra per agent + O(A·C) |
| L3 dynamic | as L2, all available units replanned every step | as L2 + hysteresis (switch only if 20% better) | as L2 each step | reassignments | as L2 per step |
| L4 resource_optimised | minimise fleet cost subject to look-ahead protected area ≥ 90% of the best available fleet | as L3; unused units held in reserve | 3-h look-ahead rollouts of every fleet subset (23 for 3/2/1) | active fleet + L3 assignments | ≈5 s per evaluation; re-evaluated on wind change ≥ 30° or ≥ 3 m/s |

`value = 1 ha × (1 + w_asset × exposed cells within 300 m that the fire would reach)` for line/wet targets, and
`× number of unburned fuel neighbours` for attack targets. `w_asset` is chosen on tuning seeds only.

## 8. Evaluation protocol

- **Predictive (real data)**: NDWS official train/eval/test splits; thresholds and early stopping on eval; test scored
  once. Metrics: PR-AUC (average precision), ROC-AUC, precision, recall, F1, IoU, Dice, predicted/observed area ratio.
  FireMask = −1 (uncertain) pixels excluded.
- **Interventions (simulated)**: 30 evaluation scenarios (seeded synthetic ignitions and fire-season weather, 50%
  with a 60–135° wind shift), each run with all strategies from identical state. Metrics: burned area, containment
  and extinguish time, exposed built-up cells, water, fireline, unit active hours, travel distance, spread rate,
  computation time. Paired Wilcoxon signed-rank tests against the baseline; wins/losses/ties reported.
- Simulated outcomes measure the relative value of strategies **inside this model**; they are not real-world validated.

## 9. Final-pass additions (December 2026)

### 9.1 Bugs found and fixed in this pass
| # | Bug | Effect before | Fix | Evidence |
|---|---|---|---|---|
| B1 | `assign()` routed ground units INTO the burning target cell, which is impassable, so every crew/engine direct attack was refused | crews and engines could only build lines/wet ahead; the L1 baseline was effectively "helicopter only" (1.0 unit deployed in all 30 scenarios) | route with the target unblocked, stop one cell short (`agents.py`) | baseline now deploys 3.3 units on average; `test_reserved_units_are_never_tasked`, experiments |
| B2 | Every newly ignited cell got the HEAD-fire intensity, also on flanks and the back | crews (≤ 350 kW/m) could never attack anywhere; unrealistic | Byram intensity uses the local rate of the front that enters the cell (`engine.py`, `_ignite(rate=…)`) | flank cells 700–1 200 kW/m vs head 2 700+ kW/m in the seed-104 check |
| B3 | Engines could not enter tree cover at all (68% of the AOI) | engines reached 0–12% of the grid | 5 km/h through gentle tree cover (estimated estate tracks, config `forest_speed_kmh`) | engine reachability 87% |
| B4 | `burned_ha` in earlier results counted burning + burned cells | ambiguous figure | split into `burned_ha`, `burning_ha`, `affected_ha` (= old meaning) | `test_area_breakdown_no_double_counting` |
| B5 | FIRMS key passed on the command line (`--key`), visible in shell history / process list | key exposure risk | key only from `FIRMS_MAP_KEY` env var or git-ignored `.env`; never printed; throttling handled | `test_fetch_firms_requires_key_and_never_prints_it` |
All results in RESULTS.md were regenerated after these fixes; earlier numbers are superseded (git history keeps them).

### 9.2 Short-range forecast (`fireline/forecast.py`)
Ensemble of the physics simulator from the CURRENT state (firelines and wet cells included), no further suppression,
24 members (12 while the dashboard is playing). Member 0 is unperturbed; others perturb wind speed (log-normal,
sd 0.2), wind direction (sd 15°), RH (sd 4 points) and fuel base spread rate R0 (log-normal, sd 0.25). Horizons 10,
30, 60, 120, 240 min. Output per horizon: per-cell probability, affected area mean / P10 / P90, "likely" (p ≥ 0.7) and
"possible" (0.3–0.7) area, and a confidence label from the relative P10–P90 spread of NEW area
(< 0.5 high, < 1.0 medium, else low; a team rule, not a calibrated probability). Weather is held at the current value:
the forecast does not know scripted future changes. This is distinct from the NDWS model (1 km, next day).

### 9.3 Area accounting (`fireline/accounting.py`) — 1 cell = 1 ha
Burned (state burned), burning (state burning), affected = burned + burning (mutually exclusive states, no double
counting), treated = cells ever turned into fireline or wetted. **Protected** = cells affected in the matched
no-suppression counterfactual at the same time that are still unburned fuel under the strategy and were never treated.
The counterfactual is the same scenario (same ignition, weather sequence and duration; the simulator is deterministic,
so no random seed is involved) stepped in lockstep with the strategy run, both in experiments and in the live dashboard
(a mid-run weather change is applied to both). Net reduction = counterfactual affected − affected (includes treated
cells; shown for transparency only). Every figure carries its time: "now", "+h min", or "end of run (480 min)".

### 9.4 Level 4 resource-efficient optimisation (`optimiser.ResourceOptimised`, `fleet_sweep`)
Problem: minimise Σ unit_cost(kind) × n_kind subject to protected_lookahead(fleet) ≥ 0.9 × max over available fleets,
n_kind ≤ available. Unit costs crew 1, engine 2, helicopter 5 are relative planning weights (assumed). Solution:
exhaustive evaluation of every fleet subset by 3-h look-ahead simulation (with the L3 planner tasking the active
units), weather held at its current value. Exhaustive over a small discrete set, so the choice is optimal **only for
that set, horizon, cost weights and persistence-weather assumption**; it is not a global optimum of the real problem.
The sweep also returns the Pareto front (no fleet with lower cost and higher protection), a resource-efficiency curve
(marginal ha per extra cost unit along the front) and what-if rows with one extra unit of each type (to say when
resources are insufficient). The fleet is re-evaluated when the wind direction changes ≥ 30° or the speed ≥ 3 m/s.

### 9.5 Recommendations and simulated alerts
`fireline/recommend.py` builds each recommendation from simulation outputs and attaches its evidence: fire head
direction and expected new area (ensemble), priority zones (connected areas with p ≥ 0.3 by 60 min ranked by expected
ha + asset weight × exposed cells), current unit tasks (the optimiser's own logged reason), minimum fleet (sweep),
request-more-units (what-if gain ≥ max(5 ha, 10%)), safety (share of the front above engine capability) and weather
changes. `fireline/alerts.py` turns the ensemble into SIMULATED settlement alerts (EVACUATE p ≥ 0.5 within 60 min,
WARNING p ≥ 0.3 within 120 min, WATCH p ≥ 0.1 within 240 min, or fire already in the zone) formatted as CAP 1.2
fields with status "Exercise". Nothing is sent. Real delivery is an authority function (India: NDMA/C-DOT SACHET
CAP-based Integrated Alert System, geo-targeted SMS; cell broadcast being added, PIB 30 June 2025).

### 9.6 Fire-activity (ignition proxy) model (`scripts/train_ignition_model.py`)
Region 76–77 E, 11–12 N on a 0.01° (~1.1 km) grid; label = ≥ 1 nominal/high-confidence VIIRS S-NPP vegetation-fire
detection (FIRMS standard processing, type 0) in the cell during the month. Features: static terrain and WorldCover
fractions per cell; month (sin/cos); log detections in the 3×3 neighbourhood in the previous month and previous
12 months; expanding same-month climatology from previous years only (no future information). Time split:
train 2014–2021, validation 2022–2023 (model choice, early stopping, threshold), test 2024–2026/09 scored once.
Baselines: climatology only, logistic regression; main model LightGBM. Applied to the 64×64 AOI with the same
1 km statistics computed by a moving window on the 100 m layers; the monthly maps weight Monte Carlo ignitions in
the risk map. If the model is absent, uniform ignitions are used and labelled as the fallback.

### 9.7 Live dashboard
`fireline/live.IncidentSession` steps the simulator, agents and counterfactual one 10-minute step at a time using
the same `runner.advance()` as the experiments (tested to give identical results to `run_scenario`). Controls: run,
pause, +10 min, +1 h, reset, change weather now. All KPI cards, maps, tables and recommendations are computed from
that session; nothing is pre-recorded.

## 10. Organiser additions (Adaption AI) and teammate review items

### 10.1 Adaption AI (mandatory platform) — what it does here and what it does not
Adaption's documented capabilities are language-model data tools (Python SDK `adaption`, API
`api.prod.adaptionlabs.ai`): dataset upload, Adaptive Data augmentation, evaluation, translation/localisation,
Autoscientist fine-tuning, chat completions. It does not generate numeric fire/weather data, so it is used for the
**language layer**, where it is genuinely useful, and never for the physics or the metrics:
1. **Briefing dataset** (`scripts/build_briefing_dataset.py`): 240 simulated incident snapshots (train seeds
   1000–1239) → prompt (facts) + reference briefing; 40 hold-out incidents (seeds 2000–2039) are never uploaded.
   Experiment seeds are not used. All rows are labelled `simulated`.
2. **Adaptive Data + evaluation** (`scripts/adaption_pipeline.py adapt`): upload, credit estimate first, adapt,
   download, Adaption's own evaluation. `translate` adds Tamil/Kannada/Malayalam rows.
3. **Grounded generation** (`fireline/adaption_ai.py`): the dashboard's incident briefing and alert translations
   come from an Adaption-served model. `briefing.check_grounding` extracts every number from the generated text and
   rejects it unless each number appears in the simulation facts (identifiers like Z4/ENG-1 excepted); rejected output
   is shown for transparency and the deterministic template is used.
4. **Evaluation** (`adaption_pipeline.py eval-briefings`): on hold-out incidents, grounding pass rate, key-fact
   coverage, latency.
5. **Offline fallback**: no key / no package / no network → template text, labelled as such. The offline core is
   unchanged.

### 10.2 Explainable AI and confidence (`scripts/explain_models.py`)
Exact TreeSHAP (LightGBM `pred_contrib`) on held-out test data for both learned models (mean |SHAP|, signed SHAP for
positive and negative samples, and per-cell SHAP for the AOI March fire-activity map); reliability tables with expected
calibration error as the "prediction confidence"; threshold sweeps (precision/recall/F1) with the threshold chosen on
validation marked (test-optimal value shown only as a reference, never used).

### 10.3 Hazard-aware route planning
Ground routes are Dijkstra paths on terrain-dependent speed. Burning cells are impassable; cells that the
no-suppression forecast says the fire reaches within 30 min are crossed 4× slower (soft avoidance, so the final
approach to a direct-attack cell is still possible). When the fire reaches a planned cell, the unit re-routes to the
same target if the detour is ≤ 1.5× the remaining route, otherwise it is released for re-tasking. Ablation in
RESULTS.md: the safety rule changes affected area by +1.7 ha (baseline) and +5.2 ha (L3), neither significant.

### 10.4 Weather intelligence and settlement vulnerability
A weather change stores the ensemble forecast made from the same state with the old and the new weather (before/after
maps and areas). Settlements = WorldCover built-up clusters + 100 m buffer, with forecast probability per horizon,
earliest median ETA, simulated alert level, and a status that separates a *risk estimate* from *fire present in the
simulation*; neither is a confirmed real emergency.

### 10.5 Tuning set enlarged
`asset_weight` tuning seeds were increased from 10 to 20 (seeds 0–19) because with 10 seeds the selected weight
changed between code versions (noise). Evaluation seeds (100–129) were never used for tuning.

### 10.6 Teammate suggestions not adopted (and why)
"Improve LightGBM performance": no further tuning on the test data (it would leak); the operating threshold remains
the validation choice. "Fuel constraints" for vehicles: no fuel data or consumption model exists; water capacity,
refill and crew rest are modelled instead. "Animated progression": the live tab steps the real simulation; no
pre-rendered animation.

### 10.7 Adaption AI — measured results (19 Dec 2026, model gemma-4-26b-a4b-it served by Adaption)
- Connectivity check: 9 models listed (reports/adaption/check.json).
- Grounded briefings on the 40 hold-out incidents (never uploaded): 40/40 accepted, 100 % passed the number check,
  all three key figures (affected, protected, 120-min forecast) present in every briefing, mean latency 2.8 s
  (reports/adaption/briefing_eval.json). The number check verifies that no number is invented; it does not verify
  wording or judgement.
- qwen3.5-397b returned empty content through the chat endpoint in our test (the template fallback was used), so the
  default model is gemma-4-26b-a4b-it (override with ADAPTION_MODEL).
- Alert translation into Tamil, Kannada, Malayalam and Hindi: all 8 samples kept the zone identifiers and numbers
  (reports/adaption/translation_samples.json). Not reviewed by native speakers.
- Adaptive Data on the 240-row training briefing dataset: credit estimate 3 credits, ~13 min then a full run (dataset 44891dd4-3559-4948-ad24-07f1f95b456f): 240/240 rows adapted, status succeeded. Adaption's own
  evaluation: quality grade A -> A, score 9.0 -> 9.5 (+5.6 %), completion quality 9.79 -> 9.98 (+1.9 %), prompt quality
  8.88 -> 8.99 (+1.2 %), percentile 33 against Adaption's reference set (reports/adaption/adapt.json). The adapted rows are
  in data/processed/adaption/briefing_train_adapted.csv (SIMULATED source incidents; the enhanced text is AI-generated and
  has not been grounding-checked row by row). These scores are Adaption's LLM-judged quality metrics, not a fire-model metric.

## 11. 12th-hour mission THE WIND SHIFT and improvement round

### 11.1 Disruptions (`fireline/disruption.py`)
One event at one step can reverse the wind (+180°), scale its speed, take one unit out of service for good and start a
second fire. "auto" choices are deterministic. The failed unit is the most capable unit that is engaged. The second
fire starts on a burnable cell that is ≥ 15 cells from any burnt cell and ≥ 5 cells from the edge, chosen with seed
10,000 + scenario seed. The weather list is edited from the current step on, for both the strategy run and its
counterfactual. Nothing is reset.

### 11.2 Autonomous re-planning (`IncidentSession._detect_change`, `_replan_now`)
At every step the monitor compares the wind (thresholds as for L4: 30°, 3 m/s), the number of fire fronts and the
failed units with the previous step. On any change, every available unit is re-planned at once, even under L1/L2,
which normally plan only for idle units. The re-planning time and the task changes are logged.

### 11.3 Multi-fire coordination (`optimiser.fire_fronts`, `RiskAware._cover_fronts`)
Fronts are connected components of the burning cells together with their forecast reach, joined within 2 cells. The
candidate shortlist keeps the best cells of every front. After the Hungarian assignment, each uncovered growing front
(largest first) receives the agent with the best feasible score for it, but only if that agent's own front keeps at
least one unit. A forced move bypasses the hysteresis.

### 11.4 Original vs adapted comparison (`run_disruption`, `scripts/run_disruption_experiments.py`)
The pre-disruption history is run once and cloned for both continuations. Statistics are the same as in §8: a
bootstrap CI of the mean paired difference, and a two-sided Wilcoxon signed-rank test on the non-zero differences.

### 11.5 Equal-budget experiments (`scripts/run_budget_experiments.py`)
Six fleets of increasing relative cost (1 to 12). L1 and L3 are run on the same 30 scenarios with the same fleet. The
equal-protection target is 80 % of what L1 protects with the full fleet; we compare the cheapest fleet that reaches it.

### 11.6 Model improvement round
- **Spread:** four candidates (current; +10 engineered features; slower learning; no inverse-probability weights),
  selected on the NDWS eval split. Test was scored once, for the selected candidate and the current model.
- **Fire activity:** four candidates (current; +8 history features; regularised; class-weighted), selected on 2022–23.
  Test was scored once.
- **Adoption rule:** a candidate is adopted only if it gains ≥ 0.005 on validation AND does not lose on test. Neither
  model was adopted as primary (RESULTS §8).

### 11.7 Configuration fix
`optimiser.asset_weight` in config was 5.0, but the experiments used the tuned value 0.0, so the dashboard planner
differed from the evaluated planner. Config now holds 0.0. The vulnerability map keeps its own weight of 5. All
experiments and the demo incident were re-run after the fix. Smart vs simple dispatch: −26.8 ha (p = 0.013), which
was −26.5 before the multi-front rule.
