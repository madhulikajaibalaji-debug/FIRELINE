# Fireline: complete technical documentation

Dec 19, 2026 · @Gopi

## Summary

Fireline is an offline wildfire decision-support system for OOTY HACKS 2026, Mission 01. It forecasts how a fire spreads across the Parsons Valley area of the Nilgiris, compares containment strategies against a matched no-suppression run, and recommends where to send crews, engines and a helicopter. Every number below comes from a saved run in the repository; nothing is estimated by hand.

| Headline | Value | Where it comes from |
| --- | --- | --- |
| Spread model (LightGBM) PR-AUC on held-out test | 0.249 (95% CI 0.237 to 0.258) vs 0.224 logistic regression, 0.107 persistence | reports/spread\_model\_metrics.json |
| Spread model plain accuracy | 97.3%, but always guessing “no fire” scores 98.75% (see Accuracy section) | derived from the same file |
| Fire-activity model (LightGBM) PR-AUC on 2024 to 2026 | 0.057 vs 0.046 climatology, 0.052 logistic regression | reports/ignition\_model\_metrics.json |
| Best strategy vs simple baseline (30 simulated fires) | 26.8 ha less land affected (13 better, 2 worse, p = 0.013) | results/experiments\_summary.json |
| Resource-optimised strategy vs best strategy | 1.6 fewer units (26 of 30 fires), 12.2 ha more affected | same |
| Adaption AI briefings on 40 unseen incidents | 40 of 40 passed the number check | reports/adaption/briefing\_eval.json |
| Automated tests | 52 pass, also from a fresh unzip | reports/test\_results.txt |

Data types are kept apart throughout: observed (satellite and terrain data), derived (features computed from them), simulated (fire runs from our simulator) and synthetic (test weather and scenarios).

## Models used

Fireline uses five models. Two are trained machine-learning models, each compared against simpler baselines; the other three are physics, forecasting and planning models that are not trained.

| Model | Type | What it does | Trained on | Baselines | Used in the app for |
| --- | --- | --- | --- | --- | --- |
| Fire-spread simulator | Rothermel-structured cellular automaton (not trained) | Moves the fire front cell by cell every 10 minutes on a 64 x 64 grid of 100 m cells, using fuel, slope, wind and humidity | Not trained; parameters from fire-science literature | No-suppression run of the same fire (counterfactual) | Live map, all strategy results |
| Ensemble forecast | Monte Carlo over the simulator | Runs 24 copies with perturbed wind speed, wind direction, humidity and spread rate; gives mean and P10 to P90 burned area at 10, 30, 60, 120 and 240 min, plus a confidence label | Not trained | Single deterministic run | Fire prediction tab, route safety, alerts |
| Next-day spread model | LightGBM, 17 features, seed 42 | Predicts which 1 km pixels burn tomorrow | NDWS (Huot et al. 2022), USA, 1 km daily; official train / eval / test splits | Persistence (tomorrow = today), logistic regression; published conv-autoencoder 0.284 and random forest 0.225 AP for reference | Benchmark for observed-fire skill, Explainable AI tab, Hour-12 validation. Not applied to the 100 m Nilgiris grid (wrong scale) |
| Fire-activity model (ignition proxy) | LightGBM, 15 features | Predicts the chance of at least one VIIRS satellite fire detection in a \~1 km cell in a given month | NASA FIRMS VIIRS S-NPP 2014 to 2021 (train), 2022 to 2023 (validation), 2024 to 2026 (test), Nilgiris region 76 to 77 E, 11 to 12 N | Monthly climatology, logistic regression | Weights where fires start in the risk map and Monte Carlo |
| Containment planner | Rule and optimisation layers L1 to L4 (Hungarian assignment, 3-hour look-ahead fleet search) | Decides which unit goes where and how many units to commit | Not trained; one weight tuned on separate seeds 0 to 19 | L1 nearest-fire baseline and no suppression | Command centre, strategy comparison |

The text layer (incident briefings and translated alerts) uses a language model served by Adaption AI (default gemma-4-26b-a4b-it). It only rewords numbers produced by the models above and is covered in the Adaption AI section.

**Why LightGBM.** It handles mixed tabular features, trains in about two minutes on a laptop CPU, and gives exact per-prediction explanations (TreeSHAP). Deep image models (U-Nets) were left out to keep the 24-hour build reliable; the published conv-autoencoder scores 0.284 AP on NDWS against our 0.249.

**Most important features (TreeSHAP).** Spread model: distance to the current fire and the share of burning cells in the 5 x 5 neighbourhood. Fire-activity model: month (season) and the share of grassland.

## Accuracy and all model metrics

The main score is PR-AUC (average precision), because fire pixels are rare: 1.25% of spread test pixels and 0.33% of fire-activity test cells. On data that rare, a model that always says “no fire” already gets 98.75% and 99.67% plain accuracy, while finding zero fires. So plain accuracy is shown below, but it is not used to choose models.

All scores are on the held-out test data, which was scored once. Each decision threshold was chosen on the validation split and then frozen.

### Next-day spread model (NDWS test: 6,727,699 pixels, 84,331 fire)

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | IoU | Threshold | Plain accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LightGBM (chosen) | 0.249 | 0.896 | 0.239 | 0.516 | 0.327 | 0.195 | 0.113 | 97.3% |
| Logistic regression | 0.224 | 0.904 | 0.275 | 0.456 | 0.343 | 0.207 | 0.158 | 97.8% |
| Persistence | 0.107 | 0.633 | 0.357 | 0.273 | 0.309 | 0.183 | 0.5 | 98.5% |
| Always “no fire” | n/a | 0.5 | n/a | 0 | 0 | 0 | n/a | 98.75% |

LightGBM PR-AUC 95% bootstrap CI: 0.237 to 0.258. It finds 52% of next-day fire pixels, against 27% for persistence. Its threshold favours recall, so it predicts about 2.2 times the observed fire area; that is why its plain accuracy is lower than persistence. Logistic regression has a slightly higher F1 at its own threshold; LightGBM was chosen on validation PR-AUC (0.184 vs 0.155). Published NDWS results for context (Huot et al. 2022): conv-autoencoder 0.284, random forest 0.225, logistic regression 0.198, persistence 0.115.

### Fire-activity model (FIRMS test 2024 to 2026: 330,000 cell-months, 1,092 with fire)

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | Brier | Plain accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LightGBM (chosen) | 0.057 | 0.896 | 0.137 | 0.080 | 0.101 | 0.00321 | 99.53% |
| Logistic regression | 0.052 | 0.876 | 0.130 | 0.103 | 0.115 | 0.00321 | 99.48% |
| Climatology (past fires in same month) | 0.046 | 0.815 | 0.107 | 0.067 | 0.082 | n/a | 99.51% |
| Always “no fire” | n/a | 0.5 | n/a | 0 | 0 | n/a | 99.67% |

The base rate is 0.33%, so a PR-AUC of 0.057 is about 17 times better than chance, and 24% better than climatology. Skill over climatology is modest; this is an activity proxy, not a precise ignition predictor. Validation PR-AUC (2022 to 2023): LightGBM 0.086, logistic regression 0.068, climatology 0.068.

### Calibration

Expected calibration error (ECE) is 0.0015 for the spread model and 0.00045 for the fire-activity model: predicted probabilities match observed rates closely, so they can be read as real chances. Reliability curves and threshold sweeps are in the Explainable AI tab (reports/explain\_\*.json).

### Plain accuracy, computed

Accuracy = (true positives + true negatives) / all pixels. For the chosen spread model: 43,539 fires correctly found, 138,761 false alarms, 40,792 fires missed, out of 6.7 million pixels. The simulator and strategies have no accuracy score, because there is no observed 100 m fire progression for the area to compare against; they are judged by paired comparisons instead.

## Datasets and provenance

The official problem statement says the organisers provide the core datasets. Until those arrive, the public datasets below stand in for them or supplement them; switching is one setting (`sources.core_source` in config/default.yaml).

| Dataset | Kind | Used for | Status | Licence |
| --- | --- | --- | --- | --- |
| Copernicus DEM GLO-30, tile N11 E076 | Observed | Elevation, slope, aspect, hillshade, travel speed | Bundled | Copernicus DEM licence |
| ESA WorldCover 10 m 2021 v200 | Observed | Land cover, which gives estimated fuels, non-burnable areas, built-up exposure | Bundled clip | CC BY 4.0 |
| Next Day Wildfire Spread (NDWS), Huot et al. 2022 | Observed (USA) | Train and test the spread model | Downloaded (1.6 GB, not in ZIP) | CC BY 4.0 |
| NASA FIRMS VIIRS S-NPP 375 m, standard processing, Jan 2013 to Sep 2026, 76 to 77 E, 11 to 12 N | Observed | Fire-activity labels and fire-history features | 9,904 detections downloaded with the team key; 8,766 after filtering to nominal/high confidence, vegetation fires, no duplicates; CSV bundled | NASA open data |
| Regional terrain and land-cover summary (0.01 degree grid) | Derived | Static features for the fire-activity model | Bundled | as above |
| Scenario weather and ignitions (seeds 0 to 19 tuning, 100 to 129 evaluation) | Synthetic | Strategy experiments | Generated reproducibly from seeds | n/a |
| Fire runs, forecasts, strategy results | Simulated | All results tables | Regenerated by scripts | n/a |
| 240 training and 40 hold-out incident briefings | Simulated | Adaption AI dataset and evaluation | data/processed/adaption | n/a |

ERA5-Land weather and OpenStreetMap roads are supported by adapters but not bundled. Full citations are in docs/DATASETS.md. FIRMS points are satellite hotspots at overpass time, not burned area or confirmed ignition points.

**Study area.** Parsons Valley / Wenlock Downs, Nilgiris, centred at 76.64 E, 11.40 N: a 6.4 x 6.4 km grid of 100 m cells in UTM zone 43N (EPSG:32643). 1 cell = 1 hectare.

## Simulator, resources and strategies

One simulation state drives everything: the live map, the forecast, the strategies and every metric.

### Fire-spread simulator

- **Spread rate:** Rothermel-structured. A base rate per fuel type is scaled by wind, slope and dead-fuel moisture (from humidity and temperature, 1-hour lag), and spread follows an ellipse in the wind direction.
- **Time:** 10-minute steps, with smaller sub-steps when spread is fast so the fire never jumps more than one cell per sub-step.
- **Intensity:** Byram fireline intensity uses the local spread rate of the front entering each cell, so the head of the fire is hotter than the flanks.
- **Fuels** (estimated from land cover): tree cover, shrubland, grassland, cropland, wetland. Grass spreads fastest and is most wind-sensitive. Built-up, bare land and water do not burn.
- **Cell states:** non-burnable, fuel, burning, burned, wetted by water drop, fireline.
- **Firelines** are crossed only by fires above about 4,000 kW/m (estimated).

### Resources

| Unit | Default count | Speed | Can attack fires up to | Notes |
| --- | --- | --- | --- | --- |
| Hand crew | 3 | Walking speed by slope (Tobler) x 0.6 | 350 kW/m | 20 min per 100 m of line, rests after 6 cells |
| Engine | 2 | 20 km/h on open slopes up to 15 degrees, 5 km/h through tree cover | 1,700 kW/m | 2,000 L water, 500 L per cell, 30 min refill |
| Helicopter | 1 | 150 km/h straight line | 4,000 kW/m | 1,000 L drop wets 9 cells for 60 min |

No unit can act for the first 60 minutes (detection and dispatch). Ground units attack from the next cell. Routes avoid cells the fire is predicted to reach within 30 minutes by treating them as 4 times slower to cross; if the safe detour is too long, the unit is released for another task. These limits are estimated inputs from common fire-suppression guidance.

### Strategy levels

1. **L1 Baseline:** each unit goes to the nearest reachable part of the fire it is able to fight.
2. **L2 Risk-aware:** assigns units to targets with the Hungarian algorithm, scoring protected value (area plus exposed buildings) per hour of travel and work, using the forecast.
3. **L3 Dynamic:** L2 re-planned every step; a unit switches target only if the new one scores at least 20% better.
4. **L4 Resource-optimised:** tries every combination of available units (23 fleets, plus “one more unit” what-ifs) over a 3-hour look-ahead, then commits the cheapest fleet that reaches at least 90% of the best fleet’s protected area. Relative costs: crew 1, engine 2, helicopter 5. It re-plans when the wind turns 30 degrees or changes by 3 m/s, and shows the cost vs protection trade-off (Pareto front).

### Accounting

Affected = burned + still burning. Protected = cells that burn in a matched no-suppression run of the same fire and weather, but are still unburned in the strategy run. Cells wetted or cut for firelines are never counted as saved. Containment = no new burning cells for 30 minutes.

### Forecast, alerts, recommendations

The 24-member forecast perturbs wind speed (20%), wind direction (15 degrees), humidity (4 points) and spread rate (25%). Confidence is high, medium or low from the P10 to P90 spread. Recommendations always show their evidence (forecast, intensity, exposed settlements). Evacuation alerts (EVACUATE, WARNING, WATCH) follow the CAP message format, are marked “Exercise” and are never sent.

## Strategy results (simulated)

Across 30 paired simulated fires, every strategy cuts the affected area by more than half against no suppression. L3 Dynamic beats the L1 baseline with statistical significance, and L4 achieves close to L3’s result with 1.6 fewer units. All strategies face the same fires and weather (evaluation seeds 100 to 129, results at 8 hours). The one tuned weight was chosen on separate seeds 0 to 19.

| Strategy | Affected ha, mean \[95% CI\] | Protected ha \[95% CI\] | Units deployed | Relative cost | Travel km | Agent-hours |
| --- | --- | --- | --- | --- | --- | --- |
| No suppression | 372.1 \[280.7, 470.8\] | 0 | 0 | 0 | 0 | 0 |
| L1 Baseline | 161.9 \[76.8, 256.5\] | 200.6 \[159.6, 247.3\] | 3.3 | 9.0 | 49.8 | 5.5 |
| L2 Risk-aware | 131.3 \[60.7, 213.3\] | 226.9 \[183.7, 270.6\] | 3.6 | 9.5 | 51.8 | 6.3 |
| L3 Dynamic | 135.1 \[62.4, 221.2\] | 223.7 \[182.2, 266.6\] | 3.7 | 9.6 | 52.9 | 6.6 |
| L4 Resource-optimised | 147.3 \[68.3, 237.0\] | 213.9 \[173.9, 253.9\] | 2.1 | 6.7 | 43.2 | 3.7 |

Confidence intervals are bootstrap 95%. They are wide because fire size varies a lot between scenarios (median affected is 6 ha for every strategy, but strong-wind grass fires reach 300 to 430 ha). The paired comparisons below remove that variation.

| Paired comparison | Difference \[95% CI\] | Better / worse / tie | Wilcoxon p |
| --- | --- | --- | --- |
| L3 vs L1, affected ha | -26.8 \[-60.5, 1.9\] | 13 / 2 / 15 | 0.013 |
| L2 vs L1, affected ha | -30.6 \[-66.3, 5.2\] | 11 / 4 / 15 | 0.083 |
| L4 vs L3, units deployed | -1.6 \[-2.0, -1.3\] | 26 / 0 / 4 | < 0.001 |
| L4 vs L3, travel km | -9.7 \[-15.3, -5.1\] | 20 / 6 / 4 | < 0.001 |
| L4 vs L3, agent-hours | -2.9 \[-4.8, -1.4\] | 22 / 4 / 4 | < 0.001 |
| L4 vs L3, protected ha per cost unit | +11.3 \[7.0, 15.6\] | 24 / 2 / 4 | < 0.001 |
| L4 vs L3, affected ha | +12.2 \[1.8, 25.8\] | 2 / 9 / 19 | 0.070 |

**Trade-off:** L3 and L2 burn the least; L4 gives the most protection per unit of cost. L3 uses slightly more units and travel than L1 (0.4 units, p = 0.004).

**By condition:** in moderate wind (under 7 m/s), all smart strategies hold fires to 8 to 10 ha on average against 23 ha for L1. In strong wind, all strategies struggle (269 to 321 ha).

**Route-safety check:** with safe routing switched off, affected area changes by +1.7 ha (L1, p = 0.23) and +4.6 ha (L3, p = 0.39). That difference is not significant, so the safety rule protects crews at no clear cost.

**Demo incident (dashboard default, one fire):** no suppression 582 ha; L1 122 ha affected, 436 ha protected with 5 units; L3 243 ha; L4 177 ha with 3 units. On this single fire the simple baseline happens to win. One fire is not evidence, which is why the 30-fire comparison is the main result.

Results were re-run on 19 Dec 2026 evening after two changes. First, the multi-fire coordination rule was added. Second, a config fix: the dashboard planner now uses the asset weight chosen on tuning seeds (0.0), the same weight the experiments use.

## 12th-hour mission: The Wind Shift

Adapting to the disruption cuts the extra burned area by 29 ha for L3 (24 of 30 fires, p = 0.010) and by 61 ha for L4 (24 of 30, p = 0.001). A unit reaches the new fire after a median 10 minutes instead of 70. At 180 minutes into each of 30 simulated fires, the running incident gets an identical disruption, with no restart:

- the wind reverses and blows 1.5 times faster
- the most capable engaged unit fails for good
- a second fire starts at least 1.5 km away

From that identical state, the incident is run to 8 hours twice. In the **original** run, the old plan keeps using the old weather and learns of the new fire only after the 60-minute dispatch delay. In the **adapted** run, every unit is re-planned at once across all fire fronts.

| Strategy | Extra burned area after disruption, original to adapted (ha) | Difference \[95% CI\] | Adapted better / worse | p | Median re-planning time |
| --- | --- | --- | --- | --- | --- |
| L1 Baseline | 606.4 to 594.7 | -11.6 \[-24.5, -0.4\] | 11 / 7 | 0.12 | 9 ms |
| L3 Dynamic | 546.5 to 517.4 | -29.2 \[-66.0, 0.0\] | 24 / 6 | 0.010 | 15 ms |
| L4 Resource-optimised | 584.6 to 523.3 | -61.3 \[-121.5, -16.1\] | 24 / 6 | 0.001 | 2.2 s |

All the PDF’s operating rules are enforced and tested:

- the simulation is never restarted
- burned land stays burned
- resources already used stay counted
- a failed unit is never reused (0 of 180 runs)
- no units are added
- units never jump between cells

In the dashboard, Command centre, then “12th-hour mission”, then “Trigger disruption NOW” applies the disruption live and shows original vs adapted for that incident. The “Wind Shift (12th hour)” tab shows the 30-fire results. Details: docs/WIND\_SHIFT.md.

## Model improvement round and resource efficiency

Neither model improved reliably, so both current models stay. New candidates were chosen on validation data only. The test data was scored once, for the chosen candidate and for the current model.

| Model | Current: validation / test PR-AUC | Best new candidate: validation / test PR-AUC | Decision |
| --- | --- | --- | --- |
| Next-day spread | 0.184 / 0.249 | 0.193 / 0.250 (10 new features, slower learning) | Kept current: +0.001 on test is within noise; F1 rose 0.327 to 0.338 |
| Fire activity | 0.086 / 0.057 | 0.124 / 0.043 (8 more fire-history features) | Kept current: the validation gain did not hold on 2024 to 2026 |

**Fire-activity diagnosis.**

- **What the labels are:** cell-months, not cell-days. 67% of positive cell-months rest on a single satellite detection, and the labels include managed and agricultural burning. They measure satellite-observed fire activity, not ignitions.
- **How skill varies:** test PR-AUC changes a lot by year (0.079 in 2024, 0.021 in 2025, 0.080 in 2026). It is 0.085 in the highlands against 0.046 in the plains, and 0.061 in the January to April fire season against 0.007 in the rest of the year.
- **Calibration:** ECE is 0.0004.
- **Decision:** the model is kept as a low-confidence fire-activity indicator, not a reliable ignition predictor.

**Equal budgets.** Smart dispatch (L3) and simple dispatch (L1) were given exactly the same fleet, at six budget levels, on the same 30 fires. L3 leaves less land affected at every level: -1.2, -4.3, -11.1, -12.8, -26.1 and -26.8 ha. Every level has p ≤ 0.014. At mid-size budgets L3 also uses about 620 L less water (p < 0.01), but it uses about 1 more unit-hour. For the same protection target (80% of what L1 protects with the full fleet), L3 needs a cheaper fleet in 4 fires and never needs a more expensive one.

## Adaption AI

Adaption AI (adaptionlabs.ai) is required by the organisers. Its tools work on text and language-model data, so Fireline uses it for the language layer only. The fire models, forecast, planner and metrics never depend on it, and the app works fully offline without it.

| Use | What happens | Result |
| --- | --- | --- |
| Incident briefings | An Adaption-served model (default gemma-4-26b-a4b-it) rewrites the simulation’s facts as a short report for the incident commander. A number check rejects any text with a number not produced by the simulation, and the template report is shown instead | 40 of 40 unseen incidents accepted, 100% passed the number check, key figures present in all, 2.8 s average, about 100 words |
| Multilingual alerts | Simulated evacuation alerts translated into Tamil, Kannada, Malayalam and Hindi, with the same number check | 8 of 8 samples kept all numbers and zone names; not yet checked by native speakers |
| Adaptive Data | 240 simulated training briefings uploaded, improved and scored by Adaption (dataset 44891dd4) | Adaption’s quality grade A before and after; score 9.0 to 9.5 (+5.6%); completion quality 9.79 to 9.98; prompt quality 8.88 to 8.99 |

The 40 hold-out incidents were never uploaded. The Adaptive Data scores are Adaption’s own text-quality ratings, not a fire-model metric. The number check verifies that no number is invented; it does not check wording or judgement.

**Key setup:** set `ADAPTION_API_KEY` (environment variable, a `.env` file in the project folder, or the sidebar box). Optional `ADAPTION_MODEL` picks another model. Without a key, the panel shows the offline template and says why. Reports: reports/adaption/.

## Dashboard, Hour-12 data, limitations, how to run

### Dashboard tabs (Streamlit + Plotly, offline)

| Tab | What it shows |
| --- | --- |
| Command centre (live) | Map with fire, units and their routes; run, pause, step; change wind, humidity or temperature mid-incident; KPI cards; recommendations; AI briefing and translated alerts |
| Fire prediction | Burn-probability maps at 10, 30, 60, 120 and 240 min with P10 to P90 area and confidence |
| Weather intelligence | Forecast before and after the last weather change |
| Vulnerability and routes | Settlements ranked by exposure and arrival time; hazard zones that routes avoid |
| Risk and ignition | Monte Carlo risk map weighted by the fire-activity model |
| Explainable AI | SHAP feature effects, calibration curves, threshold trade-offs, why each unit was sent |
| Strategy comparison | All five strategies on the current incident, side by side |
| Performance analytics | 30-fire results, paired tests, by-condition table |
| Predictive models | Model metrics and baselines |
| Adaption AI | Connection status, Adaptive Data run, briefing evaluation |
| Alerts and methods, Data and provenance, About | Alert log, methods, every dataset with source and licence |

### Hour-12 organiser dataset

`scripts/hour12_inspect.py` reports format, coordinate system, coverage and quality without changing anything. Then one of three paths:

- **Labelled fire data:** `hour12_validate.py` scores the frozen spread model; its file fingerprint is checked, with no retraining or threshold change. A rehearsal on NDWS test reproduced our metrics exactly.
- **Terrain or fuel rasters:** `hour12_integrate.py` reprojects them onto the grid.
- **Point detections:** loaded through the points adapter.

Organiser data always takes priority over the public stand-ins. Steps are in docs/HOUR12.md.

### Main limitations

1. Fuels are estimated from land cover; there is no fuel-load data for the area.
2. The simulator is not calibrated against observed 100 m fire progression, because none exists for the area. It has no spotting or crown fire.
3. Scenario weather is synthetic, within fire-season ranges (wind 4 to 10 m/s, 24 to 32 C, humidity 12 to 35%).
4. Unit capabilities and speeds are estimated inputs. There is no road network; engines use open gentle terrain.
5. The spread model is a 1 km daily USA model. It is used as a benchmark, not on the 100 m Nilgiris grid.
6. The fire-activity model predicts satellite hotspots, a proxy for ignitions, with modest skill over climatology.
7. Strategy results are simulated; protected area is measured against a simulated no-suppression run.
8. AI translations have not been reviewed by native speakers.

All 15 limitations are in docs/LIMITATIONS.md.

### How to run (Windows PowerShell)

```powershell
cd fireline
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Set-Content -Path .env -Value "ADAPTION_API_KEY=<your key>" -Encoding ascii   # optional, enables AI briefings
streamlit run app\streamlit_app.py      # opens http://localhost:8501
python -m pytest -q                     # 52 tests, about 1 minute
```

The processed grid, trained models, reports and results are bundled, so it runs without internet. To reproduce results from scratch: `scripts/train_spread_model.py`, `scripts/train_ignition_model.py`, `scripts/run_experiments.py`, `scripts/explain_models.py`, `scripts/make_report.py` (full commands in README.md). All randomness is seeded (model seed 42, scenario seeds 0 to 19 and 100 to 129).

### Sources

- Huot, F. et al. (2022). Next Day Wildfire Spread. IEEE TGRS. arXiv:2112.02447
- Schroeder, W. et al. (2014). The new VIIRS 375 m active fire detection data product. Remote Sensing of Environment 143:85-96
- Zanaga, D. et al. (2022). ESA WorldCover 10 m 2021 v200. doi:10.5281/zenodo.7254221
- NASA FIRMS, https://earthdata.nasa.gov/firms
- Adaption AI documentation, https://docs.adaptionlabs.ai
