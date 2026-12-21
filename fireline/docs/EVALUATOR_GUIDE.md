# Evaluator guide (5 minutes)

**What Fireline does.** It simulates a wildfire on real terrain near Ooty (64 × 64 cells of 100 m, 10-minute steps),
forecasts where it goes next, and dispatches a limited fleet (3 crews, 2 engines, 1 helicopter by default) under
movement, capacity and cooldown constraints. It measures how much area each strategy protects against the same fire
left alone, and how many resources that costs.

**Questions the command centre answers**
| Question | Where |
|---|---|
| Where will the fire spread next? | forecast contours on the map (+10…240 min), "Fire is moving …" recommendation |
| How much area without intervention? | KPI "Predicted affected +120 min" (P10–P90) and the projection table "without suppression" |
| How much can be protected? | KPI "Protected vs no suppression" (matched counterfactual), green cells on the map, projection table |
| How many resources are needed? Can we protect more with fewer? | "Run fleet optimisation": minimum fleet, Pareto front, efficiency curve |
| Which locations first? | priority zones, unit assignments with their reasons |
| What if wind/weather changes? | "Change the weather NOW" → forecast, zones, fleet and tasks are recomputed |
| Who must be warned? | simulated settlement alerts (EVACUATE / WARNING / WATCH, CAP format, nothing sent); Vulnerability & routes tab |
| Why did the system decide this? | Explainable AI tab (SHAP, confidence, unit decision reasons) |
| 12th hour: what if the wind reverses, a unit fails and a second fire starts? | Command centre → ⚡ 12th-hour mission → Trigger disruption NOW; Wind Shift (12th hour) tab for 30 paired fires (docs/WIND_SHIFT.md) |
| Where does Adaption AI come in? | AI briefing panel under the map and the Adaption AI tab (grounded text, local-language alerts, dataset adaptation) |

**12th-hour demo (2 minutes):** +1 h twice → open "⚡ 12th-hour mission: THE WIND SHIFT" → Trigger disruption NOW →
read the panel (re-planning time, task changes, alerts before → after, original vs adapted for this incident) → +1 h:
the map shows the reversed wind arrow, the new fire (star), the failed unit (red X) and units going to both fires →
"Wind Shift (12th hour)" tab: over 30 paired fires adapting cuts the extra burned area by 29 ha for L3 (24 of 30 fires,
p = 0.010) and by 61 ha for L4 (p = 0.001); a unit reaches the new fire after a median 10 min instead of 70.

**Demo story (about 3 minutes)**
1. Command centre: press **+1 h**. Units dispatch after the 60-min detection/dispatch delay; KPI cards, forecast
   contours, recommendations and alerts update from the live simulation.
2. Press **+1 h** again, then open "Change the weather NOW", swing the wind to e.g. 170° and apply. The forecast
   contours turn, recommendations say the plan was re-evaluated, and the counterfactual gets the same weather.
3. Press **Run fleet optimisation now**: every subset of the fleet is simulated 3 h ahead; the star is the cheapest
   fleet that keeps ≥ 90 % of the best protection; "what-if +1 unit" points show whether more units would help.
4. Risk & ignition: the FIRMS-trained fire-activity map for the chosen month (March is the fire season peak)
   weights the Monte Carlo ignitions of the burn-probability map.
5. Strategy comparison → run: all five strategies on the same incident. In this particular default incident the
   L1 baseline happens to do best; single incidents can go either way, which is why the Experiments tab exists.
6. Experiments: 30 paired scenarios with confidence intervals, paired tests and a by-condition breakdown.

**Honest reading of the results** (all numbers from [RESULTS.md](RESULTS.md))
- Spread model (real NDWS test data, 1 km next day): LightGBM PR-AUC 0.249 vs persistence 0.107 and logistic
  regression 0.224 (paper: 0.284 for a convolutional autoencoder, 0.225 random forest).
- Fire-activity model (real FIRMS VIIRS data, 2024–2026 test years, never used in training or tuning): LightGBM
  PR-AUC 0.057 vs climatology 0.046 and logistic regression 0.052, ROC-AUC 0.896, base rate 0.33 % of cell-months.
  That is about 17× better than chance but a modest gain over climatology: fire activity here is driven mostly by
  season and past fire history. It is an activity proxy, not verified ignition points.
- Strategies (simulated, 30 scenarios, areas at 480 min): no suppression 372 ha mean affected. L1 baseline 162 ha,
  L2 131 ha, L3 135 ha (L3 vs L1 −26.8 ha, better in 13, worse in 2, Wilcoxon p = 0.013). L2/L3 use slightly more
  units and travel.
- L4 resource-optimised: 147 ha affected using 2.1 units on average vs 3.7 for L3 (−1.6 units, better in 26 of 30,
  p < 0.001), −2.9 unit-hours, −9.7 km travel. The price is +12.2 ha more affected than L3 (p = 0.054). It answers
  "cheapest fleet that keeps most of the benefit", not "least damage".
- Hazard-aware routing (units avoid cells predicted to burn within 30 min) costs +1.7 ha (L1) and +4.6 ha (L3) on
  average, neither significant: safety at a small, statistically undetectable cost.
- Most fires are caught by every strategy (median affected 6 ha); differences come from the fires that escape
  initial attack. These are outcomes inside our model, not validated real-world effectiveness.

**Data types** are labelled throughout: observed (DEM, WorldCover, NDWS, FIRMS), derived (slope, moisture, features),
estimated (fuel properties, unit capabilities, unit costs), synthetic (scenario weather and ignitions), simulated
(fire, agents, forecast, protected area, alerts).

Where each PDF requirement lives: [TRACEABILITY.md](TRACEABILITY.md) · how it works: [METHODS.md](METHODS.md) ·
what it cannot do: [LIMITATIONS.md](LIMITATIONS.md) · surprise dataset: [HOUR12.md](HOUR12.md).
