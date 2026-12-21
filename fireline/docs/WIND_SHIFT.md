# 12th-hour mission: THE WIND SHIFT

Source: organiser PDF "PS1 THE WIND SHIFT 12th Hour Mission" (2 pages). Everything below is integrated into the
existing platform; nothing was rebuilt. All outcomes are SIMULATED.

## How to demonstrate (2 minutes)

1. `streamlit run app/streamlit_app.py` and stay on **Command centre (live)**.
2. Press **+1 h** twice, so the incident is running with units deployed.
3. Open **⚡ 12th-hour mission: THE WIND SHIFT** and press **Trigger disruption NOW**. You can also first choose the
   wind-speed factor, which unit fails and where the second fire starts.
4. The panel then shows the event, the time taken to reassess risk and to re-plan, how many unit tasks changed, and the
   change in settlement alerts. It also shows **original vs adapted** for this incident, both run to the end from the
   identical state.
5. Press **+1 h** or **Run**. The map shows the reversed wind arrow, the new ignition (star), the failed unit (red X),
   the revised forecast contours and alert zones, and units moving to both fires.
6. The **Wind Shift (12th hour)** tab shows the 30-fire paired evaluation.

Batch evaluation: `python scripts/run_disruption_experiments.py` (≈3 min), which writes results/disruption_summary.json
and results/disruption_experiments.csv.

## Requirement traceability

| PDF item | Implementation | Evidence / test | Status |
|---|---|---|---|
| Sudden wind reversal | `Disruption.wind_reverse` (+180° from the disruption step to the end, both the strategy run and its counterfactual) | test_wind_reversed_and_faster_from_now_on | Done |
| Increased wind speed | `wind_speed_factor` (default 1.5) / `wind_speed_add` | same test | Done |
| Firefighting unit failure | `AgentManager.fail_unit`: status `failed`, task dropped, never assignable again, its consumption kept | test_failed_unit_never_reused_and_no_new_units; experiments: never reused in 180 runs | Done |
| Secondary ignition | seeded pick ≥ 1.5 km from any burnt cell (or user-chosen cell), ignited in both runs | test_secondary_ignition_and_reassessment | Done |
| Resource limitations, multiple fronts | `optimiser.fire_fronts` + multi-fire coverage rule (every growing front gets at least one unit if one can reach it) | test_multi_front_coverage_assigns_both_fires | Done |
| Dynamic simulation adaptation, state preserved | `IncidentSession.disrupt()` edits the running state; no reset | test_no_restart_and_burnt_area_kept | Done |
| Predictive reassessment | new ensemble forecast (burn probability by horizon), settlement alerts before/after, recommendations, route hazard, L4 fleet re-evaluation | panel: reassessment time, alerts before → after; Weather intelligence tab before/after | Done (the fire-activity map is monthly and does not depend on wind; it is not recomputed) |
| Autonomous resource reallocation within constraints | `IncidentSession._detect_change` + `_replan_now` every step (wind ≥ 30° / ≥ 3 m/s, new front, unit failure) → all available units re-planned through `AgentManager.assign` (movement, capacity, cooldown checks unchanged) | decision log rows "AUTONOMY"; test_consumption_preserved_and_no_teleport | Done |
| Multi-fire management | coverage rule + per-front shortlists in `RiskAware.plan` | median minutes to first unit on the new fire: 70 → 10 (L3) | Done |
| Dynamic strategy optimisation | L3 re-plans every step; L4 re-runs its fleet sweep when the wind changes | replan_ms in the results | Done |
| Real-time visualisation | wind arrow, new-ignition star, failed-unit X, forecast contours, alert zones, unit routes on the live map | dashboard screenshots | Done |
| Performance comparison under identical disruptions | `disruption.run_disruption(mode="original"/"adapted")` from the same cloned pre-disruption state | test_original_and_adapted_share_identical_pre_disruption_state | Done |
| Constraint: no restart | the session clock continues (t unchanged at the disruption) | test_no_restart_and_burnt_area_kept | Done |
| Constraint: burned areas not restored | the state is only ever edited by ignition | same | Done |
| Constraint: resource consumption preserved | water, travel and hours are never reset | test_consumption_preserved_and_no_teleport | Done |
| Constraint: failed units not reused | `failed` flag checked in `available`, `step`, `set_active_fleet`, `fleet_counts` | failed-unit test | Done |
| Constraint: no additional resources | `disrupt` adds no unit; `add_unit` is used only in clearly labelled L4 what-if rollouts, never in the live incident | failed-unit test (unit count unchanged) | Done |
| Constraint: no teleporting | units keep their cell; all moves go along routes in `AgentManager.step` | no-teleport test | Done |
| Integrated into the existing platform | same simulator, agents, optimiser, dashboard | — | Done |

## What "original" and "adapted" mean

Both continue from the identical cloned state at the disruption step, with the identical disruption. Physics, the
weather actually experienced, the failed unit and the second fire are the same in both.

- **Original strategy:** the plan in force before the disruption keeps running on its stale picture. Its forecasts use
  the pre-disruption weather. The new fire enters its picture only after the standard 60-minute detection and dispatch
  delay, the same delay the first fire had. The L4 fleet is not re-evaluated. The failed unit is lost.
- **Adapted strategy:** the change is detected at once. The forecast and risk are recomputed with the new weather, and
  every available unit is re-planned across all fronts. L4 re-runs its fleet choice.

## Results (30 paired fires, seeds 100–129, disruption at 180 min, wind ×1.5 reversed, one unit fails, second fire ≥ 1.5 km away)

See docs/RESULTS.md §6 for the table. Main points:

| Strategy | Extra area after disruption, original → adapted (ha) | Paired difference [95% CI] | Adapted better / worse | p | Median re-planning time |
|---|---|---|---|---|---|
| L1 baseline | 606.4 → 594.7 | −11.6 [−24.5, −0.4] | 11 / 7 | 0.12 | 9 ms |
| L3 dynamic | 546.5 → 517.4 | −29.2 [−66.0, 0.0] | 24 / 6 | 0.010 | 15 ms |
| L4 resource-optimised | 584.6 → 523.3 | −61.3 [−121.5, −16.1] | 24 / 6 | 0.001 | 2.2 s (fleet sweep) |

- **Time to reach the new fire:** the median time until a unit is sent to the new fire falls from 70 to 10 minutes (L3)
  and from 70 to 20 minutes (L4).
- **Failed units:** a failed unit was never reused in any of the 180 runs.
- **Resource use after the disruption:** for L3, water, travel and unit-hours do not differ significantly between
  original and adapted. Adapted L4 commits 0.6 more units on average (p = 0.009), because its fleet is re-evaluated for
  the harder conditions. This is the intended trade-off.

## Evaluation parameters (PDF page 2) and where they are measured

| Parameter | Measure |
|---|---|
| Adaptability | extra burned area after the disruption, original vs adapted |
| Replanning efficiency | `replan_ms` (live panel and experiments) and risk reassessment time |
| Containment effectiveness | additional affected area after the disruption; protected area vs no suppression |
| Resource efficiency | water, travel and unit-hours after the disruption; units deployed; equal-budget experiments (RESULTS §7) |
| Coordination | minutes to the first unit on the new fire; multi-front coverage rule |
| System resilience | the incident continues without a restart; tests for state preservation |
| Autonomous intelligence | the autonomous monitor re-plans with no user action (decision-log rows `AUTONOMY`) |

## Limitations

- **Results are simulated.** The simulator is not calibrated against observed 100 m fire behaviour.
- **The "original" baseline is a modelling choice:** a stale plan with a 60-minute detection delay for the new fire.
  A different baseline, such as one with a faster report of the new fire, would give a smaller difference.
- **The L1 baseline gains little from adapting** (p = 0.12), because it ignores the forecast anyway.
- **The fire-activity (ignition-proxy) map is monthly** and is not wind-dependent, so it is not recomputed after the wind
  change. The burn-probability forecast is recomputed.
