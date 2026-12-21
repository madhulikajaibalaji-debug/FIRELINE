# Limitations (read before quoting any number)

1. Fuel properties are **estimated** from land-cover classes; WorldCover has no fuel load, depth, particle size or
   species (eucalyptus, wattle, shola grassland are all "tree cover" or "grassland").
2. The simulator is Rothermel-*structured* but not a full Rothermel implementation and is **not calibrated** against
   observed 100 m fire progression (none available for the AOI). No spotting, crown fire, live fuel moisture or
   terrain-induced wind.
3. Scenario weather is synthetic within fire-season ranges; ERA5-Land would add observed weather but is ~9 km, so it
   is spatially uniform over this 6.4 km grid anyway.
4. Strategy comparisons are simulated outcomes. Suppression capability limits and production rates are inputs from
   common fire-suppression guidance, not measured effectiveness. No road network: engines drive on open gentle terrain
   and slowly (5 km/h, estimated) through gentle tree cover; organiser road data would replace this.
5. The spread model is valid at 1 km/daily in the USA. It is not applied to the 100 m Nilgiris grid. Its threshold was
   chosen to maximise F1 on the eval split and it over-predicts area (ratio 2.2).
6. The fire-activity model predicts VIIRS hotspot occurrence per ~1 km cell-month, a PROXY for ignition: hotspots are
   375 m pixels seen at overpass times, cloud/canopy/small fires are missed, and agricultural burning in the plains is
   included. It has no weather input (season enters through the month). On the 100 m AOI it is applied with 1 km
   moving-window features, so within-km detail comes only from terrain and land cover.
7. Population exposure is not computed (no population layer); infrastructure exposure uses WorldCover built-up cells.
8. 30 scenarios on one AOI; results may differ elsewhere. See RESULTS.md for the tuning table of asset_weight.
9. The ensemble forecast's spread is from assumed perturbation sizes (wind, RH, R0); its "confidence" label is a team
   rule on that spread, not a calibrated probability. Weather is held at the current value within a forecast.
10. Protected area is counted against a simulated counterfactual; real "area saved" cannot be observed.
11. The L4 fleet choice is optimal only among the evaluated fleet subsets, for a 3-h look-ahead with persistence
    weather and assumed unit costs. In the 30-scenario evaluation it uses about half the units of L3 but leaves
    more area affected (see RESULTS.md); it answers "what is the cheapest fleet that keeps most of the benefit",
    not "how to minimise damage".
12. Evacuation alerts are simulated, CAP-formatted and never sent. Thresholds are team rules. Real alerts are issued
    only by authorities (India: NDMA SACHET / cell broadcast).
13. Single demo incidents can favour any strategy: in the dashboard's default incident the L1 baseline happens to do
    best (reports/demo_incident.json); conclusions come only from the paired experiments.
14. Adaption AI is used only for text (briefings, translation, dataset adaptation/evaluation). Its outputs depend on
    an external service and on a model the team does not control; every number is checked against the simulation,
    but wording and translation quality are not verified by native speakers.
15. Route hazard avoidance uses the deterministic no-suppression forecast; it does not model smoke, visibility or
    escape routes.
16. 12th-hour "original vs adapted" depends on how "original" is defined (stale weather, new fire known after the
    60-min dispatch delay, no fleet re-evaluation). A faster-reporting original would show a smaller benefit. The L1
    baseline gains little from adapting (p = 0.12).
17. The spread model is still 0.035 PR-AUC below the published conv-autoencoder (0.249 vs 0.284). The improvement round
    found no reliable gain (+0.001 on test). The NDWS mirror has no coordinates or dates, so geographic and seasonal
    subsets cannot be evaluated for the spread model.
18. The fire-activity model's skill varies strongly by year (test AP 0.079 in 2024, 0.021 in 2025, 0.080 in 2026) and by
    area (highlands 0.085, plains 0.046). It is a LOW-CONFIDENCE fire-activity indicator, not a reliable ignition
    predictor. A richer-history candidate improved validation but not test and was not adopted.
19. The planner's asset weight is 0.0 (chosen on tuning seeds); settlements are protected through the alert system and
    the vulnerability map (which keeps weight 5), not through extra planner priority.
