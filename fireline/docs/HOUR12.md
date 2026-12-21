# Hour-12 dataset playbook

1. Write down the committee instruction verbatim (integrate / validate / our choice) and the time.
2. `python scripts/hour12_inspect.py <path>` → reports/hour12_inspection.json (format, CRS, bounds, overlap with AOI,
   columns, missing values, duplicates, ranges, point-column mapping). Nothing is modified.
3. Decide:
   - Labelled spread/fire data, independent of our training → **validate** the frozen model:
     `python scripts/hour12_validate.py <data.zarr> --map '{"their_var":"our_var"}'`. The model SHA-256 is checked
     against `models/spread_model_card.json`; no retraining, tuning or threshold change. Output reports/hour12_validation.json
     with bootstrap 95% CI next to our own test metrics. Rehearsal on NDWS test reproduced our test metrics exactly
     (reports/hour12_validation_REHEARSAL_on_ndws_test.json).
   - Environmental rasters (terrain, fuel, any CRS/resolution) → **integrate**:
     `python scripts/hour12_integrate.py <file> --layer <name> [--replace elevation|landcover]`, then `pytest -q` and
     `python scripts/run_experiments.py`.
   - Point detections (CSV with any lat/lon column names) → PointsAdapter maps aliases, removes duplicates, invalid
     coordinates and low-confidence rows; `train_ignition_model.py` uses it.
   - Different region → `python scripts/build_grid.py --lon X --lat Y` with rasters covering it.
4. Missing variables are reported, never invented. Retrain only on our training data, and only if justified.
5. Source selection is explicit: `config/default.yaml → sources.core_source` is `public` (stand-ins) or `organiser`.
   The dashboard sidebar and the Data tab show which one is active. Organiser data always takes priority; public
   layers stay only as supplements, and nothing is filled in for variables the organisers did not provide.
6. Integration and validation are kept apart: data used for validation is never used to fit, tune or pick thresholds,
   and the spread model is checked by SHA-256 before validation. After integrating anything, rerun
   `python -m pytest -q`, `python scripts/run_experiments.py`, `python scripts/demo_incident.py` and
   `python scripts/make_report.py` so every reported number reflects the new data.
7. Organiser fire detections (CSV with lat/lon/date/confidence in any column naming) can also retrain the
   fire-activity model: copy them to `data/raw/firms/` (or point the loader at them) and run
   `python scripts/train_ignition_model.py`; the time split keeps the last years for testing.
