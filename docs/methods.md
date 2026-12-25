# Methodology & Reproducibility

## 1. Kinematic Extraction
- **Input:** 10 Hz NFL Combine positional drill tracking (`combine_tracking.parquet`) for defensive linemen across the 2023–2025 draft classes (`n = 118` linemen; `n = 52` matched NFL defensive/nose tackles).
- **Filtering & Acceleration Decomposition:** Raw `(x, y)` coordinates are smoothed with a zero-phase 2.5 Hz low-pass Butterworth filter (`sosfiltfilt`). Active frames require speed `1.5–12.5 yd/s` with total acceleration capped at `25 yd/s²`. Horizontal acceleration is decomposed into tangential (`aₜ`) and normal turning (`|aₙ| = v·|ω| = v²κ`) components, converting yards to meters (`0.9144`) and Combine weight to kilograms (`0.453592`) so acceleration is in `m/s²` and estimated net turning force (`Fₙ = m·|aₙ|`) is in Newtons (`N`).
- **Phone-Booth Score (PB):** Rep-level 95th percentile `|aₙ|` is averaged within drill (Four-Bag Agility and Body Control Drill) and standardized within draft class. Study benchmarks use tackle peers; pre-draft scouting boards use all measured Combine defensive linemen.

## 2. NFL Outcomes & Validation
- **Interior Pass-Rush Cohort:** Regular-season interior pass-rush snaps with verified snap anchors and pass outcomes (excluding penalties and ten unblocked pressures), yielding `540` credited pressures across `7,419` snaps (`42` observed tackles; `24` with `≥ 100` opportunities).
- **Modeling & Holdouts:** Out-of-class (leave-one-draft-class-out) evaluation using hierarchical beta-binomial regression (`src/bdb/models/bayesian.py`), ridge baselines, competing-risks cumulative incidence (Aalen-Johansen), and adjusted Cox proportional hazards through 4.0 seconds.
- **Robustness Diagnostics:** [scripts/audit_p13_robustness.py](../scripts/audit_p13_robustness.py) verifies Year-1 rookie apples-to-apples alignment (`+0.314` PB-alone R² vs. `−0.449` mean across 17 tackles with 100+ rookie snaps), sustained `0.5–0.8 s` rolling turning windows (`R² = +0.491 to +0.513`), and 1-drill Empirical Bayes shrinkage (`1/√2`) on single-drill prospects.

## 3. Rebuilding Artifacts
```bash
uv run python scripts/generate_figures.py
cd web && npm run build && cd ..
uv run python scripts/build_kaggle_submission.py
uv run pytest
```
