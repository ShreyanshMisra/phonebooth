# Pass Rush in a Phone Booth

## 2026-12-14 | Phase 1

The initial missing-data check stopped the run. After local R2 configuration, all nine objects passed footer and row validation. The sample includes 510 players, 463,189 Combine frames and 314,197 player-play rows. The 816 REG games yielded 33,937 eligible player rushes and 2,399 blocked pressures across 161 players. The season filter excluded 8,261 PRE and 1,804 POST otherwise-eligible rows. The DT/NT cohort has 52 players including 40 at 20+ and 27 at 100+ snaps. There were 14 undrafted DTs with missing picks, two in the 100+ group.

The config pins the six best-attended DL skill drills. All 786 player events in those drills were usable. DL skill timestamps were uniformly spaced by 100 ms within events. Of 52 DTs, 42 had six drills and 51 had both phone-booth drills. Missing-drill correlations use available observations in the primary analysis. The sensitivity JSON also reports fixed-N partial correlations after median filling absent drill scores for description only.

Game tracking covers a growing set of draft classes and never all 22 players. Field midpoint is the only lateral reference used here. A total of 8,790 of 8,795 DT 100+ rushes matched ball_snap. The role contrast is INTERIOR_LINE versus EDGE. Blitz flags were TRUE or NA among DTs, so the share of explicit TRUE flags may capture recording coverage. The adjusted analysis is exploratory and sensitive to its high control count. Strong gains can coexist with negative absolute out-of-sample R². Check both columns before interpreting the scorecard. The fixed-penalty sensitivity grid was added after seeing the primary results and does not select a new penalty.

### Reproduce

Run from the repository root. Supply the uploader's tar at `data/bdb2027_parquet.tar`, a directory or tar through `BDB_SOURCE`, or local environment variables `R2_ACCOUNT_ID`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`. The download script reads an ignored .env and supports R2_BUCKET and R2_KEY overrides.

```sh
uv sync --locked
uv run scripts/download_data.py
uv run pytest -q
uv run experiments/01_audit_and_formalize.py
uv run experiments/02_sensitivity.py
uv run scripts/scorecard.py
```

The source directory is src/bdb. Import phonebooth to avoid Python's debugger module. The downloader checks all nine footers and nonzero row counts before replacing staged inputs. This is not cryptographic verification. The experiment checks for duplicate player snaps. Column mappings in configs/experiment.yaml allow per-table canonical names to point to source names. Join on nfl_id and order events by time. Raw s/a are treated as yard-based. Turn sign is mathematical orientation in x/y and has not been independently mapped to the athlete's anatomical side.

### Estimands and provisional choices

- Start with the players and Combine results inner join. Report opt-outs separately for Combine DL and each cohort. Missing timed results and absence of a tracked drill count as nonparticipation. Missing data may mimic opt-outs. Use the six most attended DL events unless a reviewed six-name drills list is supplied. Check attendance before claiming these are the six intended drills.
- Filter each contiguous 10 Hz event with a zero-phase Butterworth filter. Exclude events with gaps, nonfinite coordinates, fewer than ten samples or fewer than two active frames. Use the vendor speed and acceleration on retained frames. Report acceleration in m/s², curvature in inverse meters, speed in m/s, force in N, momentum in kg m/s and covariance area in (m/s²)². An unobserved turn direction contributes zero to symmetry.
- Average reps per player and drill. Compute sample z-scores within cohort, drill and year before snap eligibility. Average available drills with equal weights and report counts. Zero variance gives a missing z-score. This descriptive normalization assumes access to the full incoming class. Model imputation and scaling use only training classes. The two weight-based groups never use NFL position to define membership or z-scores. Draft pick remains a requested model control, so prediction is conditional on draft capital.
- ALL means all eligible regular seasons. Rookie refers to the draft year. Use exact blocked and exposure counts in the GLM. For ridge on the 20-snap cohort, shrink toward the training exposure-weighted rate with a provisional 100 prior snaps. Descriptive EB uses the full eligible cohort. Partial Spearman residualizes ranked drill p95 and outcome against ranked median-filled controls. Check observed sample counts against 40 and 27 without forcing them.
- Compare paired complete-signal rows. Both models use L2 of 1 with an unpenalized intercept. MEGA is a provisional 14-variable set in the config plus raw force. The raw-force increment is undefined when already included. R² arrays list baseline then augmented. Binomial gains are pooled held-out log likelihood differences in milli-nats per snap. Weighted R² uses the pooled snap-weighted mean. Fold slopes are log odds per training standard deviation.
- Shuffle the candidate within year 1,000 times, refitting each fold. Report the one-sided Monte Carlo fraction (1 + ties or better) / 1001. This is not exhaustive enumeration or a conditional randomization test. Shuffling can break dependence on controls. Jackknife refits leave out one player at a time with fixed Combine class z-scores. Interpret multiple comparisons as exploratory.
- Selection reports the under-20 group first, including zero snaps, and a two-sided Mann–Whitney test. Coverage reports distinct tracked players per REG snap and draft-year counts. Use the center on 22-player plays when identified and the field midpoint otherwise. Check matching coverage and y units. Position and formation shares and mean down, distance and blitz rate are post-draft sensitivity controls only. Compare adjusted REG 100+ results with the base model on the same signal.

## 2026-12-14 | Phase 2A and frontier audits

[Detailed scorecard](phase2_scorecard.md) · [Calibration and geometry](../artifacts/metrics/02a_calibration_geometry.json) · [Frontier results](../artifacts/metrics/02b_frontier_hunts.json)

Run from the root with the nine verified Parquet inputs.

```sh
uv run experiments/02a_calibration_and_geometry.py
uv run experiments/02b_frontier_hunts.py
uv run scripts/phase2_scorecard.py
uv run pytest -q
uv run ruff check
```

### Validation contract

Use the exposure-weighted training-fold pressure rate as the reference. Fit controls and additions independently by minimizing pooled inner leave-one-player-out count NLL over L2 values 1, 5, 10, 25, 50, 100, 250 and 500. Penalize standardized slopes with L2 divided by two times squared norm. Recompute medians and scales on the current training players at each deletion. Drill z-scores use only the Combine features in the respective year and cohort, as in Phase 1. This assumes an incoming class is available together. The target is the raw pressure count even at 20+ snaps.

Pool outer-fold predictions for snap NLL and Brier. Weight squared player-rate errors by snap count for R² against the pooled observed rate. A separate skill score uses squared error of the out-of-fold training mean as denominator. Jointly fit calibration intercept and slope by regressing observed counts on held-out logits. Calibration of the intercept-only benchmark has just three distinct predictions and is unstable. All eight fixed penalties yielded negative controls-only R² for every threshold. Selecting against the test years to force positive R² would leak outcomes. Keep the mean benchmark prominent. At REG 100+ the controls choose 500, 500, 100 by held-out year. Their ΔLL against the training mean is +0.435, +0.061 and −2.469. Adding turning acceleration gives +3.163, +1.876 and +2.082.

For nested selection, rank each drill by its best inner NLL with the six controls. Average available z-scores from the top two, retune that model inside training, then predict the excluded class. This validates the selection procedure conditional on the six candidates and chosen physics signal. It cannot undo earlier analysis of these same classes. At 100+ snaps, all three folds choose Four Bag and Body Control. At 20+, the 2024 fold substitutes Front Start for Four Bag. Rookie selection fails especially in 2025, when Body Control and Pass Rush select L2 of 1 and lose 9.200 milli-nats per snap against the training rate.

The hunt tests use 1,000 seeded within-class player permutations of each candidate or joint feature block, preserving the controls. A shared L2 is selected from controls alone within each outer training fold and stays fixed under the null. Both observed and shuffled ΔLL for this test use that penalty. The scorecard separates this statistic from independently tuned prediction gains. P is (1 + ties or exceedances) / 1001. Partial Spearman residualizes ranked player rates and signals on ranked controls. Permuting correlates of the controls may break their joint distribution. These are exploratory unadjusted tests, not causal estimates. No isolated hit among the 126 OL comparisons warrants a new claim.

### Geometry, role and eligibility

Geometry uses DT/NT membership but no outcome labels. Compute full raw bounding-box area and active-frame mean absolute normal divided by mean absolute tangential acceleration per event. Count successive opposite signs after suppressing values within ±1.5 yd/s² and divide by active frames / 10. Average events equally. Run the Hoop wins compactness and ratio. Run and Club wins reversals. The selected pair cannot be justified as the top two by these criteria.

Reapply the 100-snap minimum after restricting to INTERIOR_LINE. The percentage control is interior rushes divided by all eligible rushes, so it is a retrospective role sensitivity. The 280+ ΔLL gap to DTs narrows from 1.691 to 1.208 milli-nats per snap. Keion White recorded only 434 interior snaps out of 1,178. The table includes all 12 players in the weight band. Requiring a pass result removes 1,684 of 9,500 numeric-get-off DT rows including one pressure. On the same 27 DTs the fixed pair still attains R² 0.42775 and nested selection 0.16879. With 100+ pass-result snaps the corresponding values are 0.33719 and 0.07427.

### Hunt decisions

1. **Supporting insight — cut mechanics.** The instantaneous identity holds at the maximum, whereas p95 acceleration and p95 curvature may occur on different frames. Speed at the maximum is not pre-cut entry speed. The reciprocal of p95 curvature estimates a tight radius in yards. Neither component alone matches turning acceleration. Speed plus p95 curvature gives R² 0.00757. Avoid coaching prescriptions.
2. **Drop — symmetry and durability.** Strong-side capacity beats weak-side capacity but trails total p95. Mathematical turn direction may reflect drill choreography. A missing side contributes zero. Availability uses 926 active games out of 1,564 possible games for 52 players through 2025. It conflates roster opportunity and health.
3. **Drop — run disruption.** Require REG, a valid play, the defensive team, no numeric get-off, no pass result and a rush direction in the description. Exclude aborted plays, kicks, kneels and pass markers. Of 6,815 non-rush rows, 1,175 had pass results. The remaining 5,640 yielded 5,354 strict runs. Count only solo tackles and explicit TRUE TFL flags. The broader design includes another 1,648 rush descriptions with get-off. Overall defensive TFL includes 53 on sack rows. Sparse events and definition sensitivity limit inference.
4. **Drop — mirrored OL skill.** Merge PASS_PRO_MIRROR_DRILL in 2023 with PASS_PRO-MIRROR_DRILL in 2024–25. Standardize G/C and T separately. Use REG offensive rows with explicit pressure labels. Of 48,697 assignments, 169 lack a pass result and 2,205 lack peak probability. Model available peak probabilities by fractional logistic loss and actual squared error. Minimum exposure is one labeled assignment. No mirror metric improves IOL NLL.
5. **Supporting insight — in-game timing.** Require a unique ball_snap and 26 distinct 100 ms samples through 2.5 s. Use shortest circular separation and omit slip at speed below 0.5 yd/s. Sign speed times sine of direction toward the offense. The five half-second windows include both endpoints. The 24 rolling 200 ms windows advance by 100 ms. Still-live windows remove prior pressure and recorded release, handoff, run, sack or termination markers through the window end. Event recording may be incomplete. The live 2.2–2.4 s penetration gap peaks at 0.848007 yd/s. Player-level LOCO uses at least 100 still-live snaps per player at that landmark. None of the five penetration-only fits has positive absolute R². Descriptive snap separation is not proof of prospective player prediction. No transformer was trained.

## 2026-12-14 | Phase 2B

[Executive and model tables](phase2b_scorecard.md) · [Survival](../artifacts/metrics/03_survival.json) · [Bayes](../artifacts/metrics/04_bayesian.json) · [Frontier](../artifacts/metrics/05_frontier_ml.json) · [Frame hazards](../artifacts/metrics/06_transformer.json)

### Reproduction

```sh
uv sync --locked
uv run scripts/download_data.py
uv run scripts/prepare_tabpfn.py
uv run experiments/03_survival_hazard.py
uv run experiments/04_tier1_bayesian.py
uv run experiments/05_tier2_frontier_ml.py
uv run experiments/06_tier3_transformer.py
uv run scripts/phase2b_scorecard.py
uv run pytest -q
uv run ruff check
```

Tests live in tests/ so the private data folder's isolated sklearn distribution is outside discovery. TabPFN v2.0.3 requires sklearn's older validation API. The preparation script downloads and checks the public Prior Labs v2 regression checkpoint, then installs sklearn 1.5.2 via uv into data/pfn_deps for a subprocess only. The main environment retains sklearn 1.9.1. LightGBM uses PyTorch's bundled OpenMP on this Mac. Homebrew was blocked by the Xcode license and no license was accepted. PyMC runs NUTS through nutpie's Numba backend without a system compiler. All models ran locally on CPU. The uploader remains unchanged.

### Exposure and common benchmarks

The primary contract now explicitly requires a non-null pass result as well as regular season, no nullifying penalty and numeric get-off. Earlier experiments explicitly retain their original eligibility rule. Across all DT roles the count falls from 9,500 to 7,816. Interior rushes fall from 8,968 to 7,429 and blocked pressures from 541 to 540. The ≥100 interior benchmark has 24 DTs with 506 pressures on 6,665 snaps. On the original denominator it had 26 players. Acceleration GLM R² moves from 0.275593 to 0.323533. The earlier 0.428 estimate held 27 players fixed and included multiple alignments.

In every forecast, training excludes the entire held-out draft year. Player controls, linked Combine data and nested tuning follow Phase 2A. Year-specific Combine z-scores remain incoming-class descriptors without NFL outcomes. The reference pressure probability is the training exposure-weighted mean. Controls select L2 by player deletion inside training. The frontier leaderboard compares posterior mean rates and ML predictions by binary per-snap NLL and Brier, weighted player-rate R² and held-out calibration. Gains use milli-nats per snap. Negative controls-only R² persists, so absolute performance and the training mean matter more than incremental gains against controls. Three classes offer limited independent validation.

### 03 | Pressure clocks

7,427 interior snaps have a unique ball snap. The passer's dropback field is missing on DT rows. Link the median available duration by game and play, where observed durations agree across providers in player_play. There are 6,559 pass_forward timestamps, 6,585 releases when shovel events count, and 5,254 linked durations. Of 4,635 overlapping forward timestamps and durations, 4,627 agree within 100 ms. Mean absolute difference is 34.61 ms. Stop at the earliest positive release, duration, terminal marker or tracking end. Non-events are capped at four seconds. The requested primary model preserves all exact event times, including 82 after four seconds. There are 15 events after pass_forward and 29 after the earliest stop. The strict-stop sensitivity censors those 29, and strict_4s also administratively censors all remaining observations at four seconds.

Cox uses Breslow ties, unit ridge penalty, player-clustered score sandwich uncertainty and snap-standardized covariates. Hazard ratios come from full fits. C-index pools out-of-fold scores, and partial likelihood sums separate held-out risk sets. The logistic hazard uses 15 half-open bins, 0.6 through 3.6 seconds, regularization C=0.01 and bin intercept indicators scaled by ten. Play context includes down, distance and formation. Quarter-group survival curves describe freedom from pressure by that particular defender. They cannot measure all-defender pocket survival. Greenwood intervals are descriptive and ignore player clustering. Throws can be informative competing exits.

For rookies, restrict to 40 anchored interior snaps in the draft season. A matched comparison uses the same before-3.6-second event and context. Approximate incidence from the hazards using training-fold exit frequencies, without using the test play's actual release time. The acceleration survival model has NLL 0.193961 against 0.193377 for direct logistic prediction with identical context. Ranking improves over the context-only Cox model, but absolute rookie rate generalization remains weak. Primary and stricter censoring specifications are both reported.

### 04 | Hierarchical model and scouting board

Use four independent NUTS chains, 1,200 warmup draws and initially 1,600 retained draws per chain at target acceptance 0.95. Retry diagnostics failures at 0.99 or 0.997 with additional draws. Final fits, including the draft-slot reference, have maximum R-hat 1.003748, minimum bulk ESS 1,369.76, minimum tail ESS 1,114.29 and no divergences. Priors are Normal(−2.6, 1) for the intercept, Normal(0, 0.35) for standardized slopes, HalfNormal(0.25) for the scale of noncentered year effects and LogNormal(log(150), 1.25) for concentration. The intercept-only model omits class effects. Held-out year effects are drawn from their population prior conditional on the sampled scale. The JSON contains predictive count quantiles and log probabilities for every held-out player.

The acceleration model leads both LOCO and full-fit PSIS-LOO, with posterior probability 0.999375 of a positive coefficient under the fitted prior and likelihood. PSIS flags the base and force fits. All four WAIC comparisons carry variance warnings. Prefer LOCO. The [scouting board](../artifacts/tables/bayesian_scouting_board.csv) covers 52 DTs. The 24-player fitted population model supplies the prior for all players. Beta updating conditions on each player's available interior counts, including limited samples and zero-exposure players. The 90% interval describes the latent expected count per 500. These estimates incorporate NFL performance and are descriptive. The slot comparison uses a separate pick-plus-year fit with training-median imputation for undrafted players. The Combine projection column omits individual count updating but still uses a full-sample fit.

### 05 | Frontier comparison

Depth-two log-signatures contain both acceleration-path increments and the translation-invariant antisymmetric term. Also test the uncentered signed line integral. Each event is processed separately before averaging. For transport, use exact discrete squared-Euclidean transport plans with an approximate free-support W₂ barycenter of 24 atoms per group. Top and bottom training thirds use observed pressure rate. Each training score excludes that player's own outcome and cloud from template estimation. Held-out players use both templates estimated from all training players. Use the base model's selected penalty for transport.

MiniROCKET uses 10,000 requested kernels over 128 fixed 10 Hz steps per rep, retaining original time positions, with zeros for gaps and padding. Features are averaged by player. Fit kernels, scaling and any PCA in the training fold only. The ridge fit uses normalized exposure weights and a penalty equal to feature count. TabPFN uses eight estimators and raw training rates. The combined model uses up to ten training PCA components of MiniROCKET features. This evaluates a MiniROCKET plus TabPFN pipeline, not a dedicated RocketPFN checkpoint. No alternative sensor feature beat the acceleration GLM.

### 06 | Causal play model and Sunday bridge

7,426 complete tracked snaps supply 26 frames each. There are 540 positives over full plays but only 145 at-risk events within the modeled intervals. Frame t predicts the half-open next 100 ms interval. The last interval begins at 2.5 s. Dynamic channels use signed longitudinal and lateral velocity, speed, backward-difference tangential and normal acceleration, curvature with a low-speed floor, and cosine and sine of the signed slip angle. Dynamic features are lagged one frame. Vendor-provided speed and direction are assumed to be available at the recorded timestamp. Static context uses down, yards to go, weight and interior alignment. The causal mask and derivative implementation are tested against perturbations of future frames.

Use the earliest pressure including unblocked pressure, release or end as a stop. An exact boundary event is labeled only when blocked and no later than the stop. Loss and normalization use at-risk observations only, with scalers trained within class splits. The two-layer four-head Transformer uses width 24 and ten fixed epochs. LightGBM uses the same inputs plus frame index. The [example traces](../artifacts/tables/transformer_xpressure_examples.parquet) retain all 26 rows per snap and blank hazards and cumulative risk after exit. These Parquet files remain local and Git-ignored.

For the bridge, use only still-live prediction instants. Windows contain five predictions, require survival through the last prediction instant and require ≥20 qualifying snaps per player. Δh is the first difference of predicted hazard. Partial rank correlations adjust for controls and class with 1,000 within-year permutations. Fractional outcome comparisons for xPressure are exploratory because a generated outcome in one class depends on models trained using other classes. No Transformer association supports a mediation claim. LightGBM has superior held-out NLL and average precision. Use it as the play-level reference. Neither model's high AUROC establishes an individual mechanism.

## Phase 2C | 2026-12-14

Read the [scorecard](phase2c_scorecard.md) for full comparisons. The clean sample contains 540 blocked pressures on 7,429 regular-season interior player-snaps from 42 of 52 DT/NT prospects. All experiments require a valid numeric get-off, non-null pass result and no nullification. Analytical models use realized draft slot and retrospective position cohorts. The draft board has separate inputs.

### 07 | Context and independent outcomes

The [source manifest](../artifacts/metrics/07_nflverse_context.json) records URLs, row counts and SHA-256 hashes. Participation maps old game IDs to nflverse game IDs for FTN, which uses nflverse play IDs. Both joins covered all 7,429 rows on 7,007 distinct plays, with no fan-out. There were 524 screen rows, 63 RPO rows and 6,567 recorded throw times. The two missing snap anchors leave 7,427 Cox observations. A missingness flag accompanies median-filled throw time. Throw duration may itself reflect pressure, so the clock-adjusted estimates are descriptive. The scorecard includes the fit without it.

Removing screens lowered GLM R² at both cutoffs. One player fell below 100 snaps, and the matched 23 dropped from .25416 to .22178. Retain the primary denominator. The trait is associated with faster pressure with four and with five or more rushers. The interaction HR of 1.10893 (95% CI 0.90722–1.35549) does not establish a difference. Avoid treating either count as measured isolation or double-team exposure.

PFR matched 53 of 63 player-seasons across 37 players, 50 by ID and three with missing source IDs by exact name, team, defensive role and season. Unmatched seasons were excluded. Divide season totals by all-role clean pass-rush opportunities over the same matched seasons (7,611 overall). Thresholds use matched interior exposure. The numerator includes all credited pressures, so this is a related outcome on the same players. PFR confirms a partial rank association more clearly than absolute prediction. The fixed-penalty randomization tests are exploratory across endpoints. Knockdowns are weak.

The 15 low-exposure players had 256 observed team-game roster weeks, including 180 DEV, 26 ACT, 22 INA, 17 RES and 11 CUT. Five injury-report weeks involved two players, including two Out designations. Only one INA week had a corresponding logged injury. The other 21 cannot be classified as healthy scratches. Reserve and absent roster weeks are especially hard to interpret. Developmental roster status predominates.

### 08 | Sample size and stabilization

At 20 and 100 snaps, respectively, 37 and 24 DTs qualified (58 and 42 player-seasons). Both drills were observed for all qualifying DTs. The measurement model factors the joint Gaussian into the marginal density of available drill scores and the conditional latent trait. Missing observations contribute zero precision. Reliability is the posterior mean of trait variance divided by trait plus drill-error variance, conditional on independent errors and unit loadings. Two indicators leave substantial prior sensitivity.

The beta-binomial models use standardized controls with a Normal(0, 0.20) prior and a post-hoc 0.05 controls-only sensitivity. Tightening improves R² to −.20335 and −.25742, still below the fold mean (−.19180 and −.18889). Keep the training mean and nested GLM as benchmarks. R² uses the overall exposure-weighted outcome variance, so the fold mean itself can score below zero.

Annual models include player and season effects. For player scoring, predicted rates are averaged using the observed season exposure mix. That conditioning is confined to the panel comparison. The longitudinal specification includes year-two and year-three effects and a common interaction after year one. P(positive interaction) is .60900 and .57925. The pooled model includes DE/OLB EDGE exposures, a role intercept and a regularized slope difference. It reaches 85 and 54 players (161 and 108 seasons), still with only 37 and 24 target players. P(DT slope > edge slope) is .61650 and .68417. Neither a breakout strategy nor a position-exclusive mechanism is established.

Four-chain PyMC models sampled through nutpie use 1,000 warmup steps and 1,000–3,000 retained draws per chain. Failed diagnostics trigger a higher target acceptance rate and additional draws. Across 176 accepted fits including deletions and scouting, maximum R-hat was 1.00965, minimum bulk/tail ESS 524.50/474.43 and total divergences zero. The versioned local cache keys on model and training inputs. The seed manifest preserves original seeds across refactors.

### 08b | Influence and uncertainty

Resample players with replacement 2,000 times, preserving their complete count contributions and using the same indices for both forecasts. Intervals condition on frozen held-out predictions. They exclude retraining and class-selection uncertainty. [Single deletions](../artifacts/tables/player_influence.csv) refit Bayesian slopes and the nested GLM including penalty selection. Bayesian single-deletion score contributions hold predictions fixed. All two-player stress tests refit both models and all folds. Point estimates stay positive against the mean but every stressed 95% interval includes zero. Latent minus simple PB GLM ΔLL at ≥20 is −1.09149 [−2.00473, −0.29551]. Keep the measured two-drill average as the lead feature.

### 09 | Draft-room interpretation

The [board](../artifacts/tables/predraft_gm_board.csv) reports forecasts for all 52 retrospectively identified DTs. Held-out inputs use only Combine features, NGS prospect grades assumed available on draft night, and drill scores standardized across Combine DL by year. The baseline uses a projected pick from a training-only ridge regression (undrafted training target 260). The PB forecast excludes actual pick. Slot projections use a separate pick-only model. Realized picks and outcomes join for audit only. Predictive limits simulate 500 opportunities including trait, parameter, beta-binomial and counting uncertainty. Force is in newtons. Opt-out indicates either missing agility result. It cannot distinguish reasons for skipping.

Main LOCO removes the entire target class but can learn from later seasons in other classes. Only chronological columns use exclusively prior NFL seasons (7 training DTs for 2024 and 17 for 2025). No pre-2023 history is available. The target cohort is retrospective and historical feature vintages are unverified. This limits claims about deployment. Quartiles use ceiling(N/4) before checking exposure. Ten zero-snap players have undefined rates. Observed opportunity varies sharply across groups.

After collapsing non-screen rows to 6,514 distinct plays, 519 had a credited blocked interior pressure. Opponent EPA fell by .53190 raw and .52049 adjusted (95% CI .36792–.67306). WPA fell by 1.22031 and 1.17947 percentage points (adjusted CI .74348–1.61546). Linear adjustments use down indicators, distance and yards to goal with game-clustered intervals. Held-out EPA conversions exclude the target class's plays. Multiplication by projected counts extrapolates the non-screen association to all eligible passes. This is a valuation proxy. Individual causal EPA or wins saved cannot be inferred.

Use the board to request an extra film review for agility opt-outs. In 2025, 17 of 23 lacked either drill and 16 lacked both. Pooled opt-out top picks earned 283/3,015 vs 257/3,151 for the baseline. The prior-seasons-only 2025 PB picks earned 6.75% vs 6.92% for the bottom group. Do not pay a draft premium based solely on this signal.
