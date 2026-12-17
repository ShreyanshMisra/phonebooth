# Draft 4 numerical claim inventory

Paths below are relative to artifacts/metrics/17_draft3_reconciliation.json and copied unchanged to artifacts/web_bundle.json. Curly braces index a year, model, threshold or player. All rates are fractions until display. Use full precision before formatting. IDs and counts are exact. Percentages use one decimal for coverage, two for individual/strategy outcomes. Model scores use three decimals, rank and hazard estimates two unless explicitly shown at three. Intervals use endpoint rounding. Source hashes are in provenance.inputs.

| Destination | Exact fields | Denominator or transformation |
|---|---|---|
| Opening, 1, 5, Table 1, dossiers and CSV | players[].display_name, draft_year, draft_overall_pick, weight, clean_interior_blk_pressures, clean_interior_snaps, realized_blk_pr | Join by nfl_id. Counts divide only at positive exposure. Pick difference by subtraction. |
| Second seasons | players[].seasons.2025.{k,n} | k/n for Murphy and Robinson |
| Funnel and cuts | funnel.*, benchmarks.{20,100}.{players,snaps,pressures} | Eligibility in revision_decisions.md |
| Figure 2, opening, filters | agility.{year,pooled}.{counts,rates,n} | three, shuttle, either, both, fb, bc among matched DT/NT |
| Figures 1, 2, replays | drill_trajectories[].{event_id,t,x,y,a_n,a_t,p95_an}, players[].{fb_p95_an_mps2,bc_p95_an_mps2,pb_phys_an_mps2} | Bundle-only representative traces in yards, seconds. ×0.9144 for SI acceleration. p95 already SI. Two decimals. |
| Figure 5 and Table 1 | players[].{pb_force_an_N,pb_movement_pct,movement_rank,pb_p95_an_dlz,reference_n,missing_either} | Whole N, unrounded grade order, percentile to one decimal. Linear 1/3 and 2/3 quantiles among observed rates. |
| Figure 3A | benchmarks.{100,20}.drills.{drill}.{rate,eb}.{rho,n}, benchmarks.100.nested.folds.{year}.selected | Available-case partial rank, raw at 100, raw at 20, shrinkage in appendix. Count selected pair folds. |
| Figure 3B and models | benchmarks.{cut}.models.{key}.{r2,nll,brier,calibration_slope,calibration_intercept,unweighted_r2,folds,predictions} | Weighted by n unless marked. Model predictors in predictors. Phase 2B extended comparisons in validation.suite from 05.leaderboard. |
| Robustness | sensitivity.{paired,unblocked,heavy,availability}, movement.{cutoff_rho,geometry}, benchmarks.{cut}.models.{key}.{omit_three,omit_one} | Frozen predictions for deletion scoring. heavy.pb.r2 on heavy.exposure. |
| Figure 4A | survival.curves.{top,middle,bottom}.{t,cif,low,high,at3,by3,players,snaps}, survival.throw_mean | Strict event and competing stop, at3 = by3/snaps. Throw mean over throw_n observed rows. |
| Figure 4B | survival.{historical,strict}.{all,rookie,four,blitz,interaction}.{hr,ci95,players,n,k} | Player-clustered 95%, common SD in survival.scale. See survival.audit, rush_counts, rookie_years, rookie2025_legacy. |
| NFL example | case.* | Earliest observed featured 5+ pressure through 2.5 seconds and before stop. Clock mm:ss, ttp one decimal. |
| Figure 6A | decisions.missing.{loco,years.year.loco}.{base,gm}.top | Pressure count difference = GM k minus baseline k. Rates k/snaps, intervals.rate.ci95 ×100. |
| Figure 6B | decisions.missing.{years.year.prior,rookie}.{base,gm}.top | Same outcome fields, prior-season predictions above, frozen held-out lists below. |
| EPA and WPA | gm.valuation.{plays,pressured,epa,wpa,folds,formula} | adjusted_prevented, ci95 on unique non-screen plays. EPA three decimals, WPA ×100. |
| Validation table | validation.pfr.{players,snaps,rho,r2,gain_p}, validation.edge.{20,100}, validation.latent.{cut}.{stress.beta_change,bootstrap.mean,bootstrap.nested_pb} | 07.pfr.tests.prss100, 08.models.pool.posterior.dt_minus_edge by cut, 08b stress and all paired comparators. Positive fractions ×100. |
| Pilot | repeats.{bc,fb}.{players,events,repeated,names} and players[].{bc_rep_count,fb_rep_count,pb_drill_count} | Distinct eligible event IDs per player. |

Filter constants and synthetic tests live in src/bdb/kinematics.py and tests/test_kinematics_synthetic.py. Draft and injury context comes from the [NFL draft tracker](https://www.nfl.com/draft/tracker/2024/rounds/1), [Arizona's announcement](https://www.azcardinals.com/news/with-first-round-pick-no-2-cardinals-take-darius-robinson) and [career record](https://www.azcardinals.com/team/players-roster/darius-robinson/career).

## Draft 3 additions

The generated artifacts/claim_ledger.csv enumerates numeric bundle values excluding identifier and index fields by JSON pointer. Scripts read values before rounding. Filter settings, priors, cutoffs and directions are design constants. The frozen Draft 2 audit is outside the submission.

| Claim | Bundle path | Units and sample |
|---|---|---|
| Timing | survival.clocks, sensitivity, rush_audit, strict, historical, rookie_years | Integer counts, seconds, HR per anchored-snap SD. Full adjudication ledger in experiment 11. |
| Peak and split | movement.events, checks.{drill}.{late,matched,year,rank} | Seconds since first retained frame for peak_s and turn bounds. Relative fractions use full event. Physical SI, 2 decimals. |
| Model changes | benchmarks.{cut}.{paired,pairs,refit,bias_share,complete,missing} | First minus second, 3 decimals. Loss and Brier favor lower. Bootstrap conditions on fixed predictions. |
| 2025 | rookie.years.2025.{1,20,40,100} | Rookie opportunities only. Forecast counts use observed n. |
| Swaps and interval sensitivity | decisions.{all,missing}.{loco,rookie,years.year.prior}.{base,gm,grade,physical}.{top,bottom} | Sum k over sum n. Differences in rates ×100, opportunity and production per selection. |
| NFL movement | transfer.{1000,1500,2000}.cuts.20, transfer.case | Millisecond windows, eligible windows per player. Rank ρ to two decimals. Relative meters from snap. |

## Draft 4 additions

| Reader claim | Bundle fields | Population and display |
|---|---|---|
| Traditional measurements | benchmarks.100.complete.traditional.r2 and peers.traditional | Refit 19 complete versus 24 imputed, opportunity-weighted R² to three decimals |
| Movement robustness | movement.grid, noise.mean, noise.band90, events[].upper_frames | 24-player class holdout, simulation 5th to 95th percentile |
| Class variation | survival.rookie_years.{year}.strict and survival.sensitivity.{draft,season_experience,omit2024,schoenfeld} | Rookie ≥40, full scale per anchored SD, 95% HR limits |
| Prior boards | decisions.missing.years.{year}.prior.{base,gm}.top | Credited pressures / observed interior opportunities, all selected players for production |
| Efficiency versus volume | decisions.missing.loco.gm.top.differences.{rate,production} | 100,000 draws, rate ×100 in points and production per selection to two decimals |
| Rookie calibration | rookie.years.{year}.1.chronological_pb_500_calibration | Sum predicted probability times rookie exposure against observed count |
| Transfer sensitivity | transfer.{ms}.robustness.{original,common,min5}.{linear,categorical} | Player partial rank correlation and 95% interval |
