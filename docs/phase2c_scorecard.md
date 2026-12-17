> ARCHIVED · Draft 1 research · Historical results only. Superseded by Draft 4.

# Phase 2C scorecard

Use the measured two-drill average as a secondary scouting signal. The latent model beats the training mean but trails the simpler regularized GLM at both thresholds. The 2025 draft replay does not support a stand-alone ranking rule.

See the [experiment log](experiment_log.md) for assumptions, qualification rules and timing. All ΔLL values are milli-nats per snap, with positive values favoring the candidate. Results below are rounded. Full precision, diagnostics and player IDs are in the [JSON files](../artifacts/metrics).

## External context

Cox estimates use player-clustered intervals per one snap-weighted SD. The last row in each block is a ratio of hazards from a common interaction model. A rusher count does not identify the blocking assignment.

| Screens | Rushers | Snaps | Events | HR with throw time | 95% interval | HR without throw time |
|---|---|---|---|---|---|---|
| Kept | all | 7427 | 540 | 1.22428 | 1.06067 to 1.41314 | 1.24416 |
| Kept | le4 | 5483 | 427 | 1.17545 | 1.00786 to 1.37091 | 1.19216 |
| Kept | 3to4 | 5451 | 423 | 1.17138 | 1.00670 to 1.36299 | 1.19198 |
| Kept | four | 5299 | 409 | 1.18648 | 1.03022 to 1.36644 | 1.21048 |
| Kept | blitz | 1944 | 113 | 1.52456 | 1.21831 to 1.90780 | 1.53922 |
| Kept | blitz_to_four_interaction | 7243 | 522 | 1.10893 | 0.90722 to 1.35549 | — |
| Removed | all | 6903 | 523 | 1.22788 | 1.07357 to 1.40436 | 1.24763 |
| Removed | le4 | 5082 | 414 | 1.17842 | 1.01737 to 1.36497 | 1.19480 |
| Removed | 3to4 | 5051 | 410 | 1.17380 | 1.01514 to 1.35726 | 1.19431 |
| Removed | four | 4910 | 398 | 1.16956 | 1.01473 to 1.34802 | 1.19274 |
| Removed | blitz | 1821 | 109 | 1.53505 | 1.23630 to 1.90598 | 1.54971 |
| Removed | blitz_to_four_interaction | 6731 | 507 | 1.13499 | 0.93076 to 1.38404 | — |

| Min snaps | GLM sample | DTs | Snaps | NLL | R² | Slope | ΔLL vs mean |
|---|---|---|---|---|---|---|---|
| 20 | all | 37 | 7373 | 0.25826 | 0.30959 | 1.13292 | 2.59165 |
| 20 | matched_before | 37 | 7373 | 0.25826 | 0.30959 | 1.13292 | 2.59165 |
| 20 | no_screen | 37 | 6850 | 0.26594 | 0.29990 | 1.12208 | 2.56947 |
| 20 | no_screen_rpo | 37 | 6821 | 0.26605 | 0.28880 | 1.11318 | 2.59024 |
| 100 | all | 24 | 6665 | 0.26730 | 0.32353 | 1.01301 | 2.17795 |
| 100 | matched_before | 23 | 6563 | 0.26865 | 0.25416 | 1.04635 | 1.96778 |
| 100 | no_screen | 23 | 6112 | 0.27618 | 0.22178 | 1.00659 | 1.85812 |
| 100 | no_screen_rpo | 23 | 6087 | 0.27619 | 0.21269 | 0.99267 | 1.89699 |

The PFR permutation test uses a shared null-selected penalty. Its p-value tests prediction gain, separate from the reported partial Spearman statistic.

| Ledger and threshold | N | Partial ρ | ΔLL vs mean | ΔLL vs controls | R² | Permutation p |
|---|---|---|---|---|---|---|
| prss20 | 35 | 0.38180 | 0.43861 | 0.49340 | -0.20321 | 0.04695 |
| qbkd20 | 35 | 0.25942 | -0.14664 | 0.03263 | -0.63950 | 0.30170 |
| prss100 | 23 | 0.59091 | -0.02510 | 2.01041 | -0.41426 | 0.00699 |
| qbkd100 | 23 | 0.25186 | -0.14475 | 1.81929 | -0.82700 | 0.44555 |

## At least 20 interior snaps

37 DTs, 7,373 snaps and 534 blocked pressures. The last three rows score pre-draft inputs trained on the ≥20 sample. The controls column uses nested GLM controls.

| Model | NLL | Brier | R² | Slope | Intercept | ΔLL vs mean | ΔLL vs controls |
|---|---|---|---|---|---|---|---|
| Training mean | 0.26085 | 0.06731 | -0.19180 | -2.40897 | -8.74995 | 0.00000 | 0.38364 |
| Nested controls | 0.26124 | 0.06739 | -0.30447 | -0.02565 | -2.61640 | -0.38364 | 0.00000 |
| Nested PB | 0.25826 | 0.06697 | 0.30959 | 1.13292 | 0.36712 | 2.59165 | 2.97529 |
| base | 0.26257 | 0.06753 | -0.50878 | -0.23385 | -3.17425 | -1.71012 | -1.32648 |
| tight | 0.26097 | 0.06732 | -0.20335 | -0.64622 | -4.25939 | -0.11899 | 0.26465 |
| latent | 0.25935 | 0.06711 | 0.10184 | 0.75745 | -0.56320 | 1.50017 | 1.88381 |
| panelbase | 0.26253 | 0.06754 | -0.52207 | -0.21063 | -3.10886 | -1.67695 | -1.29331 |
| panel | 0.25931 | 0.06710 | 0.11027 | 0.73696 | -0.62611 | 1.54628 | 1.92992 |
| poolbase | 0.26141 | 0.06738 | -0.29505 | 0.07656 | -2.34850 | -0.55246 | -0.16882 |
| pool | 0.25952 | 0.06712 | 0.08291 | 0.61571 | -0.94776 | 1.33578 | 1.71942 |
| baseline_500 | 0.26211 | 0.06748 | -0.43129 | -0.28840 | -3.31771 | -1.25478 | -0.87114 |
| combine_only_500 | 0.26213 | 0.06749 | -0.44966 | -0.27751 | -3.28478 | -1.27906 | -0.89542 |
| pb_500 | 0.25987 | 0.06718 | 0.00051 | 0.55688 | -1.08958 | 0.98613 | 1.36977 |

| Model | Parameter | Mean | 5% | 95% | P(positive) |
|---|---|---|---|---|---|
| latent | beta  | 0.36790 | 0.12318 | 0.62963 | 0.99100 |
| latent | beta_per_sd  | 0.21705 | 0.07194 | 0.36390 | 0.99100 |
| latent | four_bag sigma | 0.80770 | 0.61997 | 1.01835 | — |
| latent | four_bag reliability | 0.36192 | 0.17372 | 0.57473 | — |
| latent | body_control sigma | 0.82896 | 0.64566 | 1.03303 | — |
| latent | body_control reliability | 0.34979 | 0.17193 | 0.55362 | — |
| panel | year2  | 0.06933 | -0.13879 | 0.27892 | 0.71600 |
| panel | year3  | 0.10131 | -0.15386 | 0.36007 | 0.74325 |
| panel | breakout  | 0.05015 | -0.24490 | 0.35623 | 0.60900 |
| pool | beta  | 0.48959 | 0.21291 | 0.79122 | 0.99517 |
| pool | beta_edge  | 0.43010 | 0.09036 | 0.78180 | 0.97892 |
| pool | dt_minus_edge  | 0.05948 | -0.27830 | 0.40303 | 0.61650 |

### Paired bootstrap and influence

The latent model is the candidate in every row. Positive fractions are empirical over 2,000 paired player resamples with forecasts frozen.

| Comparator | ΔLL | 95% interval | Positive fraction |
|---|---|---|---|
| mean | 1.50017 | 0.19466 to 2.80791 | 0.98600 |
| base | 3.21028 | 1.28523 to 5.16184 | 1.00000 |
| nested_controls | 1.88381 | 0.48350 to 3.56601 | 0.99600 |
| nested_pb | -1.09149 | -2.00473 to -0.29551 | 0.00150 |
| tight | 1.61916 | 0.09751 to 2.89266 | 0.98100 |

Rankings use absolute changes. Each row drops the first two players together and refits all folds. The final columns refer to the latent model against the training mean.

| Ranking | First | Second | Third | Refit β | Refit ΔLL | 95% interval |
|---|---|---|---|---|---|---|
| beta_change | Darius Robinson | Alfred Collins | Joshua Farmer | 0.17929 | 0.47239 | -0.91484 to 2.02368 |
| glm_delta_change | Gervon Dexter | Brandon Dorlus | Alfred Collins | 0.32668 | 0.47506 | -0.85844 to 1.78054 |
| fixed_oof_change | Alfred Collins | Keeanu Benton | Darius Robinson | 0.34311 | 0.55629 | -0.73733 to 1.91858 |

## At least 100 interior snaps

24 DTs, 6,665 snaps and 506 blocked pressures. The last three rows score pre-draft inputs trained on the ≥20 sample. The controls column uses nested GLM controls.

| Model | NLL | Brier | R² | Slope | Intercept | ΔLL vs mean | ΔLL vs controls |
|---|---|---|---|---|---|---|---|
| Training mean | 0.26948 | 0.07026 | -0.18889 | -2.24008 | -8.14355 | 0.00000 | 1.10287 |
| Nested controls | 0.27058 | 0.07046 | -0.53116 | -0.30018 | -3.25633 | -1.10287 | 0.00000 |
| Nested PB | 0.26730 | 0.06997 | 0.32353 | 1.01301 | 0.05602 | 2.17795 | 3.28081 |
| base | 0.27202 | 0.07065 | -0.85507 | -0.38711 | -3.49914 | -2.54382 | -1.44096 |
| tight | 0.26977 | 0.07030 | -0.25742 | -0.88668 | -4.77238 | -0.29476 | 0.80811 |
| latent | 0.26770 | 0.07003 | 0.22285 | 0.87099 | -0.31026 | 1.77521 | 2.87807 |
| panelbase | 0.27217 | 0.07068 | -0.90863 | -0.36451 | -3.43406 | -2.68757 | -1.58470 |
| panel | 0.26774 | 0.07003 | 0.21548 | 0.81947 | -0.44385 | 1.73917 | 2.84203 |
| poolbase | 0.27052 | 0.07040 | -0.43004 | 0.00805 | -2.47853 | -1.04565 | 0.05721 |
| pool | 0.26821 | 0.07007 | 0.14018 | 0.60887 | -0.97278 | 1.27182 | 2.37468 |
| baseline_500 | 0.27147 | 0.07052 | -0.62805 | -0.32836 | -3.37205 | -1.98830 | -0.88544 |
| combine_only_500 | 0.27143 | 0.07052 | -0.63693 | -0.31792 | -3.33977 | -1.95579 | -0.85292 |
| pb_500 | 0.26899 | 0.07019 | -0.06211 | 0.54050 | -1.08467 | 0.48856 | 1.59142 |

| Model | Parameter | Mean | 5% | 95% | P(positive) |
|---|---|---|---|---|---|
| latent | beta  | 0.38949 | 0.17160 | 0.63362 | 0.99600 |
| latent | beta_per_sd  | 0.28290 | 0.12205 | 0.46382 | 0.99600 |
| latent | four_bag sigma | 0.78050 | 0.55351 | 1.03543 | — |
| latent | four_bag reliability | 0.47308 | 0.24458 | 0.71268 | — |
| latent | body_control sigma | 0.82112 | 0.58478 | 1.09782 | — |
| latent | body_control reliability | 0.44985 | 0.23357 | 0.67836 | — |
| panel | year2  | 0.06466 | -0.14787 | 0.27978 | 0.68850 |
| panel | year3  | 0.07966 | -0.19646 | 0.34932 | 0.68275 |
| panel | breakout  | 0.03269 | -0.23691 | 0.31428 | 0.57925 |
| pool | beta  | 0.43065 | 0.17091 | 0.70277 | 0.99569 |
| pool | beta_edge  | 0.32561 | -0.05886 | 0.68637 | 0.92569 |
| pool | dt_minus_edge  | 0.10505 | -0.23846 | 0.46553 | 0.68417 |

### Paired bootstrap and influence

The latent model is the candidate in every row. Positive fractions are empirical over 2,000 paired player resamples with forecasts frozen.

| Comparator | ΔLL | 95% interval | Positive fraction |
|---|---|---|---|
| mean | 1.77521 | 0.22267 to 3.31619 | 0.98750 |
| base | 4.31903 | 2.18229 to 6.81364 | 1.00000 |
| nested_controls | 2.87807 | 1.42964 to 4.77037 | 1.00000 |
| nested_pb | -0.40274 | -1.09614 to 0.25120 | 0.10650 |
| tight | 2.06997 | 0.59895 to 3.46195 | 0.99750 |

Rankings use absolute changes. Each row drops the first two players together and refits all folds. The final columns refer to the latent model against the training mean.

| Ranking | First | Second | Third | Refit β | Refit ΔLL | 95% interval |
|---|---|---|---|---|---|---|
| beta_change | Darius Robinson | Jordan Phillips | Zeek Biggers | 0.27611 | 1.13764 | -0.25286 to 2.55277 |
| glm_delta_change | T'Vondre Sweat | Gervon Dexter | Alfred Collins | 0.36181 | 1.55606 | -0.14722 to 3.22535 |
| fixed_oof_change | Alfred Collins | Adetomiwa Adebawore | Keeanu Benton | 0.37724 | 0.50429 | -0.49299 to 1.34914 |

## Draft-room replay

Quartiles are formed before excluding players with zero opportunity. Rates pool observed pressure counts. EPA equivalents per 500 use the training sample’s adjusted association. Rank statistics use players with observed rates.

| Cohort | Board | Quartile | Observed | Picks | Pressures | Snaps | Rate | EPA equivalent per 500 |
|---|---|---|---|---|---|---|---|---|
| all | baseline_500 | pooled_top | 13 | 14 | 259 | 3715 | 0.06972 | 18.65917 |
| all | baseline_500 | pooled_bottom | 8 | 14 | 45 | 733 | 0.06139 | 16.03442 |
| opt_out | baseline_500 | pooled_top | 11 | 11 | 257 | 3151 | 0.08156 | 21.60130 |
| opt_out | baseline_500 | pooled_bottom | 6 | 11 | 33 | 563 | 0.05861 | 15.33156 |
| all | combine_only_500 | pooled_top | 13 | 14 | 259 | 3715 | 0.06972 | 18.65917 |
| all | combine_only_500 | pooled_bottom | 8 | 14 | 30 | 535 | 0.05607 | 14.34347 |
| opt_out | combine_only_500 | pooled_top | 11 | 11 | 257 | 3151 | 0.08156 | 21.60130 |
| opt_out | combine_only_500 | pooled_bottom | 6 | 11 | 18 | 365 | 0.04932 | 12.47176 |
| all | pb_500 | pooled_top | 12 | 14 | 366 | 4212 | 0.08689 | 22.43473 |
| all | pb_500 | pooled_bottom | 8 | 14 | 57 | 853 | 0.06682 | 16.91303 |
| opt_out | pb_500 | pooled_top | 9 | 11 | 283 | 3015 | 0.09386 | 24.54901 |
| opt_out | pb_500 | pooled_bottom | 6 | 11 | 33 | 508 | 0.06496 | 16.99147 |

| Sample | Year | Board | Observed | ρ | NDCG | Top rate | Bottom rate | Top EPA per 500 | Bottom EPA per 500 |
|---|---|---|---|---|---|---|---|---|---|
| all | 2023 | baseline_500 | 9 | 0.18333 | 0.85818 | 0.07135 | 0.04425 | 17.15859 | 10.64038 |
| all | 2024 | baseline_500 | 13 | 0.19231 | 0.91364 | 0.07566 | 0.06522 | 21.40325 | 18.44928 |
| all | 2025 | baseline_500 | 20 | -0.36179 | 0.71453 | 0.05179 | 0.06422 | 13.23713 | 16.41330 |
| opt_out | 2023 | baseline_500 | 5 | 0.20000 | 0.88908 | 0.09923 | 0.04425 | 23.86167 | 10.64038 |
| opt_out | 2024 | baseline_500 | 8 | 0.71429 | 0.97840 | 0.08283 | 0.05988 | 23.43155 | 16.93946 |
| opt_out | 2025 | baseline_500 | 14 | -0.34505 | 0.71183 | 0.05085 | 0.06360 | 12.99552 | 16.25587 |
| all | 2023 | combine_only_500 | 9 | 0.18333 | 0.85818 | 0.07135 | 0.04425 | 17.15859 | 10.64038 |
| all | 2024 | combine_only_500 | 13 | 0.20879 | 0.91444 | 0.07566 | 0.04839 | 21.40325 | 13.68818 |
| all | 2025 | combine_only_500 | 20 | -0.35577 | 0.71461 | 0.05179 | 0.06111 | 13.23713 | 15.61868 |
| opt_out | 2023 | combine_only_500 | 5 | 0.20000 | 0.88908 | 0.09923 | 0.04425 | 23.86167 | 10.64038 |
| opt_out | 2024 | combine_only_500 | 8 | 0.73810 | 0.98063 | 0.08283 | 0.02222 | 23.43155 | 6.28642 |
| opt_out | 2025 | combine_only_500 | 14 | -0.33626 | 0.71200 | 0.05085 | 0.05797 | 12.99552 | 14.81614 |
| all | 2023 | pb_500 | 9 | 0.55000 | 0.97384 | 0.09048 | 0.06607 | 21.75705 | 15.88708 |
| all | 2024 | pb_500 | 13 | 0.39011 | 0.93432 | 0.09265 | 0.05036 | 26.21076 | 14.24621 |
| all | 2025 | pb_500 | 20 | -0.28883 | 0.72455 | 0.05990 | 0.07349 | 15.30919 | 18.78267 |
| opt_out | 2023 | pb_500 | 5 | 0.80000 | 0.99753 | 0.10317 | 0.04425 | 24.80912 | 10.64038 |
| opt_out | 2024 | pb_500 | 8 | 0.85714 | 0.99285 | 0.09402 | 0.05988 | 26.59640 | 16.93946 |
| opt_out | 2025 | pb_500 | 14 | -0.24396 | 0.72933 | 0.06316 | 0.07895 | 16.14180 | 20.17725 |
| Prior seasons only | 2024 | pb_500 | 13 | 0.60989 | 0.94153 | 0.08234 | 0.05189 | 28.89287 | 18.20702 |
| Prior seasons only | 2024 | baseline_500 | 13 | 0.58791 | 0.93995 | 0.08234 | 0.05189 | 28.89287 | 18.20702 |
| Prior seasons only | 2024 | combine_only_500 | 13 | 0.58791 | 0.93995 | 0.08234 | 0.05189 | 28.89287 | 18.20702 |
| Prior seasons only | 2025 | pb_500 | 20 | -0.16548 | 0.74604 | 0.06755 | 0.06923 | 16.26189 | 16.66708 |
| Prior seasons only | 2025 | baseline_500 | 20 | -0.24445 | 0.73669 | 0.06000 | 0.06422 | 14.44480 | 15.46079 |
| Prior seasons only | 2025 | combine_only_500 | 20 | -0.28733 | 0.73054 | 0.06000 | 0.06343 | 14.44480 | 15.27124 |

