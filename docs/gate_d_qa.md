> ARCHIVED · Draft 2 · Historical results only. Superseded by Draft 4.

# Gate D QA sign-off · Pass Rush in a Phone Booth

**Passed locally · 17 December 2026 · 1,841 visible words.** The count includes headings, six captions, both tables, links and credits. Chrome innerText, the preview builder and the separately rendered executed notebook agreed.

[Preview](../submission/preview.html) · [Executed notebook](../submission/phonebooth_bdb2027.ipynb) · [Offline companion](../submission/companion.html) · [Source package](../submission/source.zip) · [Claim inventory](claim_inventory.md) · [Methods](revision_decisions.md)

## Verification

- Ran experiment 10, bundle export, all figures and tables, web data sync, notebook execution and dataset staging in sequence. The final run reused input-keyed Bayesian fits after a fresh refit. GM forecasts and historical validation results come from pinned experiment outputs. The notebook verifies and displays attached assets. Full research reproduction requires authorized tracking inputs.
- Python passed 54 tests with zero skips. Four upstream lifelines deprecation warnings remain. Ruff passed. Both npm test and the direct tsx command passed the same six tests with zero skips. TypeScript and Vite passed.
- Verified all 19 archived files and 37 input hashes, including the uploader and historical metrics. The staged files match their sources byte for byte. See [SHA-256 manifest](draft2_checksums.sha256).
- Tested the preview and offline companion at 320, 390, 768 and 1,360 px. Checked board search, loading Sweat into replay and playback. No page overflow or JavaScript exceptions. Checked the executed notebook via nbconvert at 360 and 1,360 px. Six figures and two tables rendered with no visible verification output.
- The [planned site](https://phoneboothnfl.vercel.app/) is a placeholder. The linked GitHub repository was empty at review. No remote publishing or live Kaggle test was performed. Hosted notebook sanitization may affect download links. The staged files also contain the source and offline companion directly.

## Interior outcomes

The 52-player board has 42 observed players, 540 pressures and 7,429 opportunities. A zero denominator is missing. Ty Robinson's 0/33 is 0.00%.

| Player | Pressures / opportunities | Rate |
|---|---:|---:|
| Byron Murphy II | 58/580 | 10.00% |
| Darius Robinson | 5/250 | 2.00% |
| T'Vondre Sweat | 38/424 | 8.96% |
| Gervon Dexter | 85/823 | 10.33% |
| Alfred Collins | 8/219 | 3.65% |
| C.J. West | 8/137 | 5.84% |

Murphy's unrounded physical mean is 5.5224717 m/s². Reporting 5.52 avoids rounding the drill inputs first. Robinson's is 3.4129390 m/s². The board orders annual Combine DL percentiles, breaking ties with the DL composite. The recalculated ≥ 280 lb interior check uses 9,035 snaps. Run & Club's primary partial correlation is +0.03.

## Held-out predictions

Weighted R² on the same 24 players with ≥ 100 opportunities, 506 pressures on 6,665 snaps. Within-year columns use that class's outcome variance. The GM pair trains at ≥ 20. These class holdouts can include future seasons.

| Model | Pooled | 2023 | 2024 | 2025 |
|---|---:|---:|---:|---:|
| **Primary Bayesian, six controls + PB** | +0.475 | +0.511 | +0.552 | -0.682 |
| Training mean | -0.189 | -1.095 | -0.003 | -1.432 |
| Pick, retrospective | -0.193 | -1.086 | -0.001 | -1.485 |
| Pick + PB | +0.564 | +0.501 | +0.696 | -0.529 |
| Traditional Combine | -0.646 | -0.782 | -0.113 | -5.076 |
| Traditional + PB | +0.261 | +0.203 | +0.253 | -0.738 |
| NGS athleticism and production | -0.188 | -1.226 | +0.050 | -1.449 |
| NGS + PB | +0.463 | +0.370 | +0.709 | -1.198 |
| Six controls | -0.531 | -1.073 | -0.039 | -4.043 |
| Six controls + PB ridge | +0.324 | +0.103 | +0.415 | -0.752 |
| PB alone, exploratory | +0.610 | +0.531 | +0.724 | -0.322 |
| PB alone, Combine DL | +0.346 | -0.560 | +0.566 | -0.224 |
| Force alone | +0.268 | -0.558 | +0.521 | -0.669 |
| Expanded | -0.373 | -0.945 | -0.108 | -2.689 |
| Expanded + PB | +0.171 | -0.046 | +0.229 | -1.003 |
| GM Combine only | -0.637 | -2.894 | +0.094 | -2.811 |
| GM with drills | -0.062 | -1.576 | +0.365 | -1.214 |

The exploratory model's paired log-score advantage over Bayes includes zero in its 95% interval. Among prospects missing a timed test, the top quarter improved from 8.16% to 9.39% (+1.23 percentage points, paired 95% interval +0.08 to +3.34). These intervals hold forecasts fixed.

## Chronological and rookie checks

| Draft | Prior training n | Observed n | Seasons | Combine ρ | GM ρ [95%] | Top / bottom rates |
|---|---:|---:|---:|---:|---:|---:|
| 2024 | 7 | 13 | 2 | +0.588 | +0.610 [+0.091, +0.894] | 8.23% / 5.19% |
| 2025 | 17 | 20 | 1 | -0.287 | -0.165 [-0.589, +0.326] | 6.75% / 6.92% |

| Rookie year, ≥ 1 | Players | Pressures / snaps | Movement ρ | Class-held-out GM ρ | Prior-only GM ρ |
|---|---:|---:|---:|---:|---:|
| 2023 | 9 | 70/849 | +0.500 | +0.633 | — |
| 2024 | 11 | 84/1,246 | +0.688 | +0.651 | +0.532 |
| 2025 | 20 | 106/1,914 | +0.242 | -0.289 | -0.165 |

The 2025 rookie hazard ratio was 1.01 under the earlier controls and 0.96 on the common scale. The primary blitz interaction was 1.109 [0.907, 1.355]. At three seconds the competing-risk estimates were 4.99%, 3.32% and 2.34%. Across 6,514 unique non-screen plays, 519 pressured, adjusted offensive EPA was 0.520 lower with pressure.

## Visual review

Inspected the rendered figures and checked text boxes for overlap and page overflow. All six passed. The 102-frame GIF is 479,379 bytes. The screenshot arranges the actual preview images in two columns. [Layout results](../artifacts/layout_checks.json)
[Figure 1](../artifacts/figures/fig1_hero_phonebooth.gif)
[Figure 2](../artifacts/figures/fig2_opt_out_cliff.png)
[Figure 3](../artifacts/figures/fig3_drills_and_benchmark.png)
[Figure 4](../artifacts/figures/fig4_survival_race.png)
[Figure 5](../artifacts/figures/fig5_scouting_quadrant.png)
[Figure 6](../artifacts/figures/fig6_gm_backtest.png)

![Six figures from the rendered article](draft2_figures.png)
