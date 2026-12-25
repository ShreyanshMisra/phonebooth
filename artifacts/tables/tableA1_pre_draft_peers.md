### Table A1. Technical Appendix: Pre-draft peers, GM backtest, and robustness audit

| Check | Metric | Result | Context |
|---|---|---|---|
| Pre-draft Heavy-DL PBS | ΔNLL (mnat) / R² | +3.36 mnat / +0.509 alone | DL ≥ 280 lb (58 peers); P(gain > 0) = 1.000 vs. shrunk Bayes controls |
| 2.5 s QB pocket closure | Spearman ρ (p) | +0.45 (0.006) / +0.66 (0.004) | All 37 tackles vs. 17 rookies in 2025 (meters closed toward QB) |
| GM pooled opt-outs | Rate (gain) | 8.2% → 9.4% (+1.23 pp) | 11/35 picked; CI +0.10 to +3.43; +2.36/pick |
| GM 2025 prior-season | Rate (pressures) | 6.1% → 7.1% | 41/672 vs. 39/552 (Tafuna replaced Collins) |
| GM rookie-only | Year-1 rate | 7.1% → 8.5% | Rookie snaps (107/1,500 vs. 103/1,214) |
| Drop top-3 snap leaders | Weighted R² | +0.310 / +0.114 refit | Excludes Benton, Dexter, Murphy (34% snaps) |
| Weight filter (≥ 280 lb) | Weighted R² | +0.275 | No position hindsight (n = 30 DL, 9,035 snaps) |
| Single-drill shrinkage | EB factor / rank | 0.7071 (#5 → #7) | Payton Page (Four-Bag only, 4.432 m/s²) |
| Tracking noise Monte Carlo | Mean R² [90% band] | +0.325 [-0.016, +0.566] | 500-draw ±0.02 yd Gaussian perturbation (seed 2027) |
| Exclude 2024 class | 4 s Cox HR | 1.14 | Drops top rookie class (95% CI crosses 1) |
| 0.5–0.8 s windows | PB-alone R² | +0.491 to +0.513 | Top-10% trim +0.513 vs. p95 +0.610 |
| Year-1 rookie alignment | Heavy PBS vs. ctrl ΔNLL | +2.93 mnat (R² +0.221) | Year-1 only (17 tackles, ≥ 100 rookie snaps) |
| External PFR check | Partial ρ / R² | +0.591 / -0.414 | 23 tackles, 6,894 snaps (p = 0.007) |
| Prior-season GM board | Held-out ρ | +0.61 / -0.17 | 2024 vs. 2025 replay (GM R² -0.054) |

*Technical Appendix Table A1. Sources: NFL BDB 2027, nflverse/FTN, Pro Football Reference.*
