### Table A4. Physics vs. Frontier ML trajectory benchmarks (n = 24, ≥ 100 snaps)

| Model | Held-out NLL | ΔNLL vs. Mean (mnat) | Weighted R² |
|---|---|---|---|
| Pre-draft Heavy-DL PBS alone (100+ snaps) | 0.26638 | +3.10 | +0.509 |
| Shrunk Bayes + Heavy-DL PBS (6 controls) | 0.26779 | +1.69 | +0.199 |
| 6 Controls + Turning Accel aₙ (GLM) | 0.26730 | +2.18 | +0.324 |
| 6 Controls + Turning Force Fₙ (GLM) | 0.26794 | +1.54 | +0.170 |
| TabPFN + Turning Accel aₙ | 0.26808 | +1.40 | +0.237 |
| ROCKET Ridge Convolutions (raw trajectory) | 0.26902 | +0.46 | -0.062 |
| TabPFN Base (6 controls) | 0.26935 | +0.13 | -0.152 |
| Lévy Area Signature (controls + path) | 0.27031 | -0.83 | -0.422 |
| Optimal Transport (controls + path) | 0.27070 | -1.22 | -0.559 |
| Path Log-Signatures (controls + path) | 0.27120 | -1.72 | -0.586 |

*Source: artifacts/metrics/05_frontier_ml.json and leave-one-class-out benchmark (n = 24 regulars, 6,665 snaps).*
