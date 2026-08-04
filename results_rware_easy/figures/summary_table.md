# RWARE benchmark summary

Threshold for time-to-return: **50% of best final return** across all (algo, k) — here **R\* = 0.000**.

## Headline metrics per (algo, k)

| algo | k | seeds | final return (mean ± std) | 95% CI | AUC | wall (s) | comm (bits/step) | params |
|---|---|---|---|---|---|---|---|---|
| alternating | 1 | 2 | 0.000 ± 0.000 | [0.000, 0.000] | 0.000 | 156.8 | 7 | 98842 |
| alternating | 4 | 2 | 0.000 ± 0.000 | [0.000, 0.000] | 0.000 | 154.9 | 28 | 98842 |
| ippo | 1 | 2 | 0.000 ± 0.000 | [0.000, 0.000] | 0.000 | 118.4 | 0 | 56838 |
| ippo | 4 | 2 | 0.000 ± 0.000 | [0.000, 0.000] | 0.000 | 120.2 | 0 | 56838 |
| mappo | 1 | 2 | 0.000 ± 0.000 | [0.000, 0.000] | 0.000 | 128.7 | 28 | 91014 |
| mappo | 4 | 2 | 0.000 ± 0.000 | [0.000, 0.000] | 0.000 | 126.7 | 28 | 91014 |
| qmix | 1 | 2 | 0.000 ± 0.000 | [0.000, 0.000] | 0.000 | 418.6 | 28 | 107654 |
| qmix | 4 | 2 | 0.000 ± 0.000 | [0.000, 0.000] | 0.000 | 419.7 | 28 | 107654 |

## Time-to-return ≥ 0.000

| algo | k | env steps | wall-clock (s) |
|---|---|---|---|
| alternating | 1 | 2,000 | 8.9 |
| alternating | 4 | 2,000 | 8.5 |
| ippo | 1 | 2,000 | 3.0 |
| ippo | 4 | 2,000 | 2.8 |
| mappo | 1 | 2,000 | 3.0 |
| mappo | 4 | 2,000 | 3.0 |
| qmix | 1 | 2,000 | 3.1 |
| qmix | 4 | 2,000 | 3.1 |

## Unilateral-improvement gaps (alternating-BR only)

Mean |gap| over training iterations. → 0 at Nash of the BR dynamics.

| k | dispatcher |gap| | local |gap| | TRPO accept rate |
|---|---|---|---|
| 1 | 0.0000 | 0.0012 | 1.000 |
| 4 | 0.0000 | 0.0013 | 1.000 |
