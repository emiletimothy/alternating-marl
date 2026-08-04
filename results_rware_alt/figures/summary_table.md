# RWARE benchmark summary

Threshold for time-to-return: **50% of best final return** across all (algo, k) — here **R\* = 0.068**.

## Headline metrics per (algo, k)

| algo | k | seeds | final return (mean ± std) | 95% CI | AUC | wall (s) | comm (bits/step) | params |
|---|---|---|---|---|---|---|---|---|
| alternating | 1 | 3 | 0.097 ± 0.109 | [0.000, 0.249] | 0.134 | 734.3 | 7 | 98842 |
| alternating | 2 | 3 | 0.136 ± 0.090 | [0.020, 0.241] | 0.134 | 752.7 | 14 | 98842 |
| alternating | 4 | 3 | 0.000 ± 0.000 | [0.000, 0.000] | 0.050 | 658.0 | 28 | 98842 |

## Time-to-return ≥ 0.068

| algo | k | env steps | wall-clock (s) |
|---|---|---|---|
| alternating | 1 | 10,000 | 14.0 |
| alternating | 2 | 10,000 | 16.5 |
| alternating | 4 | 10,000 | 13.9 |

## Unilateral-improvement gaps (alternating-BR only)

Mean |gap| over training iterations. → 0 at Nash of the BR dynamics.

| k | dispatcher |gap| | local |gap| | TRPO accept rate |
|---|---|---|---|
| 1 | 0.0004 | 0.0051 | 1.000 |
| 2 | 0.0004 | 0.0048 | 1.000 |
| 4 | 0.0006 | 0.0054 | 1.000 |
