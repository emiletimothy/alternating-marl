# RWARE benchmark summary

Threshold for time-to-return: **50% of best final return** across all (algo, k) — here **R\* = 0.000**.

## Headline metrics per (algo, k)

| algo | k | seeds | final return (mean ± std) | 95% CI | AUC | wall (s) | comm (bits/step) | params |
|---|---|---|---|---|---|---|---|---|
| alternating | 1 | 2 | 0.000 ± 0.000 | [0.000, 0.000] | 0.000 | 126.1 | 8 | 101922 |
| alternating | 4 | 2 | 0.000 ± 0.000 | [0.000, 0.000] | 0.000 | 125.8 | 32 | 101922 |
| alternating | 16 | 2 | 0.000 ± 0.000 | [0.000, 0.000] | 0.000 | 97.1 | 128 | 101922 |
| ippo | 1 | 2 | 0.000 ± 0.000 | [0.000, 0.000] | 0.000 | 92.3 | 0 | 56838 |
| ippo | 4 | 2 | 0.000 ± 0.000 | [0.000, 0.000] | 0.000 | 80.7 | 0 | 56838 |
| ippo | 16 | 2 | 0.000 ± 0.000 | [0.000, 0.000] | 0.000 | 81.3 | 0 | 56838 |
| mappo | 1 | 2 | 0.000 ± 0.000 | [0.000, 0.000] | 0.000 | 266.8 | 128 | 227718 |
| mappo | 4 | 2 | 0.000 ± 0.000 | [0.000, 0.000] | 0.000 | 352.4 | 128 | 227718 |
| mappo | 16 | 2 | 0.000 ± 0.000 | [0.000, 0.000] | 0.000 | 607.2 | 128 | 227718 |
| qmix | 1 | 2 | 0.000 ± 0.000 | [0.000, 0.000] | 0.000 | 976.0 | 128 | 337670 |
| qmix | 4 | 2 | 0.000 ± 0.000 | [0.000, 0.000] | 0.000 | 1687.9 | 128 | 337670 |
| qmix | 16 | 2 | 0.000 ± 0.000 | [0.000, 0.000] | 0.000 | 1430.9 | 128 | 337670 |

## Time-to-return ≥ 0.000

| algo | k | env steps | wall-clock (s) |
|---|---|---|---|
| alternating | 1 | 600 | 17.9 |
| alternating | 4 | 600 | 17.4 |
| alternating | 16 | 600 | 9.9 |
| ippo | 1 | 600 | 7.9 |
| ippo | 4 | 600 | 6.8 |
| ippo | 16 | 600 | 6.7 |
| mappo | 1 | 600 | 8.2 |
| mappo | 4 | 600 | 9.0 |
| mappo | 16 | 600 | 130.9 |
| qmix | 1 | 600 | 9.9 |
| qmix | 4 | 600 | 20.9 |
| qmix | 16 | 600 | 18.7 |

## Unilateral-improvement gaps (alternating-BR only)

Mean |gap| over training iterations. → 0 at Nash of the BR dynamics.

| k | dispatcher |gap| | local |gap| | TRPO accept rate |
|---|---|---|---|
| 1 | 0.0000 | 0.0012 | 1.000 |
| 4 | 0.0000 | 0.0009 | 1.000 |
| 16 | 0.0000 | 0.0012 | 1.000 |
