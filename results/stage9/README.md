# Stage 9 results

![Held-out accuracy by length](learning.png)

Means ± sample SD across three seeds. The last two rows in each table show paired differences in percentage points.

## First-bit recall

| Accuracy (%) | 9 bits | 17 bits | 33 bits |
|---|---:|---:|---:|
| Frozen | 98.4 ± 2.7 | 86.5 ± 3.2 | 57.0 ± 5.5 |
| Hebbian | 54.7 ± 5.1 | 62.8 ± 14.2 | 47.9 ± 2.3 |
| Reward | 76.6 ± 19.2 | 70.8 ± 11.9 | 52.9 ± 4.0 |
| Routed | 70.3 ± 19.0 | 60.9 ± 6.7 | 52.9 ± 5.7 |
| Reward − Frozen | -21.9 ± 16.5 | -15.6 ± 11.8 | -4.2 ± 7.9 |
| Routed − Reward | -6.2 ± 17.7 | -9.9 ± 5.7 | 0.0 ± 6.4 |

## Endpoint XOR

| Accuracy (%) | 9 bits | 17 bits | 33 bits |
|---|---:|---:|---:|
| Frozen | 59.1 ± 7.0 | 54.4 ± 4.3 | 48.4 ± 3.6 |
| Hebbian | 50.3 ± 2.0 | 50.8 ± 2.1 | 47.9 ± 4.7 |
| Reward | 55.7 ± 10.9 | 50.8 ± 4.1 | 54.7 ± 0.8 |
| Routed | 50.8 ± 4.1 | 51.8 ± 2.4 | 53.6 ± 8.4 |
| Reward − Frozen | -3.4 ± 4.8 | -3.6 ± 4.5 | 6.2 ± 3.1 |
| Routed − Reward | -4.9 ± 7.9 | 1.0 ± 5.1 | -1.0 ± 7.7 |

## Learned routing shares

![Routing shares by seed](routes.png)

Each source splits its outgoing routing budget across three destinations. Initial shares were 33.33% each. Synaptic gains apply separately.

| Seed | Source | Brain 0 | Brain 1 | Brain 2 | Brain 3 |
|---|---|---:|---:|---:|---:|
| 17 | Brain 0 | — | 26.46% | 7.95% | 65.59% |
| 17 | Brain 1 | 45.83% | — | 6.24% | 47.94% |
| 17 | Brain 2 | 53.83% | 13.23% | — | 32.94% |
| 17 | Brain 3 | 63.13% | 29.76% | 7.11% | — |
| 29 | Brain 0 | — | 26.10% | 37.60% | 36.30% |
| 29 | Brain 1 | 36.44% | — | 31.52% | 32.04% |
| 29 | Brain 2 | 40.15% | 24.67% | — | 35.18% |
| 29 | Brain 3 | 38.94% | 25.06% | 36.00% | — |
| 43 | Brain 0 | — | 51.95% | 40.46% | 7.59% |
| 43 | Brain 1 | 49.73% | — | 42.90% | 7.37% |
| 43 | Brain 2 | 44.65% | 47.62% | — | 7.73% |
| 43 | Brain 3 | 32.39% | 38.45% | 29.16% | — |

[Protocol](../../STAGE9.md) · [Per-seed metrics](stage9.json)
