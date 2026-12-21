# Stage 8 results

![Recall and XOR accuracy at three lengths](memory.png)

Each cell shows the mean ± sample standard deviation over three seeds.
Accuracy is in percent. Paired effects are in percentage points, computed within each seed.

## First-bit recall · accuracy

| Comparison | 9 bits | 17 bits | 33 bits |
|---|---:|---:|---:|
| Single · linear | 98.2 ± 1.6 | 87.8 ± 4.4 | 61.7 ± 8.8 |
| Single · nonlinear | 98.7 ± 2.3 | 89.3 ± 5.1 | 62.8 ± 7.3 |
| Disconnected · linear | 99.7 ± 0.5 | 88.3 ± 6.8 | 66.4 ± 8.7 |
| Disconnected · nonlinear | 99.0 ± 1.2 | 88.8 ± 4.8 | 64.6 ± 7.2 |
| Fixed · linear | 99.5 ± 0.5 | 85.9 ± 2.7 | 64.6 ± 8.8 |
| Fixed · nonlinear | 100.0 ± 0.0 | 86.5 ± 3.2 | 62.8 ± 2.5 |
| Adaptive · linear | 99.2 ± 0.8 | 85.2 ± 3.4 | 68.8 ± 4.8 |
| Adaptive · nonlinear | 99.7 ± 0.5 | 85.4 ± 6.0 | 67.2 ± 1.4 |
| LSTM | 100.0 ± 0.0 | 100.0 ± 0.0 | 85.2 ± 25.7 |

## First-bit recall · paired effects

| Comparison | 9 bits | 17 bits | 33 bits |
|---|---:|---:|---:|
| Single nonlinear − linear | 0.5 ± 1.6 | 1.6 ± 1.6 | 1.0 ± 7.1 |
| Disconnected nonlinear − linear | -0.8 ± 0.8 | 0.5 ± 2.4 | -1.8 ± 3.3 |
| Fixed nonlinear − linear | 0.5 ± 0.5 | 0.5 ± 2.0 | -1.8 ± 6.6 |
| Adaptive nonlinear − linear | 0.5 ± 0.9 | 0.3 ± 3.7 | -1.6 ± 3.4 |
| Fixed − Disconnected, linear | -0.3 ± 0.5 | -2.3 ± 8.3 | -1.8 ± 13.3 |
| Fixed − Disconnected, nonlinear | 1.0 ± 1.2 | -2.3 ± 7.5 | -1.8 ± 6.0 |
| Adaptive − Fixed, linear | -0.3 ± 1.2 | -0.8 ± 6.1 | 4.2 ± 12.5 |
| Adaptive − Fixed, nonlinear | -0.3 ± 0.5 | -1.0 ± 9.1 | 4.4 ± 3.3 |

## Endpoint XOR · accuracy

| Comparison | 9 bits | 17 bits | 33 bits |
|---|---:|---:|---:|
| Single · linear | 44.3 ± 7.3 | 51.0 ± 8.4 | 50.0 ± 5.6 |
| Single · nonlinear | 68.2 ± 4.6 | 52.9 ± 10.9 | 50.3 ± 5.2 |
| Disconnected · linear | 44.8 ± 3.3 | 48.2 ± 4.0 | 49.5 ± 2.7 |
| Disconnected · nonlinear | 62.8 ± 7.0 | 56.5 ± 6.8 | 50.8 ± 5.5 |
| Fixed · linear | 47.4 ± 5.9 | 51.6 ± 2.8 | 48.4 ± 1.6 |
| Fixed · nonlinear | 59.4 ± 9.5 | 50.3 ± 6.3 | 49.5 ± 4.4 |
| Adaptive · linear | 56.2 ± 3.4 | 52.3 ± 1.4 | 51.6 ± 1.4 |
| Adaptive · nonlinear | 64.8 ± 5.9 | 52.9 ± 5.2 | 51.6 ± 6.2 |
| LSTM | 99.2 ± 1.4 | 99.2 ± 1.4 | 83.6 ± 27.7 |

## Endpoint XOR · paired effects

| Comparison | 9 bits | 17 bits | 33 bits |
|---|---:|---:|---:|
| Single nonlinear − linear | 24.0 ± 10.0 | 1.8 ± 8.0 | 0.3 ± 7.0 |
| Disconnected nonlinear − linear | 18.0 ± 7.0 | 8.3 ± 3.7 | 1.3 ± 6.3 |
| Fixed nonlinear − linear | 12.0 ± 5.1 | -1.3 ± 3.7 | 1.0 ± 4.3 |
| Adaptive nonlinear − linear | 8.6 ± 3.4 | 0.5 ± 5.7 | 0.0 ± 4.9 |
| Fixed − Disconnected, linear | 2.6 ± 3.0 | 3.4 ± 3.5 | -1.0 ± 2.5 |
| Fixed − Disconnected, nonlinear | -3.4 ± 9.5 | -6.2 ± 5.6 | -1.3 ± 8.9 |
| Adaptive − Fixed, linear | 8.9 ± 3.6 | 0.8 ± 1.6 | 3.1 ± 0.8 |
| Adaptive − Fixed, nonlinear | 5.5 ± 5.5 | 2.6 ± 6.5 | 2.1 ± 9.1 |

[Protocol](../../STAGE8.md) · [Per-seed metrics](stage8.json)
