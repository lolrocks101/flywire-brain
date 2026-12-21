# Stage 7 results

Tested on NVIDIA GeForce RTX 5060 Laptop GPU with PyTorch 2.11.0+cu128.

![Accuracy, time and estimated energy](stage7.png)

## Held-out accuracy

Values are percentages, mean ± sample SD across three seeds. The first three columns use 64 clean training examples. The remaining columns average the three tasks within each seed. Chance is 50%.

| Model | Recall | XOR | Majority | Clean | 8 examples | Input noise | Feature loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| FlyWire | 94.8 ± 1.8 | 44.8 ± 2.4 | 88.5 ± 5.9 | 76.0 ± 2.4 | 73.1 ± 3.8 | 72.0 ± 1.8 | 74.0 ± 5.4 |
| FlyWire-100 | 83.9 ± 11.7 | 48.4 ± 5.4 | 66.1 ± 6.3 | 66.1 ± 7.6 | 54.5 ± 9.0 | 67.5 ± 4.2 | 64.4 ± 1.1 |
| Rewired | 55.7 ± 6.3 | 46.4 ± 3.3 | 97.9 ± 2.4 | 66.7 ± 2.6 | 66.0 ± 4.0 | 61.8 ± 0.8 | 67.7 ± 5.0 |
| ESN | 85.4 ± 4.5 | 46.9 ± 7.2 | 85.9 ± 6.2 | 72.7 ± 5.7 | 53.0 ± 1.8 | 66.3 ± 6.8 | 68.6 ± 1.8 |
| MLP | 100.0 ± 0.0 | 97.4 ± 1.8 | 96.4 ± 3.6 | 97.9 ± 1.0 | 75.2 ± 5.2 | 83.7 ± 1.7 | 97.9 ± 1.0 |
| LSTM | 97.9 ± 3.6 | 83.9 ± 8.0 | 87.5 ± 7.2 | 89.8 ± 2.2 | 74.1 ± 0.3 | 80.0 ± 2.6 | 89.1 ± 2.3 |
| Transformer | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 78.1 ± 3.2 | 84.5 ± 1.1 | 99.7 ± 0.3 |

## Paired differences

Clean macro accuracy minus single FlyWire on the same seed, in percentage points. Positive values favor the listed model. These are descriptive comparisons with overlapping test sets across seeds.

| Model | Seed 17 | Seed 29 | Seed 43 | Mean ± SD |
|---|---:|---:|---:|---:|
| FlyWire-100 | -16.7 | -8.3 | -4.7 | -9.9 ± 6.1 |
| Rewired | -11.5 | -4.7 | -12.0 | -9.4 ± 4.1 |
| ESN | +3.1 | -6.8 | -6.2 | -3.3 ± 5.6 |
| MLP | +22.4 | +22.9 | +20.3 | 21.9 ± 1.4 |
| LSTM | +16.7 | +14.1 | +10.4 | 13.7 ± 3.1 |
| Transformer | +24.5 | +26.0 | +21.4 | 24.0 ± 2.4 |

## Inference cost

Means across seeds for a batch of 64, divided by 64 for time and energy. Peak memory is PyTorch allocation during inference, including resident tensors. Energy estimates include background GPU draw.

| Model | Trainable parameters | ms / sequence | mJ / sequence | Peak MiB |
|---|---:|---:|---:|---:|
| FlyWire | 387 | 2.189 | 174.4 | 369.3 |
| FlyWire-100 | 387 | 224.1 | 1.794e+04 | 551.1 |
| Rewired | 387 | 2.19 | 175.3 | 369.3 |
| ESN | 387 | 0.009101 | 0.2712 | 17.65 |
| MLP | 18,179 | 0.00168 | 0.04879 | 17.66 |
| LSTM | 67,459 | 0.004284 | 0.1822 | 33.67 |
| Transformer | 134,275 | 0.005032 | 0.2038 | 21.06 |

[Protocol and limitations](../../STAGE7.md) · [Raw metrics](stage7.json) · [Vector figure](stage7.svg)
