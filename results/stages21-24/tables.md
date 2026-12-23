# Stages 21–24 results

Three-seed means (%) for the solo task.

| Agent | Sparse | Dense transfer | Dense trained | Initially hidden | Survived | Sparse before replay | Sparse after replay |
|---|---:|---:|---:|---:|---:|---:|---:|
| FlyWire | 72.6 | 66.5 | 79.2 | 74.1 | 60.8 | 76.9 | 78.5 |
| Rewired | 77.4 | 70.7 | 85.6 | 81.8 | 64.4 | 84.2 | 83.7 |
| Frozen | 70.5 | 62.0 | 79.3 | 73.9 | 60.4 | 79.3 | 75.2 |
| No replay | 72.6 | 66.5 | 79.2 | 74.1 | 60.8 | 76.9 | 76.9 |
| GRU | 43.9 | 27.1 | 75.3 | 69.1 | 56.1 | 74.1 | 74.1 |
| PPO | 87.3 | 87.7 | 92.5 | 91.0 | 75.0 | 88.2 | 88.2 |
| SNN | 36.1 | 25.3 | 71.5 | 65.1 | 56.9 | 72.6 | 72.6 |

## FlyWire damage and recovery

| Seed | Before | Damage | +768 episodes | +3,072 episodes | Changed edges |
|---|---:|---:|---:|---:|---:|
| 101 | 77.1 | 11.5 | 53.1 | 76.6 | 1522 |
| 113 | 80.7 | 67.2 | 75.0 | 82.3 | 1260 |
| 127 | 77.6 | 69.8 | 74.0 | 71.9 | 1242 |
| Mean | 78.5 | 49.5 | 67.4 | 76.9 | — |

## Pair outcomes

| Condition | Both items (%) | Survival (%) | Items per fly A / B |
|---|---:|---:|---:|
| team | 62.0 | 67.6 | 0.78 / 0.74 |
| muted | 62.2 | 67.5 | 0.78 / 0.74 |
| shuffle | 62.5 | 67.7 | 0.78 / 0.74 |
| compete | 62.8 | 68.6 | 0.77 / 0.78 |

## Single-agent GPU profile

- decisions_per_second mean 615.72
- ms mean 1.65
- millijoules mean 41.24
- mean_watts mean 24.59
- peak_mib mean 9.38

Dense collection with both senses, odor only, vision only and neither (%)

79.2 / 53.8 / 0.3 / 0.0
