# Stage 8 · Longer memory and adaptive links

[Results](results/stage8/README.md) · [Per-seed data](results/stage8/stage8.json)

## Reproduce

Use the CUDA setup in the [README](README.md) with the FAFB v783 exports
`connections_princeton.csv.gz` and `consolidated_cell_types.csv.gz` in
`data/raw/`. Run from the repository root.

```powershell
python -m experiments.stage8 --output data/processed/stage8/stage8.json
python -m experiments.stage8_report data/processed/stage8/stage8.json
python -m pytest -q
```

The benchmark accepts `--raw PATH` and saves results after each seed.
The report requires all 81 configurations and writes a README and memory.png
next to the JSON. Use a dedicated directory. CI tests the implementation with
small synthetic graphs. The published run used PyTorch 2.11.0+cu128 on an
RTX 5060 Laptop GPU. The JSON records input hashes. CUDA operations can
vary slightly between runs.

## Tasks and controls

Seeds 17, 29 and 43 each generate 256 synthetic binary strings with unique
nine-bit prefixes. Half are held out. Within each split, every combination
of bits 1, 9, 17 and 33 occurs equally often. Both targets are balanced.
At lengths 9, 17 and 33, predict the first bit and whether it differs from
the current last bit. The same trials and splits are used for every variant.
Lengths share prefixes. The memory test measures retention during ongoing
stimulation over 27, 51 and 99 simulation steps. It does not measure lasting
memory across trials.

Stage 8 reuses the [Stage 7](STAGE7.md) fast signed graph, 139,144 neurons per
replica, balanced input coding, three steps per bit and 128 pooled voltages.
Each snapshot uses only the state at that prefix. Four replicas share graph
weights, have separate states and receive the same bit via different fixed
codes. Four nodes let a signal traverse the ring several times before the
first measurement. This differs from Stage 7's 100-node scale experiment.
The disconnected control uses the same replicas with no inter-brain edges.

## Adaptation and readouts

Each ring connects matching relay channels to the next brain with a one-step
delay. Fixed gains are 20. Adaptive gains start at 20 for each example.
For each link, let s denote the previous source spike and r the current
destination spike (both binary). After each step the new gain is
`clip(g + 0.05 * (20 - g) + s * (4 * r - 2), 10, 30)`.
This local plasticity rule reinforces coincident activity and depresses
unanswered spikes. External input can also drive coincidence. No labels
control the links. Gains reset between examples and never cross batch lanes.
The JSON repeats per-seed diagnostics for both heads and all lengths.
Gain changes refer to the end of the 33-bit run. Feature differences average
all three snapshots against the matched fixed ring.

For each length and mode, a linear classifier and a 64-unit ReLU hidden
layer classifier train separately on the same frozen features, standardized
using training rows only. A 128-unit LSTM trains end to end on the raw prefix.
Each fit uses 150 full-batch AdamW steps at 0.003 and two binary logits.
The training set and targets differ from Stage 7. Compare readouts within
Stage 8. The LSTM has more trainable parameters and acts as a reference.

## Limits

At 33 bits the paired adaptive-minus-fixed recall difference with a linear
readout was +4.2 percentage points with a sample SD of 12.5 points. With
nonlinear readouts it was +4.4 points with a sample SD of 3.3. The LSTM
also varied substantially (85.2% recall, SD 25.7 points). Three seeds
are insufficient to establish a reliable advantage. The inter-brain
wiring and plasticity rule are engineered assumptions.
