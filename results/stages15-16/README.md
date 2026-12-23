# Stages 15 and 16

[Tables and paired comparisons](tables.md) · [GPU runs and commands](metrics.json) · [Lane trials by seed](steering.json)

## Reproduce

From the repository root, install the project dependencies with CUDA PyTorch
and prepare the v783 exports as described in the [main README](../../README.md).
Run the following in order. Only the first command requires CUDA and raw data.
The last two can also be run against the published results.

```powershell
python -m experiments.stage15
python -m experiments.stage16
python -m experiments.stage15_report
python -m pytest -q
```

The RTX 5060 Laptop GPU run used PyTorch 2.11.0+cu128 and CUDA 12.8.
The metrics file includes SHA-256 hashes of the three compressed exports.
The benchmark used real anatomy and synthetic stimuli and labels. It did
not use recorded fly responses. Independent GPU reruns varied on some
random-input trials, so the lane experiment replays the saved commands
from the exact scored pass. Tests verify cue accuracy and replay outcomes.

## Stage 15

The signed fast-current graph contains 139,144 neurons and 3,656,481
nonzero directed edges. As in Stage 7, the simulated current uses
0.1 × (ACH + GLUT − GABA) under the project's transmitter convention.
The degree control shuffles source stubs with their weights and repairs
loops and duplicates, preserving each cell's in-degree, out-degree and
outgoing weight distribution. The uniform control samples distinct
off-diagonal pairs and permutes the weights. Neither control changes
the input and output indices within a seed. The degree control need
not sample all possible simple graphs with equal probability.

Each of five seeds selects 64 training and 64 disjoint test strings of
nine binary cues, stratified by first bit, endpoint XOR and majority.
Steer predicts the last cue. This fourth label is determined by the first
two, so task scores are correlated. The few-example run trains on the
first eight examples, one per stratum. Noise flips each test cue with
probability 0.1 while retaining original labels. Shift selects 64 additional
unseen sequences with few transitions, balanced across the same strata.
Lesion silences 10% of cells outside the selected input and output sets
during clean inference on the graph models only.

The RNN, LSTM, Transformer and recurrent artificial spiking model learn
end to end. The fixed graphs use train-standardized final voltages and
a 64-unit ReLU decoder. All use 100 AdamW updates at 0.003 with four
binary losses. Training examples and updates are matched. Parameter
counts and compute costs differ. The primary comparison uses random
input and output cells and original gain. The intervals use Student's
t with four degrees of freedom on seed means or within-seed differences.
They describe seed variation on a small, overlapping universe of strings.
They are unadjusted for multiple comparisons and may extend beyond 0–100%.

## Stage 16

Root IDs align classification rows to graph indices. From 5,790 left
and 5,361 right photoreceptors we sample 512 per side. Each flash drives
one side at current 100 every third tick. We read final voltages after
six extra ticks from 1,024 of 1,305 descending cells or all 110 motor
cells. The motor population is smaller and has no size-matched control.
Random groups exclude all four annotated pools and are disjoint.
Variable outputs have training standard deviation above 0.000001.
After initial probes showed constant motor outputs, we also tested
three times the recurrent gain. This exploratory change increased
activity but did not recover reliable visual-to-motor decoding.

For each seed, 512 lanes start equally at −4 and +4. Each move samples
a held-out sequence ending on the target side and applies its decoded
command (−1 or +1). The environment uses the target side to select
the observation. The decoder only sees simulated voltages. Each sequence
starts with fresh neural state. Positions update until contact or 12 moves.
The oracle follows the last cue. The random policy assigns a random
command per held-out sequence. Replays reuse 64 observations, so the
five seeds are the units of analysis. A constant policy reaches 50%
by solving only one starting side. Lane success alone cannot establish
sensory discrimination or biological motor control.
