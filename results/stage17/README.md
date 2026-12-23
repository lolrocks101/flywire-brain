# Stage 17 · Visual input to motor spikes

[Per-seed results](tables.md) · [Saved commands, graph counts and input hashes](metrics.json)

## Reproduce

Use the [repository setup](../../README.md) and the same compressed FlyWire
FAFB v783 exports as Stage 15. Run from the repository root.

```powershell
python -m experiments.stage17
python -m experiments.stage17_report
python -m pytest -q
```

The benchmark requires CUDA. The report and tests work from the committed
data on CPU. The recorded run used an RTX 5060 Laptop GPU, CUDA 12.8 and
PyTorch 2.11.0+cu128. Small differences in GPU sparse summation can change
threshold crossings, especially in the recurrent scaling control.

## What changed

Stage 16 used a single voltage snapshot after the last flash. On the
original graph the visual-to-motor snapshot was constant. We used two
isolated probes, one per side, to find the first positive response of
each cell up to eight steps away. Calibration uses no task labels.
Each wave transmits a spike for a side when its signed drive reaches
80% of that cell's peak across the probes. Each cell joins one wave.
The calibration found paths to 109 of 110 motor cells in three to six
hops for each seed.

- **Original** uses the full graph and Stage 16 final voltages.
- **Timing** samples spikes with the full graph at each cell's measured
  delay after the last flash. Unreached cells contribute zero.
- **Routing** adds a mask that keeps only existing edges from one wave
  to the next. Signs and relative incoming weights are preserved.
- **Scaling** uses aligned spikes and rescales incoming currents on the
  full graph. A peak probe from rest produces 1.25 times threshold
  before reset, accounting for the original 0.1 gain and 0.05 integration step.
- **Combined** applies timing, routing and scaling together. It is a
  feedforward subgraph of the original signed network. The upstream
  graph and the earlier experiments remain unchanged.

Each trial drives 512 of 1,024 sampled photoreceptors every three ticks
for nine flashes, carrying membrane state across flashes. The output is
either the 110 annotated motor neurons or 1,024 descending neurons,
decoded separately. The motor experiment does not require paths to pass
through descending cells. No cue is supplied directly to the decoder.

All conditions use the same standardized ridge classifier (penalty 1)
trained on 64 clean examples to predict the final side. This isolates the
effect of propagation and readout timing within Stage 17. Stage 16 used
a multitask neural decoder, so compare against the rerun Original row here.
Test sequences are disjoint from training within each seed, but reuse the
Stage 15 splits. Noise flips 10% of cues in expectation while retaining
the original target, including when the final flash flips. Shift uses
64 unseen sequences with fewer transitions.

## Controls and limitations

Dropout independently removes 20% of stimulated cells in expectation on
each flash. Lesion silences 10% of reached internal cells, excluding input
and readout sets. Refit retrains the decoder with the same damage and
original training examples. Recalibrated also excludes the known disabled
cells during route selection. Both recovery experiments are exploratory
responses to a failure on seed 139. Cut removes all visual drive. Relay cut
silences the first wave after the photoreceptors. Stress tests use the
clean held-out sequence set.

[Lane replay](../../experiments/stage16.py) uses the exact saved commands.
The simulator samples an observation ending on the side toward the target,
moves one step in the predicted direction and stops on contact or after
12 steps. Each seed reuses 64 test commands for 512 balanced starts.
A constant command succeeds from one side, scoring 50%. These trials
measure decoding of artificial left/right flashes on real anatomy.
The gain calibration, masks and delays are engineered. No recorded motor
activity, muscle model or natural fly behavior was used for validation.
