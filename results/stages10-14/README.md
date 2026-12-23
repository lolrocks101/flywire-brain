# Recovering short-delay memory in FlyWire reservoirs

Research report · Stages 10–14 · exploratory, three paired seeds

[Full results](tables.md) · [Decoder data](decoder.json) · [Continual learning](continual.json) · [Navigation](navigation.json)

## Summary

Much of the short-delay recall decline after plasticity can be explained by
decoder mismatch. Refitting the decoder and its normalization on the same
examples raised nine-bit Hebbian recall by **42.7 ± 4.6 percentage points**.
A separate single-brain experiment retained 71.6% recall after learning XOR
at 33 bits. The four-brain checkpoint experiment and single-brain experiment
have different training protocols. They cannot be interpreted as a scaling
comparison.

![Matched decoder intervention and target-seeking success](results.png)

## Stage 10 · Decoder intervention

All 12 Stage 9 checkpoints reproduced the recorded held-out accuracies.
For each, we froze the complete network and fitted a fresh decoder on the
original 64 calibration inputs using the original seed and training procedure.
The 64 reward examples were excluded from refitting. Both decoders saw
the same 128 test examples. The unchanged control produced identical scores.
The intervention includes re-estimating feature means and variances, so
the study cannot separate normalization drift from learned-weight mismatch.

| Nine-bit recall | Original | Refit |
|---|---:|---:|
| Frozen | 98.4% | 98.4% |
| Hebbian | 54.7% | 97.4% |
| Reward | 76.6% | 96.9% |
| Routed | 70.3% | 97.9% |

At 33 bits, refitted recall ranged from 57.0% to 62.0%. Weak decoding does
not prove information was destroyed. Other representations may recover more.

## Stage 10 · Sequential learning

One frozen 139,144-cell graph processed Stage 8 sequences with two recovery
steps per symbol. The readout observed only the final voltage at each prefix.
We pooled into 512 groups with zero padding, or combined each four groups
into one for the 128-feature control. Train-only normalization preceded
128 binary hidden units with a sigmoid surrogate derivative. Surrogate
gradients trained the readout synapses, not the underlying FAFB graph.

Each length used 128 training and 128 held-out sequences. Adam trained first
recall then XOR for 100 full-batch steps each at 0.002. The stabilized arm
adjusted firing thresholds toward 35% activity, anchored the shared input
weights to the post-recall snapshot with a squared penalty of 0.002, and
rehearsed rotating batches of 16 prior examples at half weight. This arm
has access to prior labels during XOR training. The design measures the
combined intervention, not the effect of each component.

| Stabilized model after XOR | Measured | Target |
|---|---:|---:|
| 9-bit recall | 99.2% | 99% |
| 17-bit recall | 93.0% | 95% |
| 33-bit recall | 71.6% | 80% |
| 33-bit XOR | 58.6% | 75% |

At 33 bits, the unstabilized 512-feature model lost 3.9 points of recall
during XOR training versus 0.8 points with stabilization. The latter change
had a 4.1-point sample SD. More seeds and individual ablations are needed.

## Stages 11–13 · Target seeking and communication

A point agent moves one cell per step in a bounded, obstacle-free 9×9 grid.
It observes only the signs of horizontal and vertical displacement, encoded
as two binary indicators per axis. Observations use cached full-connectome
responses from reset states. This is an abstract virtual fly with a discrete
sensor and motor loop. It has no body physics, persistent neural dynamics
between movements, or biologically validated sensory mapping.

An actor-critic trained for 12 rounds of 128 episodes, with a 20-step limit.
Reward is the decrease in Manhattan distance minus 0.05 per move, plus 2 on
arrival. The discount is 0.9. Target cells with (x + 2y) divisible by four
appear only in evaluation. Each seed uses 512 sampled evaluation episodes
and greedy actions. Target positions are held out, but sensor states recur.
Path efficiency is shortest distance divided by steps, zero for failures.

- Single uses one full sensory encoding. Team concatenates two independent
  axis-specific encodings. Both and the raw-sign control reached every
  target on shortest paths. The task has a ceiling effect.
- Message lets the horizontal observer send one learned three-valued symbol
  to the vertical actor via a straight-through categorical choice. Success
  was 60.9% (sample SD 36.1). Cycling the sender's input directions at test
  time reduced success to 35.7%. The paired changes varied from zero to
  46.9 percentage points. Communication was useful in some runs.
- Mute X and Mute Y remove one Team input at evaluation. X only and Y only
  train separate controllers. Random samples movements uniformly.

The actor and sender learn from rewards. The biological graphs are fixed.
This is evidence about an engineered communication bottleneck, not a
demonstration of collective intelligence or an advantage over conventional AI.

## Stage 14 · Reproduction and limits

Use the CUDA environment and v783 exports described in [Stage 7](../../STAGE7.md).
Run from the repository root. Recreate [Stage 9](../../STAGE9.md) first
if the local checkpoints are missing. Back up checkpoints before retraining.
The simulation commands replace their local results. The report command
rebuilds tables and the figure from the included JSON without running the GPU.

```powershell
python -m experiments.stage10_decoder
python -m experiments.stage10
python -m experiments.navigation
python -m experiments.stage14
python -m pytest -q
```

This run used the RTX 5060 Laptop GPU and the two Stage 9 input hashes.
All tables use seeds 17, 29 and 43. Standard deviations describe seed
variation, not independent population uncertainty. GPU reductions can vary.
These results are exploratory. Before publication use untouched splits,
more seeds, a graph-randomized control for navigation, and an arena with
partial observability and obstacles. Report negative results alongside
successes.
