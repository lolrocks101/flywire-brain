# Stage 9 · Persistent plasticity and routing

[Results and learned routes](results/stage9/README.md) · [Implementation](experiments/stage9.py)

## Reproduce

Use the CUDA setup in the main README with the compressed FAFB v783
`connections_princeton.csv.gz` and `consolidated_cell_types.csv.gz` files
under `data/raw/`. From the repository root run

```powershell
python -m experiments.stage9
python -m experiments.stage9_report data/processed/stage9/stage9.json
python -m pytest -q
```

The benchmark accepts `--raw`, `--checkpoints` and `--output`. Each run replaces
its named checkpoints and local metrics. Use a dedicated report directory.
The repository stores per-seed results and figures. Checkpoints remain local
in `checkpoints/stage9/`. To resume from a trusted checkpoint in Python,
use the original seed and files to rebuild the input codes and graph.

```python
from pathlib import Path
from experiments.stage9 import load_graph, make_network, restore, simulate, predict, trials

matrix, hashes = load_graph(Path("data/raw"))
net = make_network(matrix, 17)
memory, readout = restore(Path("checkpoints/stage9/17-Routed.pt"), 17, hashes, "cuda")
x = trials(17)[128:144].cuda()
logits = predict(*readout, simulate(net, memory, x))
```

## What persists

Four 139,144-neuron replicas share the Stage 7 sparse graph. Each uses its
own balanced input code. Every trial resets voltage, spikes, refractory
counters and eligibility traces. The following learned parameters survive
across training batches and checkpoint reloads.

- 4,096 source gains modulate existing internal synapses outgoing from the
  1,024 relay neurons in each brain. Each gain is shared by that neuron's
  outgoing edges. The original graph and signs are preserved.
- 12,288 channel gains connect matching relay indices across the twelve
  directed brain pairs. Each starts at 20 and stays between 10 and 30.
- Routing logits split each source's traffic among the other three brains.
  Softmax normalizes each row before the channel gains apply. Links use the
  previous step's spikes. All brains receive external input.

Internal gain starts at one and stays in [0.5, 1.5] with 1/128 resolution.
The sparse multiply uses integer synapse counts and these binary fractions,
then multiplies by 0.1. The absolute row-sum bound protects float32 accumulation
against order-dependent rounding near spike thresholds. Earlier pilot runs
failed replay with floating-point weights and were discarded.

## Matched training protocol

Use Stage 8's nine-, seventeen- and thirty-three-bit prefixes and seeds 17,
29 and 43. Inputs are synthetic. Real FlyWire data supplies connectivity.
Within each seed, 64 sequences fit three separate standardized 128→64→2
ReLU readouts on the initial network for 150 AdamW steps at 0.003.
Readouts and normalization stay frozen thereafter. Another 64 sequences
drive plasticity in four shuffled batches of 16. Every example uses a fresh
set of dynamic states. Only the final checkpoint is evaluated on 128 held-out
examples with updates disabled. Targets are first-bit recall and endpoint XOR.

The reward per example is twice the fraction correct across the six outputs
minus one. It scales eligibility before averaging across a batch. Internal
eligibility is the presynaptic spike count divided by 33. Inter-brain
eligibility averages +1 for a destination spike on delivery and −1 for
silence over source spikes, or zero without a source spike. External stimuli
can contribute to coincidences. These are engineering rules.

| Condition | Update after each adaptation batch |
|---|---|
| Frozen | Initial gains and uniform routes. Equivalent at evaluation to resetting all learned gains and routes. |
| Hebbian | Use constant modulation +1. Add 0.15 times usage to internal gains and 3 times coincidence credit to link gains. |
| Reward | Same updates weighted by signed reward. |
| Routed | Also add 8 times each route's mean channel credit relative to its source's routing-weighted mean to the logit, clipped to [−3, 3]. |

Routed versus Reward includes downstream changes to future eligibility.
Stage 8 used a ring and a different fitting split, so comparisons should
stay within Stage 9. The fixed readout tests whether learning helps without
decoder retraining. A changed representation can hurt that decoder even
when it still contains useful information.

Saved probes compare logits before and after reload on 16 calibration examples.
The benchmark checks all gain and readout weights exactly and rejects
nonfinite test logits. The JSON includes mean absolute gain changes,
the route matrices and maximum probe error. Three seeds give descriptive
comparisons only. No biological learning mechanism is inferred.
