# Stages 18–20 · Embodied foraging

[Scores and uncertainty](tables.md) · [Graph provenance](graph.json) · [Primary runs](metrics.json) · [Controls](controls.json) · [Recovery](recovery.json)

## Watch or reproduce

Install the [repository dependencies](../../README.md). The saved weights
and binary spike dictionary allow CPU playback without raw exports.

```powershell
python -m experiments.forage_view --seed 101
python -m experiments.forage_view --train
```

The second command trains a fresh controller on CUDA and displays one
dense-map rollout after each update. Neither viewer overwrites the
published weights. In the viewer, the star is food, blue squares are
obstacles and the arrow indicates heading.

For a complete rerun, prepare the v783 data and CUDA environment as in
Stage 17. Run these commands in order from the repository root. The
benchmark scripts replace the corresponding saved results.

```powershell
python -m experiments.stage18
python -m experiments.stage20
python -m experiments.stage19_local
python -m experiments.stage19_recovery
python -m experiments.stage20_report
python -m experiments.forage_view --preview
python -m pytest -q
```

The published run used an NVIDIA GeForce RTX 5060 Laptop GPU and
PyTorch 2.11.0+cu128. Graph construction and calibration use CPU SciPy.
Spiking responses, training and batched evaluations use CUDA. Independent
GPU runs may vary. Only derived arrays and model weights are stored here.

## Stage 18 · Arena and vision

A fly starts on a free cell facing one of eight directions on a 9 × 9
grid. The fly can turn 45 degrees, advance one cell, or stop. It must
stop on food to collect it. Collisions block movement. Diagonal moves
check the destination cell. An episode ends on collection, depletion
of 26 energy units or 24 decisions. Each decision costs one unit, plus
0.25 for a forward attempt. Eating replenishes 12 units at termination.
This is single-target navigation with a visible bearing, even through
obstacles. It does not test exploration for hidden food.

A visual symbol combines the relative bearing octant and a blocked
forward ray, with one extra symbol for food contact. Five binary flashes
encode each symbol using the two photoreceptor pools from Stage 17.
Each flash stimulates one side. For each prefix, the calibrated graph
supplies 110 motor spikes at their propagation delays. Concatenation
gives 550 features. All 17 symbols produced distinct responses for
every clean and damaged dictionary. The agent gets no cell coordinates,
map, distance or ideal action. The photoreceptor encoding is engineered
and has no measured retinal geometry.

The simulator caches reset-on-observation responses. The FlyWire and
rewired controllers carry a motor trace across decisions within each
episode (current centered response divided by four plus 0.2 times the
previous trace). The full graph's membrane state resets between symbols.
The rewired control preserves directed degrees and outgoing weights
before independent calibration. Both use the same anatomical populations.

## Stage 19 · Learning

Reward is reduction in Euclidean distance plus 0.25 per octant of
heading improvement on turns, plus six for food, minus one per collision
and 0.08 per unit of energy spent. Turning away incurs the opposite
heading reward. Training uses discounted returns (0.94). The reward
contains privileged distance information during training. Evaluation
actions use sensory observations alone.

The primary policy learns a 64-unit tanh motor decoder, four action
logits and a value estimate with an advantage actor-critic update.
Weights persist across episodes. The Local variant instead updates
direct motor-to-action synapses with the product of presynaptic trace,
chosen action minus action probability, and subsequent discounted
return minus a moving baseline. It uses no backpropagation. Neither
method modifies anatomical synapses inside the graph.

The recovery experiment reloads each primary policy, resets Adam,
and keeps 10% of the reached non-input, non-motor cells silent.
The clean calibration and centering stay fixed. Only policy weights
adapt, on additional training episodes with fresh random draws.
The zero-update score matches the original damage evaluation.
Recovery was added after observing poor lesion performance. The extra
training budget is separate from the primary comparison, with no
equal-duration undamaged continuation to isolate the effect of damage.

## Stage 20 · Comparisons and limits

Each model uses the same five seeds, 40 batches of 128 episodes and
paired initial worlds. Six obstacles occupy a subset of 16 isolated
sites. A deterministic bitmask partition reserves about one fifth
of possible layouts for testing. Dense testing uses ten obstacles.
Each evaluation uses 512 sampled episodes per seed per setting, with
repeated layouts possible. Test actions are greedy, with no learning.

The GRU and surrogate-gradient spiking network use the same actor-critic
loss on the five raw flashes. PPO uses four clipped policy epochs per
batch. DQN uses an eight-batch replay buffer, 12 minibatches per update
and a target network. One-hot uses the same motor head and trace with
17 scaled orthogonal vectors padded to 550 features. These comparisons
match episode budgets, not trainable parameters, action counts, compute
or hyperparameter search. The conventional methods are compact baselines.

Collection is the fraction of episodes ending in successful feeding.
No collision includes unsuccessful but stationary agents, so the table
also reports collision-free collection. AUC uses trapezoidal integration
over five scheduled evaluations divided by the training budget. Intervals
describe seed variation, use four degrees of freedom, are unadjusted for
multiple comparisons and can extend outside 0–100%. The small sample
and synthetic task limit claims about general learning efficiency.
