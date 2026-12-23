# Stages 21–24 · Continuous foraging

![Dense-map and communication benchmarks](summary.png)

[Tables](tables.md) · [Solo results](continual.json) · [Pair results](pairs.json) · [Input hashes and graph counts](graph.json) · [GPU measurements](profile.json)

## Findings

PPO reached 92.5% dense food collection. The degree-preserving control
reached 85.6% and FlyWire reached 79.2%. The FlyWire agent had 66.5%
success on dense maps before adapting. It found food in 74.1% of
initially hidden trials after adaptation, with 60.8% overall survival.
Removing odor at inference reduced collection to 0.3%. Removing vision
reduced it to 53.8%. These interventions measure dependence on learned
inputs, not the potential of agents trained from scratch with one sense.

Sparse-map performance rose from 72.6% initially to 76.9% after the
distribution change and 78.5% after replay. There was no average loss
to reverse. After disabling about 10% of internal cells, collection fell
to 49.5%. Training on 768 more episodes raised this to 67.4%. An
exploratory extension with a lower learning rate reached 76.9% after
3,072 additional episodes in total. The original 85% recovery target
was missed. The primary comparisons use three training seeds and the
same evaluation worlds. Treat differences as descriptive.

![Individual seeds and mean collection rates during recovery](recovery.png)

Pairs with a learned binary channel collected both items in 62.0% of
trials, versus 62.2% muted and 62.5% shuffled. Competition reached
62.8%. Collection by agent was similar overall. These tests provide no
clear evidence of useful communication or stable specialization.

## Methods and limitations

1. The Stage 21 build uses 139,144 FlyWire v783 cells and 3,656,481 signed
   edges. Each of 18 channels recruits up to 128 cells from the appropriate
   side of the annotated photoreceptor or olfactory population. Isolated
   probes calibrate first-response depths and incoming gains. Only adjacent
   layers leading to motor cells are retained. Across seeds this selects
   2,861–3,233 downstream FlyWire cells plus the 2,304 sensory cells.
   The rewired graph uses the Stage 15 directed degree control before
   calibration. No response cache is used. One decision advances a wave
   through the layers, retaining 65% of residual voltage between decisions.
   Positive threshold crossings reset the cell. This is a discrete,
   feedforward approximation with state, not recurrent whole-brain physics.
   Reward gates decaying pre/post coactivity on existing motor afferents
   with gains bounded to 75–125% of calibration. Frozen disables this rule
   while retaining controller learning. Changed edges are counted after
   the first 768 damage-training episodes.
2. On a 9 × 9 grid, five rays cover the front half-field out to three
   cells. Obstacles occlude food and predators. Three antenna samples
   compare nearest-source distance locally in an idealized radial odor
   field that passes through walls. This handcrafted sensor is stronger
   than a noisy physical plume. Food begins hidden if no ray sees either
   source. The moving rock takes random steps. A predator advances toward
   a live fly every fourth decision. Forward and 45-degree turns are the
   three actions. Contact consumes food. Reward uses distance progress,
   a step cost, collision and capture penalties, and a food bonus.
   Collection counts at least one item even if the fly is later caught.
   Profiling uses a fresh single FlyWire agent, including perception,
   movement and periodic world creation, excluding training. NVML readings
   include whole-device draw. Peak memory measures PyTorch allocations.
3. Each phase has 12 batches of 64 parallel 20-decision worlds. Training
   neural state carries across batches, including the abrupt shift from
   four to ten obstacles. Separate evaluation starts from rest on 192
   fresh world draws per setting using fixed evaluation seeds. The layout
   distribution can repeat. Replay rehearses stored action distributions
   for three sparse batches. The motor policy uses actor-critic updates.
   PPO uses three clipped epochs. GRU, PPO and surrogate-gradient SNN
   receive the same raw sensory channels. Episode budgets match, compute
   and parameter counts differ. Damage remains active during recovery.
4. Two independently initialized policies and circuits learn in 24 batches
   alternating map densities. Flies share two finite resources. Ties are
   randomized. Team agents share mean reward and receive a partner's
   previous binary message. Muting and cross-world shuffling are inference
   interventions on the same policies. Competitive agents receive individual
   rewards without messages. Both-item success counts either agent taking
   both resources. It does not require division of labor.

## Reproduce

Use the repository dependencies and the original v783 exports in
`data/raw`. Run from the repository root with CUDA and NVIDIA NVML.
The first command rebuilds the six derived sparse arrays from raw exports.
The other GPU experiments can use the committed arrays directly.
The final report and tests run on CPU without raw exports.

```powershell
python -m experiments.stage21
python -m experiments.stage22
python -m experiments.stage23
python -m experiments.stage24
python -m experiments.stage24_report
python -m pytest -q
```
