# FlyWire Artificial Brain Project

This research project builds a sparse spiking network from the FlyWire
*Drosophila melanogaster* connectome. Stage 1 prepares the graph and Stage 2
checks the leaky integrate-and-fire neuron model. Synapse models, multi-brain
experiments and learning benchmarks live in `brain/`, `connectome/` and
`experiments/`. The single-brain training dispatcher is still a scaffold.

## Stages 25–33 · Flying a simulated robot

The robot uses a recurrent rate model of 139,144 FlyWire cells, a spatial
map and a reward-trained controller. Across three seeds it collected food
in **84.9%** of held-out 3D worlds. Degree-preserving rewiring reached
**74.5%** and a conventional echo-state network reached **90.4%**.
FlyWire used about five times the GPU board energy per decision of the
echo-state network. Removing the map reduced FlyWire collection to 43.5%.

![Food collection across five conditions and measured GPU energy per decision](results/stages25-33/summary.png)

Silencing 384 selected sensory relays reduced collection to **61.5%**.
After 512 additional training episodes with those relays disabled, the
robot reached **76.0%**. An intact controller with equal practice reached
**88.5%**. These results show partial recovery in simulation.

Run `python -m experiments.flight_robot` with the raw v783 exports and
CUDA to watch the saved pilot. [Protocol and reproduction](results/stages25-33/README.md)
· [Scores](results/stages25-33/tables.md) · [Per-seed data](results/stages25-33/metrics.json)

## Stages 21–24 · Continuous foraging and cooperation

The fly now uses short-range vision and local odor gradients to find two
food sources while avoiding a predator and a moving obstacle. The simulator
keeps membrane state between decisions and adjusts synapses leading to
motor neurons. It runs a calibrated subset of the FlyWire graph with
2,861–3,233 downstream cells plus 2,304 receptors. A single fly averaged
**616 decisions per second** on an RTX 5060 Laptop GPU.

Across three seeds, FlyWire collected at least one item in **79.2%** of
dense-map trials after training. PPO reached **92.5%** and the rewired
control reached **85.6%**. With odor disabled at evaluation, FlyWire fell
to **0.3%**. In paired trials, learned messages gave no clear advantage
over muting or shuffling the messages.

![Dense-map collection rates, sensory controls and the percentage of pairs collecting both items](results/stages21-24/summary.png)

On sparse maps, silencing about 10% of internal cells reduced collection
from **78.5%** to **49.5%**. With the same cells silenced, 3,072 additional
training episodes brought it back to **76.9%**. The thin lines show how
much the damage affected each seed.

![Recovery after damage across three seeds and two retraining checkpoints](results/stages21-24/recovery.png)

[Protocol and reproduction](results/stages21-24/README.md) · [Benchmark tables](results/stages21-24/tables.md)

## Stages 18–20 · Learning to forage

The virtual fly turns, moves and stops to collect food in a 2D arena.
Its visual input encodes food bearing, contact and an obstacle directly
ahead. A learned controller uses activity from 110 motor neurons.
Run `python -m experiments.forage_view` to watch a saved policy on CPU
or add `--train` to watch learning on CUDA.

![A foraging agent with a teal trail, blue obstacles and orange food, alongside motor spikes and episode returns](results/stages18-20/arena.png)

After 5,120 training episodes, FlyWire collected food in **93.4%** of
held-out trials without a collision and **93.1%** on denser maps.
The GRU reached **95.5%** on held-out trials. FlyWire learned earlier,
but its average success over the learning curve was almost identical to
degree-preserving rewiring (71.9% versus 71.5%). Five seeds give no clear
evidence of a learning advantage from the biological wiring.

![Food collection through training and individual seed results for eight policies](results/stages18-20/learning.png)

Silencing 10% of internal cells dropped mean collection to **36.2%**.
With that damage still present, the controller reached **100%** after
2,560 additional training episodes. This recovery required retraining.

![Mean and individual recovery curves with a fixed lesion](results/stages18-20/recovery.png)

The real FlyWire graph supplies cached responses to 17 artificial visual
symbols. A motor trace persists between decisions. Learning changes the
controller weights while the anatomical graph stays fixed.

[Protocol and reproduction](results/stages18-20/README.md) · [Scores and paired intervals](results/stages18-20/tables.md)

## Stage 17 · From photoreceptors to motor spikes

The original motor readout scored **50%** on left/right cues. Across five
seeds, the Stage 17 decoder correctly classified **320 of 320** clean
held-out trials and reached the target in every simulated lane replay.
It samples spikes at each neuron's estimated delay, rescales incoming
currents and uses a feedforward subset of existing FlyWire connections.
On average, 99.2 of the 110 motor cells varied across clean test trials.

![Motor cue accuracy and lane success for the original graph, timing, routing, scaling, combined method and stress tests](results/stage17/motor.png)

With 20% photoreceptor dropout, cue accuracy fell to **92.8%**. Silencing
10% of internal cells reduced it to **90.0%**, including one seed at chance.
Refitting the decoder on the same training examples restored **100%** with
the damage still present. Cutting either visual input or the first relay
returned performance to chance.

These are artificial flashes on real anatomy. The benchmark uses a learned
turn command and a one-dimensional simulator. It does not establish how
a living fly steers.

[Method and reproduction](results/stage17/README.md) · [Motor and descending results by seed](results/stage17/tables.md)

## Stages 15–16 · What does the wiring contribute?

On the real FlyWire v783 graph, the network recalled the first flash in a
nine-flash sequence **95.0%** of the time, versus **63.8%** after rewiring
while preserving each neuron's incoming and outgoing edge counts. The
rewired network read the last flash more accurately. Across four tasks
the original graph averaged **77.3%** versus **75.5%** for rewiring
(paired difference +1.8 ± 2.4 percentage points, 95% interval).
The Transformer reached **99.7%**. These tests show a recall benefit over
rewiring and no overall advantage over the conventional models.

![Task accuracy on balanced nine-flash sequences with random graph inputs and outputs at the original gain](results/stages15-16/accuracy.png)

**Steering a virtual fly.** With photoreceptor input, a decoder reading
1,024 randomly selected neurons reached the target in **98.6%** of trials.
Reading 1,024 descending neurons instead reduced success to **43.9%**.
None of the 110 motor neurons showed varying final voltages at the original
gain. A constant turn still succeeds from half the starting positions.
This is a one-dimensional simulation with engineered cues and commands.

![Lane success across input and output choices at two gains, with 95% intervals over five seeds](results/stages15-16/steering.png)

[Protocol and limitations](results/stages15-16/README.md) · [Per-task scores, robustness and paired differences](results/stages15-16/tables.md)

## Stages 10–14 · Memory, navigation and cooperation

Refitting the decoder on the same 64 calibration examples recovered most
of the short-delay recall lost after plasticity. At 33 bits the stabilized
single-brain readout retained 71.6% recall after XOR training. In a simple
2D arena, a raw-direction controller matched the best FlyWire controllers.

![Nine-bit recall recovered after refitting. The single, team and raw-sign controllers each reached every test target.](results/stages10-14/results.png)

[Research report and reproduction](results/stages10-14/README.md) · [All benchmark tables](results/stages10-14/tables.md)

## Stage 9 · Persistent learning and routing

Four FlyWire brains now retain synaptic changes across trials. We tested
frozen connections, Hebbian updates, reward-modulated updates and reward
updates with learned routing. Each model used the same frozen readouts.
All 12 checkpoints reproduced their probe predictions exactly after reload.

![Held-out recall and XOR by length. The frozen model led on recall at every length.](results/stage9/learning.png)

At 33 bits, reward modulation raised mean XOR accuracy from 48.4% frozen
to 54.7%, but recall fell from 57.0% to 52.9%. Learning routes produced
no consistent advantage over reward modulation alone across three seeds.

![Learned shares of outgoing traffic from each source brain to the other three destinations. The preferred routes varied across seeds.](results/stage9/routes.png)

[Accuracy tables and routing weights](results/stage9/README.md) · [Stage 9 protocol and checkpoint loading](STAGE9.md)

## Stage 8 · Longer memory and adaptive communication

How long can a network remember the first bit while new bits keep arriving?
We tested three sequence lengths on the real FlyWire graph, comparing one
brain with four disconnected brains, a fixed ring, and a ring whose links
adapt to spikes within each trial.

![First-bit recall and endpoint XOR accuracy at 9, 17 and 33 bits. Recall declined with length across all FlyWire variants.](results/stage8/memory.png)

At nine bits, a nonlinear readout raised single-brain XOR accuracy from
44.3% to 68.2%. At 33 bits, all FlyWire models were near chance on XOR.
The adaptive ring with a linear readout averaged 68.8% recall at 33 bits
versus 64.6% for the fixed ring and 85.2% for the LSTM. The adaptive gain
varied widely across three seeds, so the result is preliminary.

[Accuracy tables and paired comparisons](results/stage8/README.md) · [Stage 8 protocol](STAGE8.md)

## Stage 7 · FlyWire vs conventional AI

Seven models classified the same synthetic binary sequences. Across delayed
recall, XOR and majority voting, the Transformer averaged 100% accuracy,
single-brain FlyWire 76.0% and the 100-brain ring 66.1%.

![Mean accuracy across three seeds. Single FlyWire outperformed the rewired control and echo state network but trailed the LSTM, MLP and Transformer.](results/stage7/accuracy.png)

### Accuracy by task and GPU cost

FlyWire's largest advantage over the rewired control was delayed recall
(94.8% vs 55.7%). On majority voting, the rewired control led (97.9% vs
88.5%). Both averaged below 50% on XOR.

![Task accuracy, inference time and estimated energy per sequence for seven models on an RTX 5060 Laptop GPU. The MLP was fastest and used the least energy.](results/stage7/stage7.png)

Time and estimated whole-GPU energy use logarithmic scales. The 100-brain
ring processes one sequence at a time. The other models process a batch in
parallel.

[Results and accessible data tables](results/stage7/README.md) · [Benchmark protocol](STAGE7.md) · [Full-size figure](results/stage7/stage7.svg)

## Quick start

Use Python 3.11 from the repository root. In PowerShell run

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python main.py status
python main.py stage2
python -m pytest -q
```

For the original RTX 5060 Laptop configuration (8 GB VRAM, Windows 11),
replace the CPU wheel index with `https://download.pytorch.org/whl/cu128`
before installing requirements. Run `python environment_check.py` to check
the environment. Run `python test_stage2.py` for the 139,255-neuron CPU
benchmark and optional CUDA benchmark.

## Prepare real data

Download these four matching FAFB v783 exports from [FlyWire Codex](https://codex.flywire.ai)
and keep them compressed in `data/raw/`. The raw data is excluded from Git.

- `classification.csv.gz`
- `connections_princeton.csv.gz`
- `consolidated_cell_types.csv.gz`
- `neurons.csv.gz`

```powershell
python main.py check-data
python main.py stage1
```

Both commands accept `--data-dir PATH` to use an existing download directory.
The check reads headers and first records only. Stage 1 reads all four tables
and writes or replaces `data/processed/connectome_graph.pt` and
`data/processed/neuron_metadata.parquet`. The graph contains compact neuron
indices, original IDs, raw counts and signed weights. See
`connectome/preprocessing.py` for transmitter assumptions.

## Tests and experiments

GitHub Actions compiles tracked Python sources and runs the CPU suite in
`tests/` on pushes to main and pull requests. The suite uses synthetic tables
and checks graph and metadata alignment, input handling, neuron firing and
synaptic dynamics. No downloads or GPU are needed after dependency installation.

Run `python main.py prepare-tests` from the repository root before the standalone
tests. It accepts the same `--data-dir PATH` option and copies the compressed
connections and cell-type files to the ignored `data/flywire_test/` directory
with their legacy `.download` names. It refuses to overwrite different files.
Check the loader with `python -m connectome.test_flywire_loader`.

The historical `connectome/test_stage*.py` files are standalone experiments
with their own setup, often requiring real data or CUDA. Run individual modules
from the repository root, e.g. `python -m connectome.test_synapse`.
The scaffold and stage generators are unnecessary for a fresh checkout.

Run `python -m connectome.test_stage6k_multi_sequence_temporal_computation`
after preparing the inputs to check temporal discrimination on 100 CPU brains.
Stage 6K now allows two recovery steps between pulses (onsets at steps 1, 4,
and 7 with the default LIF parameters). Input energy and the nine steps after
the last pulse are unchanged. Compare results using the same pulse spacing.
All 15 pairs of the six three-symbol sequences must have distinct final states.
