# Stages 25–33 · Recurrent flight

[Comparison](tables.md) · [Raw runs and input hashes](metrics.json) · [Matched recovery](recovery.json) · [First evaluation trajectory](flight.json)

![Three seeds per controller and measured energy](summary.png)

## What runs

| Stage | Implementation |
|---|---|
| 25 | Two leaky tanh updates per decision over the full v783 population. The 3,656,481 signed fast-current edges use the project's ACH + GLUT − GABA convention and incoming absolute weight normalization. State persists within a flight. |
| 26 | Each of 20 synthetic channels drives 128 annotated cells. Food and obstacle rays, vertical odor contrast and boundary cues use visual ports. Three odor probes use olfactory ports. Collision and feeding use mechanosensory and gustatory ports. The mappings are engineering choices. |
| 27 | Hunger scales food reward. Movement costs energy, fatigue reduces speed, resting relieves fatigue and depletion stops the robot. |
| 28 | A scalar dopamine proxy (reward minus moving baseline) modulates action eligibility traces with decay 0.75. Only the six-action linear readout learns. No explicit DA synapses or spike timing are modeled. |
| 29 | Each 10 × 10 × 10 world retains four spherical obstacles and three replenishing food sites for 48 decisions. Positions, cooldowns and robot state persist across steps and reset across episodes. |
| 30 | A 125-voxel visit map and bearings to previously detected sites guide exploration. The map uses simulator coordinates. Training reward includes progress toward the nearest available food, novelty, feeding, collisions, effort and depletion. |
| 31 | Silence 10% of non-input graph cells or 10% of dense units, then continue training with damage fixed. A second experiment targets the sensory relay readout. |
| 32 | Measure batched closed-loop throughput and approximate GPU board energy. |
| 33 | Deploy the [saved seed 101 controller](pilot.json) in a kinematic flying robot with forward thrust, turns, climb, descent and rest. This is a simulated deployment. |

## Evaluation

Each model trained on 32 batches of 32 worlds per seed (101, 113, 127).
Evaluation used greedy actions on the same 128 held-out worlds per seed.
The untrained zero weights always select forward. Food means at least one
meal and survival means energy remaining at step 48. Dots show individual
seeds. The small number of seeds limits conclusions.

FlyWire and the directed degree-preserving control each select 384 cells
by incoming sensory weight and sample 128 descending cells. Echo uses a
fixed 512-unit dense recurrent network. All use the same actor, drives and
map. This compares whole systems with different compute and parameter
counts. Muting neural input leaves the map and drives active. Disabling
the map also removes novelty reward, so compare collection across these
conditions. Neither intervention retrains the policy.

The main damage test continued training for 16 batches. In a separate
matched experiment each saved FlyWire actor restarted with a fresh reward
baseline and the same sampling seed across interventions. After 512 more
episodes, intact collection went from 84.9% to 88.5%, random damage from
84.9% to 89.6%, and silencing all 384 selected relays from 61.5% to 76.0%.
Targeting the readout directly limits interpretation as biological damage.
The fixed graph does not regrow connections.

GPU 0 board power was polled with nvidia-smi every 100 ms over at least
five seconds, dropping the first ten power readings. Divide mean watts
by aggregate decisions per second across 32 worlds to estimate joules per
decision. Timing includes simulation and inference. Power includes board
idle draw and excludes CPU and system power. This is hardware-specific.

## Reproduce

Use Python 3.11, repository requirements, CUDA PyTorch, NVIDIA GPU 0 and
nvidia-smi. Place the original classification.csv.gz, connections_princeton.csv.gz
and consolidated_cell_types.csv.gz exports in data/raw. From the repo root
run the following commands. The viewer can run independently with the
committed pilot and matching input hashes. Add --headless to skip plotting.

```powershell
python -m experiments.flight_bench
python -m experiments.flight_recovery
python -m experiments.flight_report
python -m experiments.flight_robot --world 777
python -m pytest -q
```

The benchmark writes local pilot checkpoints for the recovery experiment.
The report and CPU tests require neither raw data nor a GPU. Trajectory
rows contain x, y, z, energy and the action index after each decision.
