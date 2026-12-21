# Stage 7 · Comparing temporal classifiers

[Measured results](results/stage7/README.md) · [Benchmark code](experiments/stage7.py)

The question is whether a frozen FlyWire spiking reservoir gives a useful
accuracy or inference-cost advantage on short binary histories. The stimulus
strings are synthetic. The two FlyWire models use real FAFB v783 connectivity.
This is separate from the earlier temporal-parity topology study.

## Findings from the RTX 5060 Laptop run

Single FlyWire averaged 76.0% across tasks. It exceeded the rewired control
in all three splits, driven primarily by delayed recall (94.8% versus 55.7%).
The rewired control scored better on majority (97.9% versus 88.5%). Neither
reservoir exceeded chance on average for XOR. This suggests a task-specific
memory effect worth testing with more rewires and longer delays.

The Transformer reached 100% on these small clean test sets and the MLP
averaged 97.9%. Both were faster and used less estimated GPU energy per
sequence. Single FlyWire trained only 387 readout parameters, yet still paid
the cost of simulating the full graph. The 100-brain configuration averaged
66.1%, below single FlyWire on every seed. These measurements give no evidence
of an overall advantage over the trained conventional models in this setup.

## Reproduce the run

Use the repository setup with CUDA PyTorch, one visible NVIDIA GPU, and
the NVIDIA driver providing NVML power readings on device 0. Run from the
repository root with the two original compressed files
`connections_princeton.csv.gz` and `consolidated_cell_types.csv.gz` in
`data/raw`. No labels, checkpoints or precomputed features are downloaded.

```powershell
python -m experiments.stage7
python -m experiments.stage7_report data/processed/stage7.json
python -m pytest -q
```

Use `--raw PATH` or `--output PATH` on the first command for alternative paths.
Each completed model updates the local JSON. The report requires all 21 runs
and writes README.md, stage7.png and stage7.svg alongside the JSON, so use
a dedicated output folder. The tracked snapshot under results/stage7 includes
input hashes and software and hardware identifiers. CI uses small synthetic
fixtures. GPU timings and a few predictions may vary with load and CUDA kernels.

## Design

- Each seed (17, 29, 43) samples nine-bit inputs without replacement from
  512 strings. Three simultaneous targets are the first bit after the whole
  sequence, XOR of the first and last bits, and the majority bit. The eight
  joint label combinations contribute equally to each split.
- All seven models get the same 64 training and 64 disjoint test sequences.
  A separate fit uses just eight of those training sequences, one per stratum.
  Training optimizes three binary logits with full-batch AdamW for 150 steps
  at learning rate 0.003 and default weight decay. There is no early stopping,
  test-set tuning, or validation selection. Only clean examples are used to fit.
- The noise evaluation flips input bits independently with probability 0.10
  on the 64 held-out examples and keeps the original targets. The damage
  evaluation zeroes the same 26 of 128 pre-classifier features across models
  for a given seed, without retraining. This measures representation loss.
  It does not test destruction of internal connectome neurons or edges.
- MLP uses two 128-unit ReLU layers over the flattened sequence. LSTM uses
  the last hidden state of a single 128-unit layer. Transformer uses learned
  positions and one four-head encoder layer with a 256-unit feedforward block,
  no dropout and mean pooling. All three learn end to end.
- The echo state network (ESN) has a fixed 128-unit tanh recurrence with
  spectral radius 0.9. All frozen reservoirs standardize each feature from
  the training subset only and learn a linear head with 387 parameters.
  Equal training examples and update counts leave different parameter counts,
  input encodings, training costs and inductive biases. This is one fixed
  configuration per model, with no claim of equal optimization.

## FlyWire implementation

The existing full-population loader builds a union of 139,144 cells from the
two tables. Stage 7 uses the project's fast-current approximation with
0.1 × (ACH + GLUT − GABA) synapse counts, merging parallel entries and
omitting modulators. This sign assumption differs from Stage 1 preprocessing.
The resulting matrix has 3,656,481 nonzero entries on this dataset.
The rewired control shuffles destination rows only, with identical inputs,
preserving source out-degrees, the distribution of in-degrees and the weight
multiset. It does not preserve every neuron's in-degree.

Each bit activates one of two complementary sets of 512 relay neurons at
current 100 for one step, then two recovery steps. Codes are sampled once
per replica and seed. The first replica matches single FlyWire. All voltages,
spikes and refractory counters start at zero for each example. The simulation
uses the existing batched LIF update, shared sparse weights and 27 steps.
The 100-brain version feeds previous relay spikes to the next brain in a
directed ring at weight 20. All brains receive the same bit through their own
fixed code. It is a coupled ensemble with parallel input, and 27 steps cannot
traverse the entire ring. Its final voltages are averaged over replicas.
Each readout pools consecutive neurons into 128 equal-size groups with zero
padding at the end. No label or earlier output enters the reservoir.

## Interpreting measurements

Each task accuracy counts 64 test predictions. Macro accuracy gives each task
equal weight. Differences are paired by seed. Three splits from a small finite
domain can overlap across seeds, so sample standard deviations describe variation
and do not establish statistical significance or generalization to other tasks.

The cost test recomputes features and predictions from resident clean GPU
inputs after at least one second of warmup. It synchronizes after each batch
of 64 and repeats for at least three seconds. FlyWire-100 simulates one sequence
at a time across 100 replicas. Other models vectorize the batch. Time per
sequence is amortized throughput cost, not interactive latency. Measurements
exclude loading, training and host transfers. The JSON run_seconds field
separately includes setup, both fits, evaluations, warmup and timing per model.

GPU power is sampled via NVML at roughly 50 ms intervals and integrated by
the trapezoidal rule. Energy is an estimate for the whole GPU, including
background activity and driver smoothing. It excludes system CPU and RAM.
Model order is fixed, and thermal changes can influence the numbers.
Peak allocated memory includes tensors resident during the timed phase.
