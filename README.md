# FlyWire Artificial Brain Project

## Stage 7 · FlyWire vs conventional AI

[Benchmark results](results/stage7/README.md) · [Protocol and reproduction](STAGE7.md)

Compare the single and 100-brain FlyWire reservoirs with a rewired control,
echo state network, MLP, LSTM and Transformer on the same held-out sequences.
The GPU benchmark measures accuracy, low-data performance, robustness,
inference time and estimated energy. The older training roadmap uses a
different stage numbering scheme.

This research project builds a sparse spiking network from the FlyWire
*Drosophila melanogaster* connectome. Stage 1 prepares the graph and Stage 2
checks the leaky integrate-and-fire neuron model. Synapse models, multi-brain
experiments and learning benchmarks live in `brain/`, `connectome/` and
`experiments/`. The single-brain training dispatcher is still a scaffold.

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
