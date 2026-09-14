# FlyWire Artificial Brain Project

Computational neural system built on the real FlyWire *Drosophila melanogaster*
connectome, using sparse spiking-neuron simulation. See project spec for the
full staged plan (single brain -> freeze -> clone -> Inter-Brain Communication
Interfaces -> collective experiments -> scaling).

## Hardware target
Lenovo Legion 5i - Intel Core Ultra 7 255HX, RTX 5060 Laptop (8 GB VRAM),
32 GB RAM, Windows 11.

## Status

- [x] **Stage 0 - Environment.** Verified working on the target laptop:
  - Python 3.11.9
  - torch 2.11.0+cu128, CUDA available, RTX 5060 (sm_120) confirmed working
    via a real GPU matmul (not just `torch.cuda.is_available()`)
  - numpy, scipy, pandas, networkx, matplotlib, tqdm, psutil, pyarrow installed
  - ~5.7-6 GB of the 8 GB VRAM realistically free under normal desktop load -
    treat this, not 8 GB, as the working budget
- [ ] **Stage 1 - Connectome loading.** Pending: FlyWire FAFB data download
  from codex.flywire.ai (connections table + cell-type/classification table).
- [ ] Stage 2 - LIF neuron model
- [ ] Stage 3 - Synaptic model
- [ ] Stage 4 - Sensory input / 2D environment
- [ ] Stage 5 - Motor output
- [ ] Stage 6 - Train one brain (Task A: target seeking)
- [ ] Stage 7 - Freeze trained brain
- [ ] Stage 8+ - Cloning, IBCI, multi-brain experiments, scaling

## Setup already done

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Verify anytime with:
```powershell
python environment_check.py
```

## Structure

```
data/           raw/processed/metadata connectome data (not committed)
connectome/     loader, sparse graph, preprocessing
brain/          neuron model, synapse model, Brain class, per-instance state
environment/    2D arena, sensory encoding, motor decoding
training/       single-brain training loop, plasticity, task objectives
interbrain/     IBCI: interface, plasticity, routing, topology tracking
experiments/    runnable experiment scripts
evaluation/     metrics, visualization
checkpoints/    frozen brain checkpoints (not committed)
configs/        experiment configuration files
```

Every module currently contains a docstring stub describing what it will
hold and which project stage it belongs to - no fabricated logic has been
written ahead of the data/design it depends on.
