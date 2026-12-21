"""
setup_scaffold.py
Run this from inside your flywire-brain project folder:
    python setup_scaffold.py
Creates the Stage 0 folder structure and stub module files.
Only creates missing files. Existing implementations are preserved.
"""
import os

created_dirs = []
created_files = []

empty_dirs = ['data/raw', 'data/processed', 'data/metadata', 'checkpoints', 'configs']
for d in empty_dirs:
    os.makedirs(d, exist_ok=True)
    created_dirs.append(d)

files = {}
files['.gitignore'] = 'venv/\n__pycache__/\n*.pyc\ndata/raw/*\n!data/raw/.gitkeep\ndata/processed/*\n!data/processed/.gitkeep\ncheckpoints/*\n!checkpoints/.gitkeep\n!checkpoints/.gitignore\n*.pt\n*.csv\n*.csv.gz\n*.feather\n'
files['README.md'] = '# FlyWire Artificial Brain Project\n\nComputational neural system built on the real FlyWire *Drosophila melanogaster*\nconnectome, using sparse spiking-neuron simulation. See project spec for the\nfull staged plan (single brain -> freeze -> clone -> Inter-Brain Communication\nInterfaces -> collective experiments -> scaling).\n\n## Hardware target\nLenovo Legion 5i - Intel Core Ultra 7 255HX, RTX 5060 Laptop (8 GB VRAM),\n32 GB RAM, Windows 11.\n\n## Status\n\n- [x] **Stage 0 - Environment.** Verified working on the target laptop:\n  - Python 3.11.9\n  - torch 2.11.0+cu128, CUDA available, RTX 5060 (sm_120) confirmed working\n    via a real GPU matmul (not just `torch.cuda.is_available()`)\n  - numpy, scipy, pandas, networkx, matplotlib, tqdm, psutil, pyarrow installed\n  - ~5.7-6 GB of the 8 GB VRAM realistically free under normal desktop load -\n    treat this, not 8 GB, as the working budget\n- [ ] **Stage 1 - Connectome loading.** Pending: FlyWire FAFB data download\n  from codex.flywire.ai (connections table + cell-type/classification table).\n- [ ] Stage 2 - LIF neuron model\n- [ ] Stage 3 - Synaptic model\n- [ ] Stage 4 - Sensory input / 2D environment\n- [ ] Stage 5 - Motor output\n- [ ] Stage 6 - Train one brain (Task A: target seeking)\n- [ ] Stage 7 - Freeze trained brain\n- [ ] Stage 8+ - Cloning, IBCI, multi-brain experiments, scaling\n\n## Setup already done\n\n```powershell\npython -m venv venv\n.\\venv\\Scripts\\Activate.ps1\npip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128\npip install -r requirements.txt\n```\n\nVerify anytime with:\n```powershell\npython environment_check.py\n```\n\n## Structure\n\n```\ndata/           raw/processed/metadata connectome data (not committed)\nconnectome/     loader, sparse graph, preprocessing\nbrain/          neuron model, synapse model, Brain class, per-instance state\nenvironment/    2D arena, sensory encoding, motor decoding\ntraining/       single-brain training loop, plasticity, task objectives\ninterbrain/     IBCI: interface, plasticity, routing, topology tracking\nexperiments/    runnable experiment scripts\nevaluation/     metrics, visualization\ncheckpoints/    frozen brain checkpoints (not committed)\nconfigs/        experiment configuration files\n```\n\nEvery module currently contains a docstring stub describing what it will\nhold and which project stage it belongs to - no fabricated logic has been\nwritten ahead of the data/design it depends on.\n'
files['brain/__init__.py'] = '"""Package: brain"""\n'
files['brain/brain.py'] = '"""\nbrain/brain.py\nStage 2/3 - The Brain class: ties the connectome graph, neuron model, and\nsynapse model together into one simulatable, steppable unit.\n\nA single Brain object = one FlyWire-derived artificial fly brain.\nCloning (Stage 8) means: same learned parameters, separate brain/state.py\ninstance.\n\nSTATUS: not yet implemented.\n"""\n'
files['brain/neuron.py'] = '"""\nbrain/neuron.py\nStage 2 - Leaky Integrate-and-Fire (LIF) neuron model.\n\nPer-neuron state (vectorized across all neurons in a brain, not looped\nin Python):\n    membrane potential\n    threshold\n    refractory countdown\n    incoming/outgoing spike activity\n\nSTATUS: not yet implemented.\n"""\n'
files['brain/state.py'] = '"""\nbrain/state.py\nDynamic per-instance neural state (membrane potentials, refractory timers,\nrecent spike history) kept SEPARATE from learned parameters (weights).\n\nThis separation is what makes brain cloning (Stage 8) meaningful:\n    same trained parameters != same instantaneous state.\n\nSTATUS: not yet implemented.\n"""\n'
files['brain/synapse.py'] = '"""\nbrain/synapse.py\nStage 3 - Sparse synaptic connections: source, target, weight, optional\ndelay, plasticity state. Built on top of connectome/graph.py\'s sparse\nstructures - no dense weight matrix.\n\nSTATUS: not yet implemented.\n"""\n'
files['connectome/__init__.py'] = '"""Package: connectome"""\n'
files['connectome/graph.py'] = '"""\nconnectome/graph.py\nStage 1 - Sparse graph representation of the connectome.\n\nConverts the raw connection table into index-mapped sparse structures\n(e.g. torch.sparse_coo_tensor or CSR-style arrays) keyed by a compact\ninteger neuron index rather than FlyWire\'s 18-digit root IDs.\n\nExplicitly NOT a dense N x N matrix - N ~ 130k neurons would require\n~68 GB in float32 dense form, far beyond our 8 GB VRAM / 32 GB RAM budget.\n\nSTATUS: not yet implemented.\n"""\n'
files['connectome/loader.py'] = '"""\nconnectome/loader.py\nStage 1 - Load raw FlyWire connectome export files (neurons, connections,\ncell-type classification) from data/raw/ into pandas DataFrames.\n\nSTATUS: not yet implemented.\nWaiting on: confirmation of exact FlyWire download file names/columns\n(FAFB dataset via codex.flywire.ai).\n\nWill expose:\n    load_neurons(path) -> pd.DataFrame\n    load_connections(path) -> pd.DataFrame\n    load_classification(path) -> pd.DataFrame\n"""\n'
files['connectome/preprocessing.py'] = '"""\nconnectome/preprocessing.py\nStage 1 - Cleans and filters the raw connectome into the computational\nrepresentation used by brain/. E.g. synapse-count thresholding, optional\nsub-region selection for the first small-scale prototype, ID remapping.\n\nMust document exactly what biological information is retained\n(connectivity, synapse counts, neurotransmitter predictions, neuropil)\nvs simplified (e.g. no compartmental/dendritic detail, point-neuron model).\n\nSTATUS: not yet implemented.\n"""\n'
files['environment/__init__.py'] = '"""Package: environment"""\n'
files['environment/environment.py'] = '"""\nenvironment/environment.py\nStage 4 - Minimal 2D arena: agent position/heading, one target, optional\nobstacles, an odor/light gradient field. Intentionally simple - no 3D.\n\nSTATUS: not yet implemented.\n"""\n'
files['environment/motor.py'] = '"""\nenvironment/motor.py\nStage 5 - Decodes activity from designated motor neuron populations into\ndiscrete/continuous actions (forward, turn left/right, stop). Mapping is\nconfigurable, not assumed biologically exact - kept clearly separate from\nthe biological connectome itself.\n\nSTATUS: not yet implemented.\n"""\n'
files['environment/sensory.py'] = '"""\nenvironment/sensory.py\nStage 4 - Encodes environment state (gradient value, obstacle distance,\ntarget bearing) into input currents/spikes for designated sensory neuron\npopulations in a Brain. Modality channels kept independent so more can be\nadded later without touching existing ones.\n\nSTATUS: not yet implemented.\n"""\n'
files['evaluation/__init__.py'] = '"""Package: evaluation"""\n'
files['evaluation/metrics.py'] = '"""\nevaluation/metrics.py\nSuccess rate, distance travelled, time to target, activity/energy cost,\nlearning curves - shared by single-brain and multi-brain experiments.\n\nSTATUS: not yet implemented.\n"""\n'
files['evaluation/visualization.py'] = '"""\nevaluation/visualization.py\nLightweight plotting: connectome graph, five-brain ring + IBCI pathways,\nlearning curves, scaling curves. Deliberately lightweight so visualization\nnever becomes the simulation bottleneck.\n\nSTATUS: not yet implemented.\n"""\n'
files['experiments/__init__.py'] = '"""Package: experiments"""\n'
files['experiments/five_brains.py'] = '"""\nexperiments/five_brains.py\nStage 10-13 - Five frozen brains connected in a ring via IBCIs. Compares\nStatic / Random / Learned IBCI conditions and shared vs distributed\nsensory input, per Stage 11/12.\n\nSTATUS: not yet implemented.\n"""\n'
files['experiments/scaling.py'] = '"""\nexperiments/scaling.py\nStage 14 - Progressive scaling: 1 -> 5 -> 10 -> 25 -> 50 -> 100 brains.\nRecords RAM/VRAM/CPU/GPU usage, simulation speed, and task performance at\neach step. Must stop/reduce complexity automatically if memory becomes\nunsafe.\n\nSTATUS: not yet implemented.\n"""\n'
files['experiments/single_brain.py'] = '"""\nexperiments/single_brain.py\nStage 6/7 - Runs the single-brain training experiment end to end and saves\nthe frozen checkpoint (checkpoints/fly_brain_v1.pt) once a performance\nthreshold is met.\n\nSTATUS: not yet implemented.\n"""\n'
files['interbrain/__init__.py'] = '"""Package: interbrain"""\n'
files['interbrain/interface.py'] = '"""\ninterbrain/interface.py\nStage 9 - Inter-Brain Communication Interface (IBCI). Sparse, trainable\nconnections from a source brain\'s output population to a target brain\'s\ninput population. Kept structurally separate from each brain\'s internal\nFlyWire-derived connectivity - this separation is load-bearing for later\nablation/control experiments (Stage 17/18).\n\nSTATUS: not yet implemented.\n"""\n'
files['interbrain/plasticity.py'] = '"""\ninterbrain/plasticity.py\nStage 11 - Learning rule(s) for IBCI connections specifically (as opposed\nto intra-brain plasticity in training/plasticity.py). Supports comparison\nof Static / Random / Learned IBCI conditions.\n\nSTATUS: not yet implemented.\n"""\n'
files['interbrain/routing.py'] = '"""\ninterbrain/routing.py\nStage 10 - Which brain\'s output population feeds which brain\'s input\npopulation (e.g. the 5-brain ring: 1->2->3->4->5->1). Kept separate from\ninterface.py so topology can change without touching connection mechanics.\n\nSTATUS: not yet implemented.\n"""\n'
files['interbrain/topology.py'] = '"""\ninterbrain/topology.py\nStage 16 - Tracks IBCI connectivity over training: strongest/newly-formed/\neliminated connections, pathway density, direction of information flow.\nCompares initial vs final topology to test whether training produces\nstructured (rather than random) inter-brain pathways.\n\nSTATUS: not yet implemented.\n"""\n'
files['main.py'] = '"""\nmain.py\nEntry point / experiment dispatcher.\n\nSTATUS: not yet implemented - will be filled in once experiments/single_brain.py\nexists and runs.\n"""\n'
files['training/__init__.py'] = '"""Package: training"""\n'
files['training/objectives.py'] = '"""\ntraining/objectives.py\nStage 6 - Task/reward definitions: Task A target seeking, Task B obstacle\navoidance, Task C navigation, Task D combined.\n\nSTATUS: not yet implemented.\n"""\n'
files['training/plasticity.py'] = '"""\ntraining/plasticity.py\nStage 6 - Learning rule(s) for the single brain\'s synapses. Start with the\ncomputationally cheapest rule that produces measurable learning\n(e.g. reward-modulated Hebbian), then compare against alternatives\n(STDP, evolutionary optimization) experimentally - not by assumption.\n\nSTATUS: not yet implemented.\n"""\n'
files['training/train_single.py'] = '"""\ntraining/train_single.py\nStage 6 - Training loop for ONE brain on Task A (target seeking), then\nB/C/D (obstacle avoidance, navigation, combined). Logs success rate,\ndistance travelled, time to target, activity/energy cost, learning curve.\n\nSTATUS: not yet implemented.\n"""\n'

for relpath, content in files.items():
    d = os.path.dirname(relpath)
    if d:
        os.makedirs(d, exist_ok=True)
    if os.path.lexists(relpath):
        continue
    with open(relpath, 'x', encoding='utf-8') as f:
        f.write(content)
    created_files.append(relpath)

print('Created/verified directories:')
for d in created_dirs:
    print('  ', d)
print()
print('Created/verified {} files:'.format(len(created_files)))
for f in created_files:
    print('  ', f)
