"""
Full-brain controlled topology learning benchmark.

Scientific question:
    When neuron model, learning rule, neuron count, structural edge count,
    initialization, input task, training budget, and hardware are held
    constant, does the actual FlyWire topology provide a measurable
    computational/learning advantage over controlled alternative topologies?

Topologies:
    1. FlyWire biological topology
    2. Naive random topology with identical N and M
    3. Degree-preserved random topology with identical in/out degrees

IMPORTANT:
    The 32 directly stimulated input neurons are EXCLUDED from readout
    features. Otherwise the classifier could directly read the input timing
    pattern and bypass the recurrent topology.

Performance design:
    - Full 139,144-neuron brain
    - Full 3,732,460-edge topology
    - Full 1,200-sample dataset
    - GPU sparse matrix multiplication
    - Batch simulation
    - No Python loop over active edges
    - No GPU->CPU transfer every millisecond
    - Temporal spike-count features
    - Sparse Ridge readout

Run:
    python -m experiments.full_brain_learning_benchmark
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.linear_model import Ridge

from brain.neuron import LIFParams
from connectome.full_nt_connectome import FullFAFBNTConnectome
from experiments.temporal_parity_task import (
    generate_temporal_order_dataset,
    validate_dataset,
)
from experiments.topology_nulls import (
    StructuralGraph,
    build_naive_random,
    structural_union_from_nt_matrices,
    validate_structural_graph,
)


# ======================================================================
# FROZEN EXPERIMENT CONTROLS
# ======================================================================

SEED = 20260915

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

NUM_SAMPLES = 1200
DURATION_MS = 100

NUM_INPUT_NEURONS = 32

TRAIN_SAMPLES = 800
VALIDATION_SAMPLES = 200
TEST_SAMPLES = 200

NUM_TIME_BINS = 1
BIN_SIZE_MS = 10

INPUT_WEIGHT = 20.0

GLOBAL_GAIN = 2.45
GLOBAL_SYNAPSE_RMS = 23.437380

# Frozen from the independent activity-matched calibration experiment.
#
# Calibration target:
#     FlyWire recurrent spike count
#
# This value is fixed before the learning benchmark and MUST NOT be
# tuned using training, validation, or test performance.
DEGREE_PRESERVED_GAIN = 0.725

TAU_EXC_MS = 5.0
TAU_INH_MS = 10.0

RIDGE_ALPHA = 1.0

BATCH_SIZE = 32

ATTRIBUTE_SEED = SEED + 1000

DEGREE_PRESERVED_FILE = Path(
    "data/processed/flywire_degree_preserved_5x.npz"
)

CONNECTION_FILE = Path(
    "data/raw/connections_princeton.csv.gz"
)

CELL_TYPE_FILE = Path(
    "data/raw/consolidated_cell_types.csv.gz"
)

OUTPUT_FILE = Path(
    "data/processed/experiments/full_brain_learning_benchmark.json"
)


NT_TYPES = (
    "ACH",
    "GABA",
    "GLUT",
    "DA",
    "SER",
    "OCT",
)

# Effectome-style sign convention used consistently across all topologies.
NT_SIGNS = {
    "ACH": +1.0,
    "DA": +1.0,
    "GABA": -1.0,
    "GLUT": -1.0,
    "SER": -1.0,
    "OCT": -1.0,
}


# ======================================================================
# DATA STRUCTURES
# ======================================================================

@dataclass
class TopologyResult:
    name: str

    runtime_seconds: float

    total_spikes: int
    input_spikes: int
    recurrent_spikes: int
    post_input_spikes: int

    active_neurons: int
    active_fraction: float
    max_spikes_per_neuron: int

    edge_traversals: int
    excitatory_traversals: int
    inhibitory_traversals: int
    inhibitory_fraction: float

    train_accuracy: float
    validation_accuracy: float
    test_accuracy: float


# ======================================================================
# REPRODUCIBILITY
# ======================================================================

def set_global_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ======================================================================
# UTILITY
# ======================================================================

def cuda_sync() -> None:
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()


def decode_root_id(value) -> int:
    return int(value)


# ======================================================================
# DEGREE-PRESERVED GRAPH LOADING
# ======================================================================

def load_degree_preserved_graph(
    path: Path,
    expected_nodes: int,
    expected_edges: int,
) -> StructuralGraph:

    if not path.exists():
        raise FileNotFoundError(
            f"Degree-preserved topology not found:\n{path}"
        )

    data = np.load(path)

    sources = np.asarray(data["sources"], dtype=np.int32)
    targets = np.asarray(data["targets"], dtype=np.int32)

    graph = StructuralGraph(
        num_nodes=expected_nodes,
        sources=sources,
        targets=targets,
    )

    if len(graph.sources) != expected_edges:
        raise RuntimeError(
            "Degree-preserved edge count mismatch: "
            f"{len(graph.sources)} != {expected_edges}"
        )

    validate_structural_graph(graph)

    return graph


# ======================================================================
# GRAPH STATISTICS
# ======================================================================

def graph_statistics(
    graph: StructuralGraph,
) -> Dict[str, float]:

    indegree = np.bincount(
        graph.targets,
        minlength=graph.num_nodes,
    )

    outdegree = np.bincount(
        graph.sources,
        minlength=graph.num_nodes,
    )

    return {
        "num_nodes": int(graph.num_nodes),
        "num_edges": int(len(graph.sources)),
        "in_degree_mean": float(indegree.mean()),
        "in_degree_max": int(indegree.max()),
        "out_degree_mean": float(outdegree.mean()),
        "out_degree_max": int(outdegree.max()),
    }


# ======================================================================
# EDGE ATTRIBUTE EXTRACTION
# ======================================================================

def build_shared_edge_attributes(
    connectome: FullFAFBNTConnectome,
    graph: StructuralGraph,
) -> Tuple[np.ndarray, np.ndarray]:

    """
    Build a single shared edge-attribute vector.

    Each structural edge receives:
        synapse count
        neurotransmitter sign

    The resulting edge attributes are deterministically permuted once.

    IMPORTANT:
        The same resulting weight vector is assigned by edge position to
        every topology. Therefore topology is the experimental variable,
        not the marginal weight distribution.
    """

    print()
    print("=" * 70)
    print("BUILDING SHARED EDGE ATTRIBUTES")
    print("=" * 70)

    edge_attributes: Dict[Tuple[int, int], Tuple[float, float]] = {}

    for nt_type in NT_TYPES:

        matrix = connectome.matrices[nt_type]

        coo = matrix.tocoo()

        sources = coo.col.astype(np.int64, copy=False)
        targets = coo.row.astype(np.int64, copy=False)

        syn_counts = np.asarray(
            coo.data,
            dtype=np.float64,
        )

        sign = NT_SIGNS[nt_type]

        for source, target, syn_count in zip(
            sources,
            targets,
            syn_counts,
        ):

            key = (int(source), int(target))

            if key in edge_attributes:
                old_count, old_sign = edge_attributes[key]

                if old_sign != sign:
                    raise RuntimeError(
                        "Conflicting NT signs found for structural edge "
                        f"{key}: {old_sign} vs {sign}"
                    )

                edge_attributes[key] = (
                    old_count + float(syn_count),
                    old_sign,
                )

            else:
                edge_attributes[key] = (
                    float(syn_count),
                    float(sign),
                )

    if len(edge_attributes) != len(graph.sources):
        raise RuntimeError(
            "Edge attribute count does not match structural graph: "
            f"{len(edge_attributes)} != {len(graph.sources)}"
        )

    graph_pairs = np.column_stack(
        (
            graph.sources.astype(np.int64),
            graph.targets.astype(np.int64),
        )
    )

    graph_keys = [
        (int(source), int(target))
        for source, target in graph_pairs
    ]

    syn_counts = np.empty(
        len(graph_keys),
        dtype=np.float64,
    )

    nt_signs = np.empty(
        len(graph_keys),
        dtype=np.float64,
    )

    for i, key in enumerate(graph_keys):

        if key not in edge_attributes:
            raise RuntimeError(
                f"Missing edge attribute for graph edge {key}"
            )

        syn_counts[i] = edge_attributes[key][0]
        nt_signs[i] = edge_attributes[key][1]

    rms = float(
        np.sqrt(
            np.mean(
                syn_counts.astype(np.float64) ** 2
            )
        )
    )

    print(f"Edges:              {len(graph_keys):,}")
    print(f"Synapse RMS:        {rms:.6f}")
    print(f"Expected RMS:       {GLOBAL_SYNAPSE_RMS:.6f}")

    if not np.isclose(
        rms,
        GLOBAL_SYNAPSE_RMS,
        rtol=1e-5,
        atol=1e-5,
    ):
        raise RuntimeError(
            "Global synapse RMS mismatch."
        )

    rng = np.random.default_rng(ATTRIBUTE_SEED)

    permutation = rng.permutation(
        len(syn_counts)
    )

    syn_counts = syn_counts[permutation]
    nt_signs = nt_signs[permutation]

    weights = (
        GLOBAL_GAIN
        * syn_counts
        / GLOBAL_SYNAPSE_RMS
        * nt_signs
    )

    print(
        f"Weight mean:        {weights.mean():.6f}"
    )
    print(
        f"Weight std:         {weights.std():.6f}"
    )
    print(
        f"Weight abs mean:    {np.abs(weights).mean():.6f}"
    )

    print()
    print(
        f"Shared weight sum:   {weights.sum():.6f}"
    )
    print(
        f"Shared |weight| sum: {np.abs(weights).sum():.6f}"
    )
    print(
        f"Shared NT checksum:  {int(np.sum(nt_signs * np.arange(1, len(nt_signs) + 1)))}"
    )

    return weights.astype(np.float32), nt_signs.astype(np.float32)


# ======================================================================
# TOPOLOGY WEIGHT ASSIGNMENT
# ======================================================================

def build_topology_weights(
    graph: StructuralGraph,
    shared_weights: np.ndarray,
    gain: float = 1.0,
) -> np.ndarray:

    if len(graph.sources) != len(shared_weights):
        raise RuntimeError(
            "Topology edge count does not match shared weight count."
        )

    weights = (
        shared_weights.astype(
            np.float32,
            copy=True,
        )
        * np.float32(gain)
    )

    return weights


# ======================================================================
# GPU SPARSE MATRIX
# ======================================================================

def build_sparse_matrix(
    graph: StructuralGraph,
    weights: np.ndarray,
    positive: bool,
) -> torch.Tensor:

    if positive:
        mask = weights > 0
    else:
        mask = weights < 0

    sources = graph.sources[mask].astype(
        np.int64,
        copy=False,
    )

    targets = graph.targets[mask].astype(
        np.int64,
        copy=False,
    )

    values = weights[mask].astype(
        np.float32,
        copy=False,
    )

    indices = torch.from_numpy(
        np.vstack(
            (
                targets,
                sources,
            )
        )
    ).to(
        device=DEVICE,
        dtype=torch.int64,
    )

    values_tensor = torch.from_numpy(
        values
    ).to(
        device=DEVICE,
        dtype=torch.float32,
    )

    matrix = torch.sparse_coo_tensor(
        indices,
        values_tensor,
        size=(
            graph.num_nodes,
            graph.num_nodes,
        ),
        device=DEVICE,
        dtype=torch.float32,
    ).coalesce()

    return matrix


def build_gpu_propagation_matrices(
    graph: StructuralGraph,
    weights: np.ndarray,
) -> Tuple[torch.Tensor, torch.Tensor]:

    print()
    print("Building GPU sparse propagation matrices...")

    positive_matrix = build_sparse_matrix(
        graph,
        weights,
        positive=True,
    )

    negative_matrix = build_sparse_matrix(
        graph,
        weights,
        positive=False,
    )

    print(
        f"Excitatory nonzeros: {positive_matrix._nnz():,}"
    )

    print(
        f"Inhibitory nonzeros: {negative_matrix._nnz():,}"
    )

    return positive_matrix, negative_matrix


# ======================================================================
# BATched LIF
# ======================================================================

def batched_lif_step(
    voltage: torch.Tensor,
    refractory_countdown: torch.Tensor,
    input_current: torch.Tensor,
    params: LIFParams,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

    """
    Exact vectorized equivalent of brain.neuron.LIFNeurons.step(),
    applied to a batch of independent samples.

    voltage:
        [B, N]

    refractory_countdown:
        [B, N]

    input_current:
        [B, N]

    returns:
        spikes [B, N]
    """

    not_refractory = refractory_countdown <= 0

    alpha = params.dt / params.tau_m

    dv = alpha * (
        -(voltage - params.v_rest)
        + params.R * input_current
    )

    updated_voltage = torch.where(
        not_refractory,
        voltage + dv,
        voltage,
    )

    updated_refractory = torch.where(
        refractory_countdown > 0,
        refractory_countdown - 1,
        torch.zeros_like(refractory_countdown),
    )

    spikes_bool = (
        (updated_voltage >= params.v_threshold)
        & not_refractory
    )

    updated_voltage = torch.where(
        spikes_bool,
        torch.full_like(
            updated_voltage,
            params.v_reset,
        ),
        updated_voltage,
    )

    updated_refractory = torch.where(
        spikes_bool,
        torch.full_like(
            updated_refractory,
            params.refractory_steps,
        ),
        updated_refractory,
    )

    spikes = spikes_bool.to(
        dtype=torch.float32
    )

    return (
        updated_voltage,
        updated_refractory,
        spikes,
    )


# ======================================================================
# DATASET PREPARATION
# ======================================================================

def prepare_task():
    """Generate and validate the frozen temporal-order benchmark task."""
    from experiments.temporal_parity_task import (
        generate_temporal_order_dataset,
        validate_dataset,
        validate_reproducibility,
        validate_sequence_labels,
    )

    dataset = generate_temporal_order_dataset(
        num_samples=NUM_SAMPLES,
        duration_ms=DURATION_MS,
        num_input_neurons=NUM_INPUT_NEURONS,
        seed=SEED,
    )

    validate_dataset(dataset)
    validate_sequence_labels(dataset)
    validate_reproducibility()

    return dataset.spikes, dataset.labels

def simulate_dataset(
    topology_name: str,
    graph: StructuralGraph,
    weights: np.ndarray,
    task_spikes: np.ndarray,
) -> Tuple[
    sp.csr_matrix,
    Dict[str, int],
    float,
]:

    print()
    print(
        f"{topology_name}: beginning batched GPU simulation"
    )

    num_neurons = graph.num_nodes

    reservoir_neurons = (
        num_neurons - NUM_INPUT_NEURONS
    )

    num_features = (
        NUM_TIME_BINS
        * reservoir_neurons
    )

    # --------------------------------------------------------------
    # GPU propagation matrices
    # --------------------------------------------------------------

    positive_matrix, negative_matrix = (
        build_gpu_propagation_matrices(
            graph,
            weights,
        )
    )

    # --------------------------------------------------------------
    # Degree vectors
    # --------------------------------------------------------------

    out_degree = np.bincount(
        graph.sources,
        minlength=num_neurons,
    ).astype(
        np.float32,
        copy=False,
    )

    positive_degree = np.bincount(
        graph.sources[weights > 0],
        minlength=num_neurons,
    ).astype(
        np.float32,
        copy=False,
    )

    negative_degree = np.bincount(
        graph.sources[weights < 0],
        minlength=num_neurons,
    ).astype(
        np.float32,
        copy=False,
    )

    out_degree_gpu = torch.from_numpy(
        out_degree
    ).to(
        device=DEVICE,
    )

    positive_degree_gpu = torch.from_numpy(
        positive_degree
    ).to(
        device=DEVICE,
    )

    negative_degree_gpu = torch.from_numpy(
        negative_degree
    ).to(
        device=DEVICE,
    )

    # --------------------------------------------------------------
    # LIF parameters
    # --------------------------------------------------------------

    lif_params = LIFParams()

    decay_exc = float(
        np.exp(
            -lif_params.dt / TAU_EXC_MS
        )
    )

    decay_inh = float(
        np.exp(
            -lif_params.dt / TAU_INH_MS
        )
    )

    # --------------------------------------------------------------
    # CPU sparse feature buffers
    # --------------------------------------------------------------

    feature_rows: List[np.ndarray] = []
    feature_cols: List[np.ndarray] = []
    feature_data: List[np.ndarray] = []

    # --------------------------------------------------------------
    # Global statistics
    # --------------------------------------------------------------

    global_total_spikes = 0
    global_input_spikes = 0
    global_recurrent_spikes = 0
    global_post_input_spikes = 0

    global_edge_traversals = 0
    global_excitatory_traversals = 0
    global_inhibitory_traversals = 0

    global_active_mask = np.zeros(
        num_neurons,
        dtype=bool,
    )

    global_max_spikes_per_neuron = 0

    # --------------------------------------------------------------
    # Correct batch handling
    # --------------------------------------------------------------

    total_batches = int(
        np.ceil(
            NUM_SAMPLES / BATCH_SIZE
        )
    )

    cuda_sync()

    simulation_start = time.perf_counter()

    for batch_start in range(
        0,
        NUM_SAMPLES,
        BATCH_SIZE,
    ):

        batch_end = min(
            batch_start + BATCH_SIZE,
            NUM_SAMPLES,
        )

        actual_batch_size = (
            batch_end - batch_start
        )

        print(
            f"{topology_name}: samples "
            f"{batch_start + 1}-"
            f"{batch_end}/{NUM_SAMPLES}"
            f"  batch "
            f"{batch_start // BATCH_SIZE + 1}/"
            f"{total_batches}"
        )

        # ----------------------------------------------------------
        # Task batch
        # Shape MUST be:
        #     [B, duration, input_neurons]
        # ----------------------------------------------------------

        batch_input_np = np.asarray(
            task_spikes[
                batch_start:batch_end
            ],
            dtype=np.float32,
        )

        expected_batch_shape = (
            actual_batch_size,
            DURATION_MS,
            NUM_INPUT_NEURONS,
        )

        if batch_input_np.shape != expected_batch_shape:
            raise RuntimeError(
                "Batch task shape mismatch: "
                f"{batch_input_np.shape} != "
                f"{expected_batch_shape}"
            )

        batch_input = torch.from_numpy(
            batch_input_np
        ).to(
            device=DEVICE,
            dtype=torch.float32,
        )

        # ----------------------------------------------------------
        # Neuron states
        # ----------------------------------------------------------

        voltage = torch.full(
            (
                actual_batch_size,
                num_neurons,
            ),
            lif_params.v_rest,
            device=DEVICE,
            dtype=torch.float32,
        )

        refractory_countdown = torch.zeros(
            (
                actual_batch_size,
                num_neurons,
            ),
            device=DEVICE,
            dtype=torch.int64,
        )

        previous_spikes = torch.zeros(
            (
                actual_batch_size,
                num_neurons,
            ),
            device=DEVICE,
            dtype=torch.float32,
        )

        excitatory_current = torch.zeros(
            (
                actual_batch_size,
                num_neurons,
            ),
            device=DEVICE,
            dtype=torch.float32,
        )

        inhibitory_current = torch.zeros(
            (
                actual_batch_size,
                num_neurons,
            ),
            device=DEVICE,
            dtype=torch.float32,
        )

        # Current temporal-bin feature accumulator.
        #
        # Only NON-input neurons are retained.
        bin_counts = torch.zeros(
            (
                actual_batch_size,
                reservoir_neurons,
            ),
            device=DEVICE,
            dtype=torch.int16,
        )

        # Per-sample neuron spike counts.
        sample_neuron_counts = torch.zeros(
            (
                actual_batch_size,
                num_neurons,
            ),
            device=DEVICE,
            dtype=torch.int16,
        )

        sample_active_mask = torch.zeros(
            (
                actual_batch_size,
                num_neurons,
            ),
            device=DEVICE,
            dtype=torch.bool,
        )

        sample_total_spikes = torch.zeros(
            actual_batch_size,
            device=DEVICE,
            dtype=torch.int64,
        )

        sample_input_spikes = torch.zeros(
            actual_batch_size,
            device=DEVICE,
            dtype=torch.int64,
        )

        sample_recurrent_spikes = torch.zeros(
            actual_batch_size,
            device=DEVICE,
            dtype=torch.int64,
        )

        sample_post_input_spikes = torch.zeros(
            actual_batch_size,
            device=DEVICE,
            dtype=torch.int64,
        )

        sample_edge_traversals = torch.zeros(
            actual_batch_size,
            device=DEVICE,
            dtype=torch.int64,
        )

        sample_excitatory_traversals = torch.zeros(
            actual_batch_size,
            device=DEVICE,
            dtype=torch.int64,
        )

        sample_inhibitory_traversals = torch.zeros(
            actual_batch_size,
            device=DEVICE,
            dtype=torch.int64,
        )

        with torch.no_grad():

            for t in range(DURATION_MS):

                # --------------------------------------------------
                # Correct exponential decay order:
                #
                # I_t = decay * I_(t-1)
                #       + W @ spikes_(t-1)
                #
                # Then LIF consumes I_t.
                # --------------------------------------------------

                excitatory_current.mul_(
                    decay_exc
                )

                inhibitory_current.mul_(
                    decay_inh
                )

                if t > 0:

                    propagated_exc = (
                        torch.sparse.mm(
                            positive_matrix,
                            previous_spikes.T,
                        ).T
                    )

                    propagated_inh = (
                        torch.sparse.mm(
                            negative_matrix,
                            previous_spikes.T,
                        ).T
                    )

                    excitatory_current.add_(
                        propagated_exc
                    )

                    inhibitory_current.add_(
                        propagated_inh
                    )

                # --------------------------------------------------
                # External input
                #
                # batch_input[:, t, :] MUST be [B, 32].
                # --------------------------------------------------

                input_t = batch_input[
                    :,
                    t,
                    :,
                ]

                if input_t.shape != (
                    actual_batch_size,
                    NUM_INPUT_NEURONS,
                ):
                    raise RuntimeError(
                        "Timestep input shape mismatch: "
                        f"{tuple(input_t.shape)}"
                    )

                total_current = (
                    excitatory_current
                    + inhibitory_current
                )

                total_current[
                    :,
                    :NUM_INPUT_NEURONS,
                ].add_(
                    input_t
                    * INPUT_WEIGHT
                )

                # --------------------------------------------------
                # LIF
                # --------------------------------------------------

                (
                    voltage,
                    refractory_countdown,
                    spikes,
                ) = batched_lif_step(
                    voltage,
                    refractory_countdown,
                    total_current,
                    lif_params,
                )

                # --------------------------------------------------
                # Statistics
                # --------------------------------------------------

                spike_count = spikes.sum(
                    dim=1
                ).to(
                    dtype=torch.int64
                )

                input_count = spikes[
                    :,
                    :NUM_INPUT_NEURONS,
                ].sum(
                    dim=1
                ).to(
                    dtype=torch.int64
                )

                recurrent_count = (
                    spike_count
                    - input_count
                )

                sample_total_spikes.add_(
                    spike_count
                )

                sample_input_spikes.add_(
                    input_count
                )

                sample_recurrent_spikes.add_(
                    recurrent_count
                )

                if t >= 30:

                    sample_post_input_spikes.add_(
                        recurrent_count
                    )

                # --------------------------------------------------
                # Edge traversals
                #
                # Every firing source traverses all of its outgoing
                # structural edges.
                # --------------------------------------------------

                spike_weighted_degree = (
                    spikes
                    * out_degree_gpu
                ).sum(
                    dim=1
                ).to(
                    dtype=torch.int64
                )

                spike_weighted_positive = (
                    spikes
                    * positive_degree_gpu
                ).sum(
                    dim=1
                ).to(
                    dtype=torch.int64
                )

                spike_weighted_negative = (
                    spikes
                    * negative_degree_gpu
                ).sum(
                    dim=1
                ).to(
                    dtype=torch.int64
                )

                sample_edge_traversals.add_(
                    spike_weighted_degree
                )

                sample_excitatory_traversals.add_(
                    spike_weighted_positive
                )

                sample_inhibitory_traversals.add_(
                    spike_weighted_negative
                )

                # --------------------------------------------------
                # Active neurons and per-neuron spike counts
                # --------------------------------------------------

                spike_bool = spikes > 0

                sample_active_mask.logical_or_(
                    spike_bool
                )

                sample_neuron_counts.add_(
                    spikes.to(
                        dtype=torch.int16
                    )
                )

                # --------------------------------------------------
                # Temporal reservoir features
                #
                # EXCLUDE the 32 directly stimulated neurons.
                # --------------------------------------------------

                reservoir_spikes = spikes[
                    :,
                    NUM_INPUT_NEURONS:,
                ]

                bin_counts.add_(
                    reservoir_spikes.to(
                        dtype=torch.int16
                    )
                )

                previous_spikes.copy_(
                    spikes
                )

                # --------------------------------------------------
                # Final-state readout
                #
                # Ignore all spikes before 90 ms. The temporal-order
                # events finish by 80 ms, so the classifier can only
                # observe the recurrent state after the input sequence
                # has ended.
                # --------------------------------------------------

                if (t + 1) == 90:
                    # Discard all earlier activity. From this point on,
                    # bin_counts records only the final 10 ms.
                    bin_counts.zero_()

                if (t + 1) == DURATION_MS:

                    nonzero = torch.nonzero(
                        bin_counts,
                        as_tuple=False,
                    )

                    if nonzero.numel() > 0:

                        local_rows = (
                            nonzero[:, 0]
                            .detach()
                            .cpu()
                            .numpy()
                            .astype(
                                np.int64,
                                copy=False,
                            )
                        )

                        local_neurons = (
                            nonzero[:, 1]
                            .detach()
                            .cpu()
                            .numpy()
                            .astype(
                                np.int64,
                                copy=False,
                            )
                        )

                        values = (
                            bin_counts[
                                nonzero[:, 0],
                                nonzero[:, 1],
                            ]
                            .detach()
                            .cpu()
                            .numpy()
                            .astype(
                                np.float32,
                                copy=False,
                            )
                        )

                        rows = (
                            batch_start
                            + local_rows
                        )

                        cols = local_neurons

                        feature_rows.append(
                            rows
                        )

                        feature_cols.append(
                            cols
                        )

                        feature_data.append(
                            values
                        )

                    bin_counts.zero_()

        # ----------------------------------------------------------
        # Transfer only batch-level statistics
        # ----------------------------------------------------------

        batch_total = (
            sample_total_spikes
            .detach()
            .cpu()
            .numpy()
        )

        batch_input_count = (
            sample_input_spikes
            .detach()
            .cpu()
            .numpy()
        )

        batch_recurrent_count = (
            sample_recurrent_spikes
            .detach()
            .cpu()
            .numpy()
        )

        batch_post_input = (
            sample_post_input_spikes
            .detach()
            .cpu()
            .numpy()
        )

        batch_edges = (
            sample_edge_traversals
            .detach()
            .cpu()
            .numpy()
        )

        batch_exc_edges = (
            sample_excitatory_traversals
            .detach()
            .cpu()
            .numpy()
        )

        batch_inh_edges = (
            sample_inhibitory_traversals
            .detach()
            .cpu()
            .numpy()
        )

        batch_active = (
            sample_active_mask
            .detach()
            .cpu()
            .numpy()
        )

        batch_neuron_counts = (
            sample_neuron_counts
            .detach()
            .cpu()
            .numpy()
        )

        global_total_spikes += int(
            batch_total.sum()
        )

        global_input_spikes += int(
            batch_input_count.sum()
        )

        global_recurrent_spikes += int(
            batch_recurrent_count.sum()
        )

        global_post_input_spikes += int(
            batch_post_input.sum()
        )

        global_edge_traversals += int(
            batch_edges.sum()
        )

        global_excitatory_traversals += int(
            batch_exc_edges.sum()
        )

        global_inhibitory_traversals += int(
            batch_inh_edges.sum()
        )

        global_active_mask |= np.any(
            batch_active,
            axis=0,
        )

        batch_max = int(
            batch_neuron_counts.max()
        )

        global_max_spikes_per_neuron = max(
            global_max_spikes_per_neuron,
            batch_max,
        )

        del (
            batch_input,
            voltage,
            refractory_countdown,
            previous_spikes,
            excitatory_current,
            inhibitory_current,
            bin_counts,
            sample_neuron_counts,
            sample_active_mask,
        )

    cuda_sync()

    runtime_seconds = (
        time.perf_counter()
        - simulation_start
    )

    # --------------------------------------------------------------
    # Build sparse feature matrix
    # --------------------------------------------------------------

    if feature_data:

        rows = np.concatenate(
            feature_rows
        )

        cols = np.concatenate(
            feature_cols
        )

        data = np.concatenate(
            feature_data
        )

        features = sp.csr_matrix(
            (
                data,
                (
                    rows,
                    cols,
                ),
            ),
            shape=(
                NUM_SAMPLES,
                num_features,
            ),
            dtype=np.float32,
        )

    else:

        features = sp.csr_matrix(
            (
                NUM_SAMPLES,
                num_features,
            ),
            dtype=np.float32,
        )

    # Merge any accidental duplicate feature coordinates.
    features.sum_duplicates()

    # --------------------------------------------------------------
    # Validation
    # --------------------------------------------------------------

    expected_feature_columns = (
        NUM_TIME_BINS
        * (
            num_neurons
            - NUM_INPUT_NEURONS
        )
    )

    if features.shape != (
        NUM_SAMPLES,
        expected_feature_columns,
    ):
        raise RuntimeError(
            "Feature shape mismatch: "
            f"{features.shape}"
        )

    active_neurons = int(
        global_active_mask.sum()
    )

    active_fraction = (
        active_neurons
        / num_neurons
    )

    inhibitory_fraction = 0.0

    if global_edge_traversals > 0:

        inhibitory_fraction = (
            global_inhibitory_traversals
            / global_edge_traversals
        )

    stats = {
        "total_spikes": global_total_spikes,
        "input_spikes": global_input_spikes,
        "recurrent_spikes": global_recurrent_spikes,
        "post_input_spikes": global_post_input_spikes,
        "active_neurons": active_neurons,
        "active_fraction": active_fraction,
        "max_spikes_per_neuron": (
            global_max_spikes_per_neuron
        ),
        "edge_traversals": global_edge_traversals,
        "excitatory_traversals": (
            global_excitatory_traversals
        ),
        "inhibitory_traversals": (
            global_inhibitory_traversals
        ),
        "inhibitory_fraction": inhibitory_fraction,
        "feature_rows": int(features.shape[0]),
        "feature_columns": int(features.shape[1]),
        "feature_nnz": int(features.nnz),
    }

    print()
    print(
        f"{topology_name}: simulation complete"
    )

    print(
        f"Runtime:             {runtime_seconds:.3f} s"
    )

    print(
        f"Total spikes:        {global_total_spikes:,}"
    )

    print(
        f"Input spikes:        {global_input_spikes:,}"
    )

    print(
        f"Recurrent spikes:    {global_recurrent_spikes:,}"
    )

    print(
        f"Post-input spikes:   {global_post_input_spikes:,}"
    )

    print(
        f"Active neurons:      {active_neurons:,}"
    )

    print(
        f"Active fraction:     {active_fraction:.6f}"
    )

    print(
        f"Max spikes/neuron:   {global_max_spikes_per_neuron}"
    )

    print(
        f"Edge traversals:     {global_edge_traversals:,}"
    )

    print(
        f"Excitatory edges:    {global_excitatory_traversals:,}"
    )

    print(
        f"Inhibitory edges:    {global_inhibitory_traversals:,}"
    )

    print(
        f"Inhibitory fraction: {inhibitory_fraction:.6f}"
    )

    print(
        f"Feature shape:       {features.shape}"
    )

    print(
        f"Feature nnz:         {features.nnz:,}"
    )

    return (
        features,
        stats,
        runtime_seconds,
    )


# ======================================================================
# READOUT
# ======================================================================

def train_readout(
    features: sp.csr_matrix,
    labels: np.ndarray,
) -> Tuple[
    float,
    float,
    float,
]:

    print()
    print(
        "=" * 70
    )
    print(
        "TRAINING RIDGE READOUT"
    )
    print(
        "=" * 70
    )

    train_end = TRAIN_SAMPLES

    validation_end = (
        TRAIN_SAMPLES
        + VALIDATION_SAMPLES
    )

    X_train = features[
        :train_end
    ]

    y_train = labels[
        :train_end
    ]

    X_validation = features[
        train_end:validation_end
    ]

    y_validation = labels[
        train_end:validation_end
    ]

    X_test = features[
        validation_end:
    ]

    y_test = labels[
        validation_end:
    ]

    if X_test.shape[0] != TEST_SAMPLES:
        raise RuntimeError(
            "Unexpected test sample count."
        )

    model = Ridge(
        alpha=RIDGE_ALPHA,
        solver="lsqr",
        fit_intercept=True,
    )

    start = time.perf_counter()

    model.fit(
        X_train,
        y_train,
    )

    fit_runtime = (
        time.perf_counter()
        - start
    )

    train_prediction = (
        model.predict(
            X_train
        )
        >= 0.5
    ).astype(
        np.int64
    )

    validation_prediction = (
        model.predict(
            X_validation
        )
        >= 0.5
    ).astype(
        np.int64
    )

    test_prediction = (
        model.predict(
            X_test
        )
        >= 0.5
    ).astype(
        np.int64
    )

    train_accuracy = float(
        np.mean(
            train_prediction
            == y_train
        )
    )

    validation_accuracy = float(
        np.mean(
            validation_prediction
            == y_validation
        )
    )

    test_accuracy = float(
        np.mean(
            test_prediction
            == y_test
        )
    )

    print(
        f"Readout fit runtime: {fit_runtime:.3f} s"
    )

    print(
        f"Train accuracy:      {train_accuracy:.6f}"
    )

    print(
        f"Validation accuracy: {validation_accuracy:.6f}"
    )

    print(
        f"Test accuracy:       {test_accuracy:.6f}"
    )

    return (
        train_accuracy,
        validation_accuracy,
        test_accuracy,
    )


# ======================================================================
# CONTROL VALIDATION
# ======================================================================

def validate_topology_controls(
    flywire_graph: StructuralGraph,
    naive_graph: StructuralGraph,
    degree_graph: StructuralGraph,
    shared_weights: np.ndarray,
    flywire_weights: np.ndarray,
    naive_weights: np.ndarray,
    degree_weights: np.ndarray,
) -> None:

    print()
    print(
        "=" * 70
    )
    print(
        "VALIDATING CONTROL CONDITIONS"
    )
    print(
        "=" * 70
    )

    graphs = {
        "FlyWire": flywire_graph,
        "Naive": naive_graph,
        "Degree-preserved": degree_graph,
    }

    for name, graph in graphs.items():

        if graph.num_nodes != flywire_graph.num_nodes:
            raise RuntimeError(
                f"{name}: node-count mismatch"
            )

        if len(graph.sources) != len(
            flywire_graph.sources
        ):
            raise RuntimeError(
                f"{name}: edge-count mismatch"
            )

        validate_structural_graph(
            graph
        )

    # --------------------------------------------------------------
    # Base weight control
    # --------------------------------------------------------------
    #
    # FlyWire and naive random use the exact same shared base
    # weight vector.
    #
    # Degree-preserved uses the same base vector multiplied by the
    # frozen gain determined independently during activity calibration.
    # --------------------------------------------------------------

    if not np.array_equal(
        flywire_weights,
        shared_weights,
    ):
        raise RuntimeError(
            "FlyWire weights differ from shared base weights."
        )

    if not np.array_equal(
        naive_weights,
        shared_weights,
    ):
        raise RuntimeError(
            "Naive weights differ from shared base weights."
        )

    expected_degree_weights = (
        shared_weights.astype(
            np.float32,
            copy=True,
        )
        * np.float32(DEGREE_PRESERVED_GAIN)
    )

    if not np.array_equal(
        degree_weights,
        expected_degree_weights,
    ):
        raise RuntimeError(
            "Degree-preserved weights do not match the frozen "
            "activity-calibration gain."
        )

    print(
        "Same node count:                  PASS"
    )

    print(
        "Same structural edge count:       PASS"
    )

    print(
        "FlyWire/naive shared weights:     PASS"
    )

    print(
        f"Degree-preserved gain:             "
        f"{DEGREE_PRESERVED_GAIN:.3f}"
    )

    print(
        "Degree-preserved calibration:      PASS"
    )

    print(
        "TOPOLOGY CONTROL VALIDATION:       PASS"
    )


# ======================================================================
# MAIN
# ======================================================================

def main() -> None:

    set_global_seed(
        SEED
    )

    print()
    print(
        "=" * 70
    )
    print(
        "FULL-BRAIN CONTROLLED TOPOLOGY LEARNING BENCHMARK"
    )
    print(
        "=" * 70
    )

    print(
        f"Seed:                 {SEED}"
    )

    print(
        f"Device:               {DEVICE}"
    )

    print(
        f"Neurons:              139,144"
    )

    print(
        f"Edges:                3,732,460"
    )

    print(
        f"Synapses:             50,666,648"
    )

    print(
        f"Duration:             {DURATION_MS} ms"
    )

    print(
        f"Input neurons:        {NUM_INPUT_NEURONS}"
    )

    print(
        f"Samples:              {NUM_SAMPLES}"
    )

    print(
        f"Temporal bins:        {NUM_TIME_BINS}"
    )

    print(
        f"Base gain:            {GLOBAL_GAIN}"
    )

    print(
        f"Degree-preserved gain:{DEGREE_PRESERVED_GAIN:>9.3f}"
    )

    print(
        f"Input weight:         {INPUT_WEIGHT}"
    )

    print(
        f"Simulation batch:     {BATCH_SIZE}"
    )

    print(
        f"Ridge alpha:          {RIDGE_ALPHA}"
    )

    print(
        "Readout inputs:       NON-INPUT neurons only"
    )

    # --------------------------------------------------------------
    # Full connectome
    # --------------------------------------------------------------

    print()
    print(
        "=" * 70
    )
    print(
        "LOADING FULL FAFB CONNECTOME"
    )
    print(
        "=" * 70
    )

    connectome = FullFAFBNTConnectome(
        connection_file=CONNECTION_FILE,
        cell_type_file=CELL_TYPE_FILE,
    )

    connectome.build()

    num_neurons = len(
        connectome.neuron_ids
    )

    print()
    print(
        f"Full population:      {num_neurons:,}"
    )

    if num_neurons != 139144:
        raise RuntimeError(
            f"Unexpected neuron count: {num_neurons}"
        )

    # --------------------------------------------------------------
    # Structural FlyWire graph
    # --------------------------------------------------------------

    print()
    print(
        "=" * 70
    )
    print(
        "BUILDING FLYWIRE STRUCTURAL GRAPH"
    )
    print(
        "=" * 70
    )

    flywire_graph = (
        structural_union_from_nt_matrices(
            connectome.matrices
        )
    )

    validate_structural_graph(
        flywire_graph
    )

    print(
        f"FlyWire nodes:        {flywire_graph.num_nodes:,}"
    )

    print(
        f"FlyWire edges:        {len(flywire_graph.sources):,}"
    )

    if flywire_graph.num_nodes != 139144:
        raise RuntimeError(
            "FlyWire node count mismatch."
        )

    if len(flywire_graph.sources) != 3732460:
        raise RuntimeError(
            "FlyWire edge count mismatch."
        )

    # --------------------------------------------------------------
    # Control topologies
    # --------------------------------------------------------------

    print()
    print(
        "=" * 70
    )
    print(
        "BUILDING CONTROL TOPOLOGIES"
    )
    print(
        "=" * 70
    )

    naive_graph = build_naive_random(
        reference=flywire_graph,
        seed=SEED,
    )

    degree_graph = load_degree_preserved_graph(
        DEGREE_PRESERVED_FILE,
        expected_nodes=139144,
        expected_edges=3732460,
    )

    print(
        f"FlyWire              "
        f"N={flywire_graph.num_nodes:,} "
        f"M={len(flywire_graph.sources):,}"
    )

    print(
        f"Naive random         "
        f"N={naive_graph.num_nodes:,} "
        f"M={len(naive_graph.sources):,}"
    )

    print(
        f"Degree-preserved     "
        f"N={degree_graph.num_nodes:,} "
        f"M={len(degree_graph.sources):,}"
    )

    print()
    print(
        "TOPOLOGY CONSTRUCTION PASS"
    )

    # --------------------------------------------------------------
    # Topology statistics
    # --------------------------------------------------------------

    print()
    print(
        "=" * 70
    )
    print(
        "TOPOLOGY STATISTICS"
    )
    print(
        "=" * 70
    )

    topology_stats = {
        "FlyWire": graph_statistics(
            flywire_graph
        ),
        "Naive random": graph_statistics(
            naive_graph
        ),
        "Degree-preserved": graph_statistics(
            degree_graph
        ),
    }

    for name, stats in topology_stats.items():

        print()
        print(name)

        print(
            f"  In-degree mean:   "
            f"{stats['in_degree_mean']:.4f}"
        )

        print(
            f"  In-degree max:    "
            f"{stats['in_degree_max']}"
        )

        print(
            f"  Out-degree mean:  "
            f"{stats['out_degree_mean']:.4f}"
        )

        print(
            f"  Out-degree max:   "
            f"{stats['out_degree_max']}"
        )

    # --------------------------------------------------------------
    # Shared attributes
    # --------------------------------------------------------------

    shared_weights, shared_nt_signs = (
        build_shared_edge_attributes(
            connectome,
            flywire_graph,
        )
    )

    # --------------------------------------------------------------
    # Build topology-specific positional copies
    # --------------------------------------------------------------

    flywire_weights = build_topology_weights(
        flywire_graph,
        shared_weights,
        gain=1.0,
    )

    naive_weights = build_topology_weights(
        naive_graph,
        shared_weights,
        gain=1.0,
    )

    # IMPORTANT:
    # This 0.725 gain was determined in the independent
    # activity_matched_calibration experiment and is frozen here.
    #
    # It must not be changed based on learning accuracy.
    degree_weights = build_topology_weights(
        degree_graph,
        shared_weights,
        gain=DEGREE_PRESERVED_GAIN,
    )

    validate_topology_controls(
        flywire_graph,
        naive_graph,
        degree_graph,
        shared_weights,
        flywire_weights,
        naive_weights,
        degree_weights,
    )

    # --------------------------------------------------------------
    # Controlled task
    # --------------------------------------------------------------

    task_spikes, labels = prepare_task()

    # --------------------------------------------------------------
    # Run all three topologies
    # --------------------------------------------------------------

    topology_inputs = [
        (
            "FlyWire",
            flywire_graph,
            flywire_weights,
        ),
        (
            "Naive random",
            naive_graph,
            naive_weights,
        ),
        (
            "Degree-preserved",
            degree_graph,
            degree_weights,
        ),
    ]

    results: Dict[str, TopologyResult] = {}

    feature_shapes: Dict[str, List[int]] = {}

    feature_nnz: Dict[str, int] = {}

    for (
        topology_name,
        graph,
        weights,
    ) in topology_inputs:

        print()
        print(
            "#" * 70
        )
        print(
            f"RUNNING TOPOLOGY: {topology_name}"
        )
        print(
            "#" * 70
        )

        features, stats, runtime_seconds = (
            simulate_dataset(
                topology_name=topology_name,
                graph=graph,
                weights=weights,
                task_spikes=task_spikes,
            )
        )

        (
            train_accuracy,
            validation_accuracy,
            test_accuracy,
        ) = train_readout(
            features,
            labels,
        )

        results[topology_name] = TopologyResult(
            name=topology_name,
            runtime_seconds=runtime_seconds,
            total_spikes=stats[
                "total_spikes"
            ],
            input_spikes=stats[
                "input_spikes"
            ],
            recurrent_spikes=stats[
                "recurrent_spikes"
            ],
            post_input_spikes=stats[
                "post_input_spikes"
            ],
            active_neurons=stats[
                "active_neurons"
            ],
            active_fraction=stats[
                "active_fraction"
            ],
            max_spikes_per_neuron=stats[
                "max_spikes_per_neuron"
            ],
            edge_traversals=stats[
                "edge_traversals"
            ],
            excitatory_traversals=stats[
                "excitatory_traversals"
            ],
            inhibitory_traversals=stats[
                "inhibitory_traversals"
            ],
            inhibitory_fraction=stats[
                "inhibitory_fraction"
            ],
            train_accuracy=train_accuracy,
            validation_accuracy=validation_accuracy,
            test_accuracy=test_accuracy,
        )

        feature_shapes[topology_name] = [
            int(features.shape[0]),
            int(features.shape[1]),
        ]

        feature_nnz[topology_name] = int(
            features.nnz
        )

        del features

        if DEVICE.type == "cuda":

            torch.cuda.empty_cache()

    # --------------------------------------------------------------
    # Final summary
    # --------------------------------------------------------------

    print()
    print(
        "=" * 70
    )
    print(
        "FINAL RESULTS"
    )
    print(
        "=" * 70
    )

    for topology_name, result in results.items():

        print()
        print(
            topology_name
        )

        print(
            f"  Simulation runtime: "
            f"{result.runtime_seconds:.3f} s"
        )

        print(
            f"  Total spikes:       "
            f"{result.total_spikes:,}"
        )

        print(
            f"  Active neurons:     "
            f"{result.active_neurons:,}"
        )

        print(
            f"  Active fraction:    "
            f"{result.active_fraction:.6f}"
        )

        print(
            f"  Edge traversals:    "
            f"{result.edge_traversals:,}"
        )

        print(
            f"  Train accuracy:     "
            f"{result.train_accuracy:.6f}"
        )

        print(
            f"  Validation accuracy:"
            f" {result.validation_accuracy:.6f}"
        )

        print(
            f"  Test accuracy:      "
            f"{result.test_accuracy:.6f}"
        )

    # --------------------------------------------------------------
    # Save complete experiment record
    # --------------------------------------------------------------

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = {
        "experiment": {
            "name": (
                "flywire_topology_controlled_learning"
            ),
            "version": "0.3_activity_matched",
            "seed": SEED,
            "device": str(DEVICE),
        },

        "dataset": {
            "name": "FlyWire FAFB v783",
            "num_neurons": num_neurons,
            "num_structural_edges": 3732460,
            "total_synapses": 50666648,
            "num_samples": NUM_SAMPLES,
            "duration_ms": DURATION_MS,
            "num_input_neurons": NUM_INPUT_NEURONS,
            "num_temporal_bins": NUM_TIME_BINS,
        },

        "topology_controls": {
            "conditions": [
                "flywire",
                "naive_random",
                "degree_preserved_random",
            ],
            "degree_preserved_swap_factor": 5.0,
            "degree_preserved_file": str(
                DEGREE_PRESERVED_FILE
            ),
            "same_node_count": True,
            "same_edge_count": True,
            "same_base_weight_vector": True,
            "same_final_weight_vector": False,
            "flywire_weight_gain": 1.0,
            "naive_random_weight_gain": 1.0,
            "degree_preserved_weight_gain": (
                DEGREE_PRESERVED_GAIN
            ),
            "degree_preserved_gain_source": (
                "independent_activity_matched_calibration"
            ),
            "degree_preserved_gain_frozen": True,
        },

        "neuron_model": {
            "model": "LIF",
            "tau_mem_ms": float(
                LIFParams().tau_m
            ),
            "v_rest": float(
                LIFParams().v_rest
            ),
            "v_reset": float(
                LIFParams().v_reset
            ),
            "v_threshold": float(
                LIFParams().v_threshold
            ),
            "dt_ms": float(
                LIFParams().dt
            ),
            "refractory_steps": int(
                LIFParams().refractory_steps
            ),
        },

        "activity_calibration": {
            "target": "recurrent_spike_count",
            "degree_preserved_gain": (
                DEGREE_PRESERVED_GAIN
            ),
            "calibration_output": (
                "data/processed/experiments/"
                "activity_matched_calibration.json"
            ),
            "selection_method": (
                "independent_prebenchmark_calibration"
            ),
            "learning_performance_tuning": False,
        },

        "synapse_model": {
            "tau_exc_ms": TAU_EXC_MS,
            "tau_inh_ms": TAU_INH_MS,
            "weight_formula": (
                "GLOBAL_GAIN * syn_count / "
                "GLOBAL_SYNAPSE_RMS * NT_SIGN"
            ),
            "global_gain": GLOBAL_GAIN,
            "global_synapse_rms": (
                GLOBAL_SYNAPSE_RMS
            ),
            "nt_signs": NT_SIGNS,
        },

        "task": {
            "type": (
                "controlled_spike_patterns"
            ),
            "input_weight": INPUT_WEIGHT,
            "samples": NUM_SAMPLES,
            "train_samples": TRAIN_SAMPLES,
            "validation_samples": (
                VALIDATION_SAMPLES
            ),
            "test_samples": TEST_SAMPLES,
            "temporal_bins": NUM_TIME_BINS,
            "bin_size_ms": BIN_SIZE_MS,
            "readout_excludes_input_neurons": True,
        },

        "readout": {
            "type": "ridge_regression",
            "alpha": RIDGE_ALPHA,
            "solver": "lsqr",
        },

        "simulation": {
            "batch_size": BATCH_SIZE,
            "engine": (
                "GPU sparse matrix multiplication"
            ),
            "full_brain": True,
            "python_per_edge_loop": False,
            "per_millisecond_gpu_cpu_transfer": False,
        },

        "topology_statistics": topology_stats,

        "feature_shapes": feature_shapes,

        "feature_nnz": feature_nnz,

        "results": {
            name: {
                "runtime_seconds": (
                    result.runtime_seconds
                ),
                "total_spikes": (
                    result.total_spikes
                ),
                "input_spikes": (
                    result.input_spikes
                ),
                "recurrent_spikes": (
                    result.recurrent_spikes
                ),
                "post_input_spikes": (
                    result.post_input_spikes
                ),
                "active_neurons": (
                    result.active_neurons
                ),
                "active_fraction": (
                    result.active_fraction
                ),
                "max_spikes_per_neuron": (
                    result.max_spikes_per_neuron
                ),
                "edge_traversals": (
                    result.edge_traversals
                ),
                "excitatory_traversals": (
                    result.excitatory_traversals
                ),
                "inhibitory_traversals": (
                    result.inhibitory_traversals
                ),
                "inhibitory_fraction": (
                    result.inhibitory_fraction
                ),
                "train_accuracy": (
                    result.train_accuracy
                ),
                "validation_accuracy": (
                    result.validation_accuracy
                ),
                "test_accuracy": (
                    result.test_accuracy
                ),
            }
            for name, result in results.items()
        },
    }

    with OUTPUT_FILE.open(
        "w",
        encoding="utf-8",
    ) as handle:

        json.dump(
            output,
            handle,
            indent=2,
        )

    print()
    print(
        "=" * 70
    )
    print(
        "BENCHMARK COMPLETE"
    )
    print(
        "=" * 70
    )

    print(
        f"Saved: {OUTPUT_FILE}"
    )


if __name__ == "__main__":
    main()
