
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from connectome.full_nt_connectome import FullFAFBNTConnectome
from experiments import full_brain_learning_benchmark as base
from experiments.temporal_parity_task import (
    generate_temporal_order_dataset,
    validate_dataset,
    validate_sequence_labels,
    validate_reproducibility,
)


SEED = 20260915

NUM_SAMPLES = 1200
DURATION_MS = 100
NUM_INPUT_NEURONS = 32

CONNECTION_FILE = Path(
    "data/raw/connections_princeton.csv.gz"
)

CELL_TYPE_FILE = Path(
    "data/raw/consolidated_cell_types.csv.gz"
)

DEGREE_PRESERVED_FILE = Path(
    "data/processed/flywire_degree_preserved_5x.npz"
)

OUTPUT_FILE = Path(
    "data/processed/experiments/activity_matched_calibration.json"
)


# The previous calibration changed GLOBAL_GAIN after the topology
# weights had already been constructed. That meant the degree
# weights did not actually change with the requested gain.
#
# This calibration instead scales the already-constructed degree
# weights directly for every gain value.
#
# Corrected sweep: 0.45-0.75
GAIN_GRID = [
    0.725,
    0.730,
    0.735,
]

TARGET_TOLERANCE = 0.05


def set_global_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_connectome():
    print()
    print("=" * 70)
    print("LOADING FULL FAFB NT CONNECTOME")
    print("=" * 70)

    connectome = FullFAFBNTConnectome(
        connection_file=CONNECTION_FILE,
        cell_type_file=CELL_TYPE_FILE,
    )

    connectome.build()

    num_neurons = len(connectome.neuron_ids)

    print()
    print(f"Neurons: {num_neurons:,}")
    print(f"NT matrices: {len(connectome.matrices)}")

    for nt in base.NT_TYPES:
        matrix = connectome.matrices[nt]

        print(
            f"{nt:5s}: "
            f"{matrix.nnz:,} edges"
        )

    if num_neurons != 139144:
        raise RuntimeError(
            f"Unexpected neuron count: {num_neurons}"
        )

    return connectome


def build_graphs(connectome):
    print()
    print("=" * 70)
    print("BUILDING TOPOLOGY CONTROLS")
    print("=" * 70)

    flywire_graph = (
        base.structural_union_from_nt_matrices(
            connectome.matrices
        )
    )

    base.validate_structural_graph(
        flywire_graph
    )

    print()
    print(
        f"FlyWire nodes: "
        f"{flywire_graph.num_nodes:,}"
    )

    print(
        f"FlyWire edges: "
        f"{len(flywire_graph.sources):,}"
    )

    if flywire_graph.num_nodes != 139144:
        raise RuntimeError(
            "FlyWire node count mismatch."
        )

    if len(flywire_graph.sources) != 3732460:
        raise RuntimeError(
            "FlyWire edge count mismatch."
        )

    naive_graph = base.build_naive_random(
        reference=flywire_graph,
        seed=SEED,
    )

    degree_graph = base.load_degree_preserved_graph(
        DEGREE_PRESERVED_FILE,
        expected_nodes=139144,
        expected_edges=3732460,
    )

    print()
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

    return (
        flywire_graph,
        naive_graph,
        degree_graph,
    )


def build_weights(
    connectome,
    flywire_graph,
    degree_graph,
):
    print()
    print("=" * 70)
    print("BUILDING SHARED EDGE ATTRIBUTES")
    print("=" * 70)

    shared_weights, shared_nt_signs = (
        base.build_shared_edge_attributes(
            connectome,
            flywire_graph,
        )
    )

    print()
    print(
        f"Shared weights: "
        f"{len(shared_weights):,}"
    )

    print(
        f"Shared NT signs: "
        f"{len(shared_nt_signs):,}"
    )

    flywire_weights = (
        base.build_topology_weights(
            flywire_graph,
            shared_weights,
        )
    )

    degree_weights = (
        base.build_topology_weights(
            degree_graph,
            shared_weights,
        )
    )

    return (
        flywire_weights,
        degree_weights,
    )


def prepare_task():
    print()
    print("=" * 70)
    print("PREPARING TEMPORAL-ORDER TASK")
    print("=" * 70)

    dataset = generate_temporal_order_dataset(
        NUM_SAMPLES,
        DURATION_MS,
        NUM_INPUT_NEURONS,
        SEED,
    )

    validate_dataset(dataset)

    validate_sequence_labels(
        dataset
    )

    validate_reproducibility()

    print()
    print(
        f"Samples:       "
        f"{len(dataset.labels):,}"
    )

    print(
        f"Duration:      "
        f"{DURATION_MS} ms"
    )

    print(
        f"Input neurons: "
        f"{NUM_INPUT_NEURONS}"
    )

    print(
        f"Class 0:       "
        f"{int((dataset.labels == 0).sum())}"
    )

    print(
        f"Class 1:       "
        f"{int((dataset.labels == 1).sum())}"
    )

    return dataset.spikes


def simulate_flywire(
    graph,
    weights,
    task_spikes,
):
    print()
    print("=" * 70)
    print("REFERENCE: FLYWIRE")
    print("=" * 70)

    (
        _features,
        stats,
        runtime_seconds,
    ) = base.simulate_dataset(
        topology_name="FlyWire reference",
        graph=graph,
        weights=weights,
        task_spikes=task_spikes,
    )

    result = {
        "gain_scale": 1.0,
        "recurrent_spikes": int(
            stats["recurrent_spikes"]
        ),
        "active_neurons": int(
            stats["active_neurons"]
        ),
        "active_fraction": float(
            stats["active_fraction"]
        ),
        "edge_traversals": int(
            stats["edge_traversals"]
        ),
        "excitatory_traversals": int(
            stats["excitatory_traversals"]
        ),
        "inhibitory_traversals": int(
            stats["inhibitory_traversals"]
        ),
        "inhibitory_fraction": float(
            stats["inhibitory_fraction"]
        ),
        "runtime_seconds": float(
            runtime_seconds
        ),
    }

    print()
    print(
        f"Recurrent spikes: "
        f"{result['recurrent_spikes']:,}"
    )

    print(
        f"Active neurons:   "
        f"{result['active_neurons']:,}"
    )

    print(
        f"Active fraction:  "
        f"{result['active_fraction']:.6f}"
    )

    print(
        f"Runtime:          "
        f"{result['runtime_seconds']:.3f} s"
    )

    return result


def simulate_degree(
    graph,
    base_weights,
    task_spikes,
    gain_scale,
):
    print()
    print("-" * 70)
    print(
        f"Degree-preserved: "
        f"gain {gain_scale:.3f}x"
    )
    print("-" * 70)

    # CRITICAL:
    #
    # build_topology_weights() has already produced the base
    # degree-preserved edge weights.
    #
    # GLOBAL_GAIN inside simulate_dataset() is not used here
    # to perform calibration because the original benchmark
    # constructs the weights before simulation.
    #
    # Therefore the actual edge weights are explicitly scaled.
    scaled_weights = (
        base_weights.astype(
            np.float32,
            copy=True,
        )
        * np.float32(gain_scale)
    )

    (
        _features,
        stats,
        runtime_seconds,
    ) = base.simulate_dataset(
        topology_name="Degree-preserved",
        graph=graph,
        weights=scaled_weights,
        task_spikes=task_spikes,
    )

    result = {
        "gain_scale": float(
            gain_scale
        ),

        "recurrent_spikes": int(
            stats["recurrent_spikes"]
        ),

        "active_neurons": int(
            stats["active_neurons"]
        ),

        "active_fraction": float(
            stats["active_fraction"]
        ),

        "edge_traversals": int(
            stats["edge_traversals"]
        ),

        "excitatory_traversals": int(
            stats[
                "excitatory_traversals"
            ]
        ),

        "inhibitory_traversals": int(
            stats[
                "inhibitory_traversals"
            ]
        ),

        "inhibitory_fraction": float(
            stats[
                "inhibitory_fraction"
            ]
        ),

        "runtime_seconds": float(
            runtime_seconds
        ),
    }

    print()
    print(
        f"Recurrent spikes: "
        f"{result['recurrent_spikes']:,}"
    )

    print(
        f"Active neurons:   "
        f"{result['active_neurons']:,}"
    )

    print(
        f"Active fraction:  "
        f"{result['active_fraction']:.6f}"
    )

    print(
        f"Runtime:          "
        f"{result['runtime_seconds']:.3f} s"
    )

    return result


def main():
    set_global_seed(SEED)

    print("=" * 70)
    print("CORRECTED DEGREE-PRESERVED ACTIVITY MATCH CALIBRATION")
    print("=" * 70)

    print()
    print(
        "The degree weights are explicitly scaled for every "
        "gain value."
    )

    print()
    print(
        "FlyWire target will be simulated first."
    )

    print()
    print(
        "Corrected gain sweep:"
    )

    print(
        ", ".join(
            f"{gain:.3f}x"
            for gain in GAIN_GRID
        )
    )

    connectome = load_connectome()

    (
        flywire_graph,
        _naive_graph,
        degree_graph,
    ) = build_graphs(
        connectome
    )

    (
        flywire_weights,
        degree_weights,
    ) = build_weights(
        connectome,
        flywire_graph,
        degree_graph,
    )

    task_spikes = prepare_task()

    flywire_result = simulate_flywire(
        flywire_graph,
        flywire_weights,
        task_spikes,
    )

    target = flywire_result[
        "recurrent_spikes"
    ]

    print()
    print("=" * 70)
    print("TARGET ACTIVITY")
    print("=" * 70)

    print(
        f"FlyWire recurrent spikes: "
        f"{target:,}"
    )

    print()
    print("=" * 70)
    print("CORRECTED DEGREE-PRESERVED SWEEP")
    print("=" * 70)

    results = []

    for gain in GAIN_GRID:
        result = simulate_degree(
            degree_graph,
            degree_weights,
            task_spikes,
            gain,
        )

        recurrent = result[
            "recurrent_spikes"
        ]

        difference = (
            recurrent - target
        )

        relative_difference = (
            difference / target
        )

        result[
            "target_recurrent_spikes"
        ] = int(target)

        result[
            "difference_spikes"
        ] = int(difference)

        result[
            "relative_difference"
        ] = float(
            relative_difference
        )

        result[
            "absolute_relative_difference"
        ] = float(
            abs(relative_difference)
        )

        results.append(result)

        print()
        print(
            f"Gain {gain:.3f}x | "
            f"recurrent "
            f"{recurrent:,} | "
            f"relative "
            f"{relative_difference:+.3%}"
        )

    best = min(
        results,
        key=lambda result: (
            result[
                "absolute_relative_difference"
            ]
        ),
    )

    within_tolerance = (
        best[
            "absolute_relative_difference"
        ]
        <= TARGET_TOLERANCE
    )

    print()
    print("=" * 70)
    print("BEST ACTIVITY MATCH")
    print("=" * 70)

    print(
        f"FlyWire target:       "
        f"{target:,}"
    )

    print(
        f"Best degree gain:     "
        f"{best['gain_scale']:.3f}x"
    )

    print(
        f"Degree recurrent:     "
        f"{best['recurrent_spikes']:,}"
    )

    print(
        f"Absolute difference:  "
        f"{best['difference_spikes']:+,}"
    )

    print(
        f"Relative difference:  "
        f"{best['relative_difference']:+.3%}"
    )

    print(
        f"Within ±5% tolerance: "
        f"{within_tolerance}"
    )

    output = {
        "experiment": (
            "degree_preserved_activity_match_calibration_corrected"
        ),

        "seed": SEED,

        "num_samples": NUM_SAMPLES,

        "duration_ms": DURATION_MS,

        "num_input_neurons": (
            NUM_INPUT_NEURONS
        ),

        "calibration_method": (
            "explicit_degree_weight_scaling"
        ),

        "flywire_reference": (
            flywire_result
        ),

        "gain_grid": GAIN_GRID,

        "degree_preserved_results": (
            results
        ),

        "best_match": best,

        "target_tolerance": (
            TARGET_TOLERANCE
        ),

        "within_tolerance": (
            within_tolerance
        ),
    }

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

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
    print("=" * 70)
    print("CALIBRATION COMPLETE")
    print("=" * 70)

    print(
        f"Saved: {OUTPUT_FILE}"
    )


if __name__ == "__main__":
    main()
