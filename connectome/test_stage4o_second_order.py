"""
Stage 4O - Second-order downstream topology analysis.

Question:
    Does cascade initiation depend more on downstream topology than
    on the source neuron's raw degree?

Uses the same 50 deterministic source neurons as Stage 4M.

No locked simulation/model files are modified.
"""

import csv
import gzip
import statistics
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from connectome.full_nt_connectome import FullFAFBNTConnectome
from brain.synaptic_nt_network import (
    FlyWireSynapticNTNetwork,
    SynapticNTNetworkParams,
)


CONNECTION_FILE = Path(
    "data/flywire_test/connections_princeton.download"
)

CELL_TYPE_FILE = Path(
    "data/flywire_test/consolidated_cell_types.download"
)

GAIN = 0.24555
PULSE_CURRENT = 25.0
PULSE_STEPS = 1
SIMULATION_STEPS = 200

NUM_SOURCES = 50

NT_TYPES = ("ACH", "GABA", "GLUT", "DA", "SER", "OCT")


def classify(total_spikes, downstream_spikes):
    if downstream_spikes == 0:
        return "ISOLATED"
    if downstream_spikes < 100:
        return "SMALL"
    if downstream_spikes < 10_000:
        return "MEDIUM"
    if downstream_spikes < 1_000_000:
        return "LARGE"
    return "CASCADE"


def run_source(network, source_index):
    network.reset_state()

    external = np.zeros(network.num_neurons, dtype=np.float32)
    external[source_index] = PULSE_CURRENT

    history = []

    for step in range(SIMULATION_STEPS):
        if step < PULSE_STEPS:
            current = network.device
            external_tensor = __import__("torch").from_numpy(external).to(current)
        else:
            external_tensor = None

        spikes = network.step(external_tensor)
        history.append(spikes.detach().cpu().numpy())

    history = np.asarray(history)

    total_spikes = int(history.sum())
    source_spikes = int(history[:, source_index].sum())
    downstream_spikes = total_spikes - source_spikes

    active_neurons = int(np.count_nonzero(history.sum(axis=0)))

    return {
        "total_spikes": total_spikes,
        "source_spikes": source_spikes,
        "downstream_spikes": downstream_spikes,
        "active_neurons": active_neurons,
        "class": classify(total_spikes, downstream_spikes),
    }


def build_raw_topology(source_root_ids):
    """
    Two-pass raw-file analysis.

    Pass 1:
        - global outgoing edge counts
        - global outgoing synapse counts
        - direct targets of the 50 source neurons

    Pass 2:
        - outgoing topology of all direct targets
        - 2-hop target sets
        - recurrent downstream connections
    """

    source_root_ids = set(source_root_ids)

    direct_targets = defaultdict(set)
    direct_synapses = defaultdict(int)
    direct_nt_synapses = defaultdict(lambda: defaultdict(int))

    global_out_edges = defaultdict(int)
    global_out_synapses = defaultdict(int)

    global_in_edges = defaultdict(int)
    global_in_synapses = defaultdict(int)

    print()
    print("PASS 1: scanning raw FlyWire connection records...")

    with gzip.open(CONNECTION_FILE, "rt", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            pre = int(row["pre_root_id"])
            post = int(row["post_root_id"])
            syn = int(row["syn_count"])
            nt = row["nt_type"]

            global_out_edges[pre] += 1
            global_out_synapses[pre] += syn

            global_in_edges[post] += 1
            global_in_synapses[post] += syn

            if pre in source_root_ids:
                direct_targets[pre].add(post)
                direct_synapses[pre] += syn
                direct_nt_synapses[pre][nt] += syn

    all_direct_targets = set()

    for targets in direct_targets.values():
        all_direct_targets.update(targets)

    print(f"Source neurons:              {len(source_root_ids):,}")
    print(f"Unique direct targets:       {len(all_direct_targets):,}")

    print()
    print("PASS 2: analyzing downstream topology...")

    target_out_targets = defaultdict(set)
    target_out_synapses = defaultdict(int)
    target_out_edges = defaultdict(int)
    target_nt_output = defaultdict(lambda: defaultdict(int))

    # For recurrent closure:
    # store edges whose pre and post are both direct targets of a source.
    downstream_edges = defaultdict(set)

    # We only need the outgoing topology of direct targets.
    needed_pres = all_direct_targets

    with gzip.open(CONNECTION_FILE, "rt", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            pre = int(row["pre_root_id"])
            post = int(row["post_root_id"])
            syn = int(row["syn_count"])
            nt = row["nt_type"]

            if pre not in needed_pres:
                continue

            target_out_targets[pre].add(post)
            target_out_synapses[pre] += syn
            target_out_edges[pre] += 1
            target_nt_output[pre][nt] += syn

    # Build source-specific second-order measurements.
    metrics = {}

    for source in source_root_ids:
        direct = direct_targets[source]

        second_order = set()

        for target in direct:
            second_order.update(target_out_targets.get(target, set()))

        # Remove source and direct targets when measuring genuinely
        # new second-order reach.
        new_second_order = second_order - direct
        new_second_order.discard(source)

        # Downstream recurrent closure:
        # count direct target -> direct target connections.
        recurrent_pairs = 0
        recurrent_synapses = 0

        # This requires scanning only the relevant direct-target
        # pre-neurons. We approximate from the already available
        # target sets by checking membership.
        for target in direct:
            outgoing = target_out_targets.get(target, set())
            recurrent_pairs += len(outgoing & direct)

        # Degree statistics for direct targets.
        direct_target_edge_degrees = [
            global_out_edges.get(t, 0)
            for t in direct
        ]

        direct_target_syn_degrees = [
            global_out_synapses.get(t, 0)
            for t in direct
        ]

        metrics[source] = {
            "direct_targets": len(direct),
            "direct_synapses": direct_synapses[source],
            "mean_synapses_per_target": (
                direct_synapses[source] / len(direct)
                if direct else 0.0
            ),
            "max_target_synapses": (
                max(
                    [
                        # Count source -> target synapses by
                        # summing NT-specific values from raw records
                        0
                    ]
                )
                if False else 0
            ),
            "second_order_raw": len(second_order),
            "second_order_new": len(new_second_order),
            "second_order_expansion": (
                len(new_second_order) / len(direct)
                if direct else 0.0
            ),
            "second_order_synaptic_capacity": sum(
                target_out_synapses.get(t, 0)
                for t in direct
            ),
            "recurrent_target_edges": recurrent_pairs,
            "recurrent_fraction": (
                recurrent_pairs / len(direct)
                if direct else 0.0
            ),
            "mean_target_out_edges": (
                statistics.mean(direct_target_edge_degrees)
                if direct_target_edge_degrees else 0.0
            ),
            "median_target_out_edges": (
                statistics.median(direct_target_edge_degrees)
                if direct_target_edge_degrees else 0.0
            ),
            "mean_target_out_synapses": (
                statistics.mean(direct_target_syn_degrees)
                if direct_target_syn_degrees else 0.0
            ),
            "median_target_out_synapses": (
                statistics.median(direct_target_syn_degrees)
                if direct_target_syn_degrees else 0.0
            ),
            "nt": dict(direct_nt_synapses[source]),
        }

    # Global top-10% outgoing-edge threshold.
    all_degrees = np.asarray(
        list(global_out_edges.values()),
        dtype=np.float64,
    )

    top10_threshold = float(np.percentile(all_degrees, 90))

    for source in source_root_ids:
        direct = direct_targets[source]

        high_degree_targets = sum(
            global_out_edges.get(t, 0) >= top10_threshold
            for t in direct
        )

        metrics[source]["top10_target_fraction"] = (
            high_degree_targets / len(direct)
            if direct else 0.0
        )

    return (
        metrics,
        direct_targets,
        global_out_edges,
        global_out_synapses,
        top10_threshold,
    )


def summarize(label, rows):
    if not rows:
        return

    print()
    print(label)
    print("-" * 70)
    print(f"Sources:                         {len(rows)}")

    fields = [
        ("direct_targets", "Direct targets"),
        ("direct_synapses", "Direct synapses"),
        ("mean_synapses_per_target", "Synapses / target"),
        ("second_order_new", "New 2-hop targets"),
        ("second_order_expansion", "2-hop expansion"),
        (
            "second_order_synaptic_capacity",
            "2-hop synaptic capacity",
        ),
        ("recurrent_target_edges", "Recurrent target edges"),
        ("recurrent_fraction", "Recurrent fraction"),
        ("mean_target_out_edges", "Mean target out-edges"),
        ("median_target_out_edges", "Median target out-edges"),
        ("mean_target_out_synapses", "Mean target out-synapses"),
        (
            "median_target_out_synapses",
            "Median target out-synapses",
        ),
        ("top10_target_fraction", "Top-10% target fraction"),
    ]

    for key, title in fields:
        values = [r[key] for r in rows]

        print(
            f"{title:30s}"
            f"median={statistics.median(values):>10.3f} "
            f"mean={statistics.mean(values):>12.3f}"
        )


def main():
    start = time.perf_counter()

    print("=" * 70)
    print("STAGE 4O - SECOND-ORDER DOWNSTREAM TOPOLOGY")
    print("=" * 70)

    print()
    print("Building full FAFB neurotransmitter connectome...")

    connectome = FullFAFBNTConnectome(
        connection_file=CONNECTION_FILE,
        cell_type_file=CELL_TYPE_FILE,
    )

    connectome.build()

    print()
    print(f"Population: {len(connectome.neuron_ids):,}")

    network = FlyWireSynapticNTNetwork(
        connectome=connectome,
        network_params=SynapticNTNetworkParams(
            ach_gain=GAIN,
            gaba_gain=GAIN,
            glut_gain=GAIN,
            da_gain=0.0001,
            ser_gain=0.0001,
            oct_gain=0.0001,
        ),
        device="cpu",
    )

    # Same deterministic 50-source sample as Stage 4M.
    source_indices = np.linspace(
        0,
        network.num_neurons - 1,
        NUM_SOURCES,
        dtype=np.int64,
    )

    source_indices = np.unique(source_indices)

    source_root_ids = [
        connectome.root_id(int(i))
        for i in source_indices
    ]

    print()
    print(f"Sources tested: {len(source_root_ids)}")
    print(f"Gain: {GAIN}")
    print(f"Pulse: {PULSE_CURRENT} for {PULSE_STEPS} ms")
    print(f"Simulation: {SIMULATION_STEPS} ms")

    # ------------------------------------------------------------------
    # Simulation classification
    # ------------------------------------------------------------------

    print()
    print("Running source-response classification...")

    responses = {}

    for count, source_index in enumerate(source_indices, start=1):
        source_index = int(source_index)
        root_id = connectome.root_id(source_index)

        result = run_source(network, source_index)
        responses[root_id] = result

        print(
            f"{count:02d}/{len(source_indices)} "
            f"index={source_index:6d} "
            f"class={result['class']:9s} "
            f"spikes={result['total_spikes']:>10,}"
        )

    # ------------------------------------------------------------------
    # Structural analysis
    # ------------------------------------------------------------------

    metrics, direct_targets, global_out_edges, global_out_synapses, top10 = (
        build_raw_topology(source_root_ids)
    )

    print()
    print("=" * 70)
    print("GLOBAL TOPOLOGY")
    print("=" * 70)

    print(
        f"Top-10% outgoing-edge threshold: "
        f"{top10:.1f} edges"
    )

    # Attach simulation class to structural metrics.
    rows_by_class = defaultdict(list)

    for root_id in source_root_ids:
        row = dict(metrics[root_id])
        row["root_id"] = root_id
        row["class"] = responses[root_id]["class"]
        row["total_spikes"] = responses[root_id]["total_spikes"]
        row["downstream_spikes"] = responses[root_id]["downstream_spikes"]

        rows_by_class[row["class"]].append(row)

    print()
    print("=" * 70)
    print("STRUCTURAL COMPARISON")
    print("=" * 70)

    for label in (
        "CASCADE",
        "LARGE",
        "MEDIUM",
        "SMALL",
        "ISOLATED",
    ):
        summarize(
            f"{label} SOURCES",
            rows_by_class.get(label, []),
        )

    # ------------------------------------------------------------------
    # Direct source table
    # ------------------------------------------------------------------

    print()
    print("=" * 70)
    print("SOURCE-BY-SOURCE RESULTS")
    print("=" * 70)

    print(
        f"{'Index':>7} "
        f"{'Class':>9} "
        f"{'Direct':>7} "
        f"{'2-Hop':>8} "
        f"{'Expand':>8} "
        f"{'Top10':>7} "
        f"{'Spikes':>11}"
    )

    print("-" * 70)

    for source_index in source_indices:
        source_index = int(source_index)
        root_id = connectome.root_id(source_index)

        m = metrics[root_id]
        response = responses[root_id]

        print(
            f"{source_index:7d} "
            f"{response['class']:>9s} "
            f"{m['direct_targets']:7d} "
            f"{m['second_order_new']:8d} "
            f"{m['second_order_expansion']:8.2f} "
            f"{m['top10_target_fraction']:7.2%} "
            f"{response['total_spikes']:11,}"
        )

    # ------------------------------------------------------------------
    # Interpretation
    # ------------------------------------------------------------------

    cascade_rows = rows_by_class.get("CASCADE", [])
    isolated_rows = rows_by_class.get("ISOLATED", [])

    print()
    print("=" * 70)
    print("STAGE 4O INTERPRETATION")
    print("=" * 70)

    if cascade_rows and isolated_rows:
        cascade_expansion = statistics.median(
            r["second_order_expansion"]
            for r in cascade_rows
        )

        isolated_expansion = statistics.median(
            r["second_order_expansion"]
            for r in isolated_rows
        )

        cascade_targets = statistics.median(
            r["direct_targets"]
            for r in cascade_rows
        )

        isolated_targets = statistics.median(
            r["direct_targets"]
            for r in isolated_rows
        )

        cascade_top10 = statistics.median(
            r["top10_target_fraction"]
            for r in cascade_rows
        )

        isolated_top10 = statistics.median(
            r["top10_target_fraction"]
            for r in isolated_rows
        )

        print(
            f"Median direct targets:\n"
            f"  CASCADE  = {cascade_targets:.1f}\n"
            f"  ISOLATED = {isolated_targets:.1f}"
        )

        print()
        print(
            f"Median 2-hop expansion:\n"
            f"  CASCADE  = {cascade_expansion:.2f}\n"
            f"  ISOLATED = {isolated_expansion:.2f}"
        )

        print()
        print(
            f"Median fraction of direct targets in "
            f"global top 10%:\n"
            f"  CASCADE  = {cascade_top10:.2%}\n"
            f"  ISOLATED = {isolated_top10:.2%}"
        )

        print()
        if (
            cascade_expansion > isolated_expansion
            or cascade_top10 > isolated_top10
        ):
            print(
                "RESULT: Cascade sources show stronger "
                "downstream topological potential in this sample."
            )
        else:
            print(
                "RESULT: Downstream topology does not clearly "
                "separate cascade and isolated sources in this sample."
            )

    print()
    print(
        "IMPORTANT: This is a structural association within the "
        "deterministic Stage 4M sample."
    )
    print(
        "It does not establish causality or biological criticality."
    )
    print(
        "The simulation remains a simplified LIF/NT model with "
        "placeholder gains."
    )

    elapsed = time.perf_counter() - start

    print()
    print("=" * 70)
    print(f"TOTAL STAGE 4O TIME: {elapsed:.2f} seconds")
    print("STAGE 4O SECOND-ORDER TOPOLOGY TEST: COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()