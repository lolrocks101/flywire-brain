"""
connectome/test_stage4n_initiators.py

Stage 4N - Structural analysis of cascade initiators.

Question:
    What properties of a source neuron distinguish neurons that
    trigger large recurrent cascades from neurons whose activity
    dies out?

This stage analyzes the same deterministic 50-source sample used
in Stage 4M.

No simulation parameters are changed.

Measured structural properties:
    - total incoming synapses
    - total outgoing synapses
    - incoming edge count
    - outgoing edge count
    - ACH outgoing synapses
    - GABA outgoing synapses
    - GLUT outgoing synapses
    - DA/SER/OCT outgoing synapses
    - excitatory/inhibitory output ratio
    - primary cell type annotation

IMPORTANT:
    Structural correlation does not establish causation.
    This is an observational analysis of the FlyWire connectome.
"""

import csv
import gzip
import statistics
from collections import defaultdict

from connectome.full_nt_connectome import FullFAFBNTConnectome


CONNECTION_FILE = "data/flywire_test/connections_princeton.download"
CELL_TYPE_FILE = "data/flywire_test/consolidated_cell_types.download"

GAIN = 0.24555
NUM_SOURCES = 50

# Same deterministic source selection as Stage 4M.
def choose_sources(num_neurons):
    step = num_neurons / NUM_SOURCES
    return [
        min(int(i * step), num_neurons - 1)
        for i in range(NUM_SOURCES)
    ]


def load_structural_data(connection_file):
    """
    Build source-neuron structural statistics directly from the
    original FlyWire connection records.

    Raw records are intentionally used here so synapse counts are
    preserved exactly.
    """

    stats = defaultdict(
        lambda: {
            "in_synapses": 0,
            "out_synapses": 0,
            "in_edges": 0,
            "out_edges": 0,

            "ACH_in": 0,
            "ACH_out": 0,
            "GABA_in": 0,
            "GABA_out": 0,
            "GLUT_in": 0,
            "GLUT_out": 0,
            "DA_in": 0,
            "DA_out": 0,
            "SER_in": 0,
            "SER_out": 0,
            "OCT_in": 0,
            "OCT_out": 0,
        }
    )

    print("Reading raw connection records...")

    with gzip.open(
        connection_file,
        "rt",
        encoding="utf-8",
        newline="",
    ) as f:

        reader = csv.DictReader(f)

        for row in reader:

            pre = int(row["pre_root_id"])
            post = int(row["post_root_id"])
            syn = int(row["syn_count"])
            nt = row["nt_type"]

            stats[pre]["out_synapses"] += syn
            stats[pre]["out_edges"] += 1

            stats[post]["in_synapses"] += syn
            stats[post]["in_edges"] += 1

            stats[pre][f"{nt}_out"] += syn
            stats[post][f"{nt}_in"] += syn

    print(
        f"Structural statistics collected for "
        f"{len(stats):,} connected neurons."
    )

    return stats


def classify(total_spikes):

    if total_spikes == 1:
        return "ISOLATED"

    if total_spikes < 100:
        return "SMALL"

    if total_spikes < 1_000_000:
        return "LARGE"

    return "CASCADE"


def get_stage4m_results(connectome):
    """
    Re-run the exact Stage 4M experiment so this file remains
    self-contained and does not depend on an external result file.

    This uses the same model implementation and parameters.
    """

    import torch

    from brain.neuron import LIFParams
    from brain.synaptic_state import SynapticStateParams
    from brain.synaptic_nt_network import (
        FlyWireSynapticNTNetwork,
        SynapticNTNetworkParams,
    )

    neuron_params = LIFParams(
        tau_m=20.0,
        v_rest=0.0,
        v_threshold=1.0,
        v_reset=0.0,
        refractory_steps=2,
        dt=1.0,
        R=1.0,
    )

    synaptic_params = SynapticStateParams(
        ach_tau=5.0,
        glut_tau=5.0,
        gaba_tau=10.0,
        da_tau=100.0,
        ser_tau=100.0,
        oct_tau=100.0,
        dt=1.0,
    )

    network_params = SynapticNTNetworkParams(
        ach_gain=GAIN,
        gaba_gain=GAIN,
        glut_gain=GAIN,
        da_gain=0.0001,
        ser_gain=0.0001,
        oct_gain=0.0001,
    )

    sources = choose_sources(
        len(connectome.neuron_ids)
    )

    results = []

    for position, source_index in enumerate(
        sources,
        start=1,
    ):

        network = FlyWireSynapticNTNetwork(
            connectome=connectome,
            neuron_params=neuron_params,
            synaptic_state_params=synaptic_params,
            network_params=network_params,
            device="cpu",
        )

        network.reset_state()

        external = torch.zeros(
            network.num_neurons,
            dtype=torch.float32,
        )

        external[source_index] = 25.0

        total_spikes = 0
        unique_active = torch.zeros(
            network.num_neurons,
            dtype=torch.bool,
        )

        for step in range(200):

            current = (
                external
                if step == 0
                else None
            )

            spikes = network.step(current)

            spikes_cpu = spikes.detach().cpu()

            total_spikes += int(
                spikes_cpu.sum().item()
            )

            unique_active |= (
                spikes_cpu > 0
            )

        results.append(
            {
                "source_index": source_index,
                "root_id": connectome.root_id(
                    source_index
                ),
                "total_spikes": total_spikes,
                "unique_active": int(
                    unique_active.sum().item()
                ),
                "class": classify(total_spikes),
            }
        )

        print(
            f"[{position:02d}/{len(sources)}] "
            f"index={source_index:6d} "
            f"root={connectome.root_id(source_index)} "
            f"spikes={total_spikes:>10,} "
            f"{classify(total_spikes)}"
        )

    return results


def structural_row(root_id, stats):

    s = stats[root_id]

    excitatory = (
        s["ACH_out"]
        + s["GLUT_out"]
    )

    inhibitory = s["GABA_out"]

    modulatory = (
        s["DA_out"]
        + s["SER_out"]
        + s["OCT_out"]
    )

    if inhibitory > 0:
        ei_ratio = excitatory / inhibitory
    else:
        ei_ratio = float("inf")

    total_out = s["out_synapses"]

    if total_out > 0:
        exc_fraction = (
            excitatory / total_out
        )

        inh_fraction = (
            inhibitory / total_out
        )

        mod_fraction = (
            modulatory / total_out
        )
    else:
        exc_fraction = 0.0
        inh_fraction = 0.0
        mod_fraction = 0.0

    return {
        **s,
        "root_id": root_id,
        "ei_ratio": ei_ratio,
        "exc_fraction": exc_fraction,
        "inh_fraction": inh_fraction,
        "mod_fraction": mod_fraction,
    }


def mean(values):
    if not values:
        return 0.0
    return statistics.mean(values)


def median(values):
    if not values:
        return 0.0
    return statistics.median(values)


def print_group_statistics(name, rows):

    print()
    print("=" * 70)
    print(name)
    print("=" * 70)

    print(
        f"Sources: {len(rows)}"
    )

    metrics = [
        ("out_synapses", "Outgoing synapses"),
        ("in_synapses", "Incoming synapses"),
        ("out_edges", "Outgoing edges"),
        ("in_edges", "Incoming edges"),
        ("ACH_out", "ACH output"),
        ("GABA_out", "GABA output"),
        ("GLUT_out", "GLUT output"),
        ("DA_out", "DA output"),
        ("SER_out", "SER output"),
        ("OCT_out", "OCT output"),
        ("exc_fraction", "Excitatory fraction"),
        ("inh_fraction", "Inhibitory fraction"),
        ("mod_fraction", "Modulatory fraction"),
        ("ei_ratio", "E/I ratio"),
    ]

    for key, label in metrics:

        values = [
            r[key]
            for r in rows
            if r[key] != float("inf")
        ]

        if not values:
            continue

        print(
            f"{label:24s} "
            f"median={median(values):>12,.3f} "
            f"mean={mean(values):>12,.3f}"
        )


def compare_metric(cascade_rows, isolated_rows, key):

    c = [
        r[key]
        for r in cascade_rows
        if r[key] != float("inf")
    ]

    i = [
        r[key]
        for r in isolated_rows
        if r[key] != float("inf")
    ]

    if not c or not i:
        return None

    c_med = median(c)
    i_med = median(i)

    if i_med != 0:
        ratio = c_med / i_med
    else:
        ratio = float("inf")

    return c_med, i_med, ratio


def main():

    print("=" * 70)
    print("STAGE 4N - CASCADE INITIATOR STRUCTURAL ANALYSIS")
    print("=" * 70)

    print()
    print(
        f"Gain:              {GAIN}"
    )

    print(
        f"Source neurons:    {NUM_SOURCES}"
    )

    # ----------------------------------------------------------
    # Load connectome
    # ----------------------------------------------------------

    print()
    print(
        "Loading full FAFB connectome..."
    )

    connectome = FullFAFBNTConnectome(
        connection_file=CONNECTION_FILE,
        cell_type_file=CELL_TYPE_FILE,
    )

    connectome.build()

    print()
    print(
        f"Population: "
        f"{len(connectome.neuron_ids):,}"
    )

    # ----------------------------------------------------------
    # Structural analysis
    # ----------------------------------------------------------

    stats = load_structural_data(
        CONNECTION_FILE
    )

    # ----------------------------------------------------------
    # Reproduce Stage 4M
    # ----------------------------------------------------------

    print()
    print(
        "Reproducing Stage 4M source responses..."
    )

    results = get_stage4m_results(
        connectome
    )

    # ----------------------------------------------------------
    # Merge results
    # ----------------------------------------------------------

    rows = []

    for result in results:

        row = structural_row(
            result["root_id"],
            stats,
        )

        row.update(result)

        # Primary cell type.
        row["primary_type"] = (
            connectome.primary_types.get(
                result["root_id"],
                "<NO_ANNOTATION>",
            )
        )

        rows.append(row)

    cascade_rows = [
        r
        for r in rows
        if r["class"] == "CASCADE"
    ]

    isolated_rows = [
        r
        for r in rows
        if r["class"] == "ISOLATED"
    ]

    small_rows = [
        r
        for r in rows
        if r["class"] == "SMALL"
    ]

    # ----------------------------------------------------------
    # Group statistics
    # ----------------------------------------------------------

    print_group_statistics(
        "CASCADE SOURCES",
        cascade_rows,
    )

    print_group_statistics(
        "ISOLATED SOURCES",
        isolated_rows,
    )

    print_group_statistics(
        "SMALL SOURCES",
        small_rows,
    )

    # ----------------------------------------------------------
    # Direct comparison
    # ----------------------------------------------------------

    print()
    print("=" * 70)
    print("CASCADE vs ISOLATED")
    print("=" * 70)

    metrics = [
        ("out_synapses", "Outgoing synapses"),
        ("in_synapses", "Incoming synapses"),
        ("out_edges", "Outgoing edges"),
        ("in_edges", "Incoming edges"),
        ("ACH_out", "ACH output"),
        ("GABA_out", "GABA output"),
        ("GLUT_out", "GLUT output"),
        ("exc_fraction", "Excitatory fraction"),
        ("inh_fraction", "Inhibitory fraction"),
        ("ei_ratio", "E/I ratio"),
    ]

    for key, label in metrics:

        result = compare_metric(
            cascade_rows,
            isolated_rows,
            key,
        )

        if result is None:
            continue

        c_med, i_med, ratio = result

        print()
        print(
            f"{label}"
        )

        print(
            f"  cascade median:  {c_med:,.3f}"
        )

        print(
            f"  isolated median: {i_med:,.3f}"
        )

        print(
            f"  ratio:            {ratio:,.3f}"
        )

    # ----------------------------------------------------------
    # Rank sources by structural output
    # ----------------------------------------------------------

    print()
    print("=" * 70)
    print("TOP SOURCES BY OUTGOING SYNAPSES")
    print("=" * 70)

    ranked = sorted(
        rows,
        key=lambda r: r["out_synapses"],
        reverse=True,
    )

    print()
    print(
        f"{'Rank':>4} "
        f"{'Index':>7} "
        f"{'Class':>9} "
        f"{'OutSyn':>12} "
        f"{'OutEdges':>10} "
        f"{'E/I':>10}"
    )

    for rank, row in enumerate(
        ranked[:15],
        start=1,
    ):

        ei = row["ei_ratio"]

        if ei == float("inf"):
            ei_text = "INF"
        else:
            ei_text = f"{ei:.2f}"

        print(
            f"{rank:4d} "
            f"{row['source_index']:7d} "
            f"{row['class']:>9s} "
            f"{row['out_synapses']:12,} "
            f"{row['out_edges']:10,} "
            f"{ei_text:>10s}"
        )

    # ----------------------------------------------------------
    # Cascade source table
    # ----------------------------------------------------------

    print()
    print("=" * 70)
    print("CASCADE SOURCES")
    print("=" * 70)

    print()
    print(
        f"{'Index':>7} "
        f"{'Root ID':>22} "
        f"{'Spikes':>12} "
        f"{'Unique':>8} "
        f"{'OutSyn':>12} "
        f"{'OutEdges':>9}"
    )

    for row in sorted(
        cascade_rows,
        key=lambda r: r["total_spikes"],
        reverse=True,
    ):

        print(
            f"{row['source_index']:7d} "
            f"{row['root_id']:22d} "
            f"{row['total_spikes']:12,} "
            f"{row['unique_active']:8,} "
            f"{row['out_synapses']:12,} "
            f"{row['out_edges']:9,}"
        )

    # ----------------------------------------------------------
    # Cell type overview
    # ----------------------------------------------------------

    print()
    print("=" * 70)
    print("CELL-TYPE ANNOTATIONS")
    print("=" * 70)

    print()
    print(
        "Cascade source types:"
    )

    cascade_types = defaultdict(int)

    for row in cascade_rows:
        cascade_types[
            row["primary_type"]
        ] += 1

    for cell_type, count in sorted(
        cascade_types.items(),
        key=lambda x: (-x[1], x[0]),
    ):

        print(
            f"  {cell_type}: {count}"
        )

    print()
    print(
        "Isolated source types:"
    )

    isolated_types = defaultdict(int)

    for row in isolated_rows:
        isolated_types[
            row["primary_type"]
        ] += 1

    for cell_type, count in sorted(
        isolated_types.items(),
        key=lambda x: (-x[1], x[0]),
    ):

        print(
            f"  {cell_type}: {count}"
        )

    # ----------------------------------------------------------
    # Interpretation
    # ----------------------------------------------------------

    print()
    print("=" * 70)
    print("STAGE 4N INTERPRETATION")
    print("=" * 70)

    print()

    if cascade_rows and isolated_rows:

        out_cascade = median(
            r["out_synapses"]
            for r in cascade_rows
        )

        out_isolated = median(
            r["out_synapses"]
            for r in isolated_rows
        )

        edge_cascade = median(
            r["out_edges"]
            for r in cascade_rows
        )

        edge_isolated = median(
            r["out_edges"]
            for r in isolated_rows
        )

        print(
            "The sampled source neurons show "
            "clear dynamical heterogeneity."
        )

        print()

        print(
            f"Median outgoing synapses: "
            f"{out_cascade:,.0f} cascade vs "
            f"{out_isolated:,.0f} isolated"
        )

        print(
            f"Median outgoing edges: "
            f"{edge_cascade:,.0f} cascade vs "
            f"{edge_isolated:,.0f} isolated"
        )

        if out_cascade > out_isolated:

            print()
            print(
                "Cascade-producing sources tend to have "
                "greater outgoing structural strength "
                "in this sample."
            )

        else:

            print()
            print(
                "Outgoing synapse count alone does not "
                "explain cascade initiation in this sample."
            )

    print()
    print(
        "IMPORTANT:"
    )

    print(
        "These are observational structural comparisons."
    )

    print(
        "They do not prove that any individual structural "
        "feature causes a cascade."
    )

    print()
    print(
        "Stage 4N can be considered PASS only if the "
        "analysis completes without structural/data errors."
    )

    print()
    print("=" * 70)
    print("STAGE 4N TEST COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()