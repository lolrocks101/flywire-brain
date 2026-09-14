"""
connectome/test_stage4m_avalanches.py

Stage 4M - Avalanche / cascade statistics.

Uses the baseline Stage 4D model and measures the response
to single-neuron pulses across many source neurons.

Baseline parameters:
    tau_m = 20 ms
    ACH/GLUT tau = 5 ms
    GABA tau = 10 ms
    refractory = 2 steps
    gain = 0.24555

For each source neuron:
    - deliver a 25-unit current pulse for 1 ms
    - simulate 200 ms
    - measure total spikes
    - unique neurons activated
    - peak simultaneously active neurons
    - cascade duration
    - first downstream spike

This is a dynamical characterization experiment.

It does NOT establish biological avalanche criticality.
"""

import time
import statistics

import torch

from connectome.full_nt_connectome import FullFAFBNTConnectome
from brain.neuron import LIFParams
from brain.synaptic_state import SynapticStateParams
from brain.synaptic_nt_network import (
    FlyWireSynapticNTNetwork,
    SynapticNTNetworkParams,
)


CONNECTION_FILE = "data/flywire_test/connections_princeton.download"
CELL_TYPE_FILE = "data/flywire_test/consolidated_cell_types.download"

NUM_NEURONS_EXPECTED = 139144

GAIN = 0.24555
PULSE = 25.0
PULSE_DURATION = 1
SIMULATION_STEPS = 200

# Deterministic sample spread across the entire population.
NUM_SOURCES = 50


def choose_sources(num_neurons):
    """
    Deterministic evenly distributed source indices.

    This avoids cherry-picking particular neurons.
    """
    if NUM_SOURCES >= num_neurons:
        return list(range(num_neurons))

    step = num_neurons / NUM_SOURCES

    return [
        min(
            int(i * step),
            num_neurons - 1,
        )
        for i in range(NUM_SOURCES)
    ]


def run_source(connectome, source_index):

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

    network = FlyWireSynapticNTNetwork(
        connectome=connectome,
        neuron_params=neuron_params,
        synaptic_state_params=synaptic_params,
        network_params=network_params,
        device="cpu",
    )

    network.reset_state()

    external_current = torch.zeros(
        network.num_neurons,
        dtype=torch.float32,
    )

    external_current[source_index] = PULSE

    total_spikes = 0
    source_spikes = 0

    active_mask = torch.zeros(
        network.num_neurons,
        dtype=torch.bool,
    )

    peak_active = 0
    first_downstream = None
    last_active = -1

    start = time.perf_counter()

    for step in range(SIMULATION_STEPS):

        current = (
            external_current
            if step < PULSE_DURATION
            else None
        )

        spikes = network.step(current)

        spikes_cpu = spikes.detach().cpu()

        spike_count = int(
            spikes_cpu.sum().item()
        )

        source_count = int(
            spikes_cpu[source_index].item()
        )

        downstream_count = (
            spike_count - source_count
        )

        total_spikes += spike_count
        source_spikes += source_count

        active_now = int(
            (spikes_cpu > 0).sum().item()
        )

        if active_now > peak_active:
            peak_active = active_now

        if active_now > 0:
            last_active = step

        active_mask |= (
            spikes_cpu > 0
        )

        if (
            downstream_count > 0
            and first_downstream is None
        ):
            first_downstream = step

    elapsed = time.perf_counter() - start

    return {
        "source_index": source_index,
        "source_root_id": connectome.root_id(source_index),
        "total_spikes": total_spikes,
        "source_spikes": source_spikes,
        "downstream_spikes": (
            total_spikes - source_spikes
        ),
        "unique_active": int(
            active_mask.sum().item()
        ),
        "peak_active": peak_active,
        "first_downstream": first_downstream,
        "last_active": last_active,
        "runtime": elapsed,
    }


def classify(result):

    downstream = result["downstream_spikes"]

    if downstream == 0:
        return "ISOLATED"

    if downstream < 100:
        return "SMALL"

    if downstream < 10000:
        return "MEDIUM"

    if downstream < 1000000:
        return "LARGE"

    return "CASCADE"


def main():

    print("=" * 70)
    print("STAGE 4M - AVALANCHE / CASCADE STATISTICS")
    print("=" * 70)

    print()
    print(f"Population:        {NUM_NEURONS_EXPECTED:,}")
    print(f"Gain:              {GAIN}")
    print(f"Pulse:             {PULSE}")
    print(f"Pulse duration:    {PULSE_DURATION} ms")
    print(f"Simulation:        {SIMULATION_STEPS} ms")
    print(f"Source neurons:    {NUM_SOURCES}")

    print()
    print("Loading full FAFB connectome...")

    connectome = FullFAFBNTConnectome(
        connection_file=CONNECTION_FILE,
        cell_type_file=CELL_TYPE_FILE,
    )

    start = time.perf_counter()

    connectome.build()

    build_time = (
        time.perf_counter()
        - start
    )

    assert (
        len(connectome.neuron_ids)
        == NUM_NEURONS_EXPECTED
    )

    print()
    print(
        f"Connectome build: "
        f"{build_time:.2f}s"
    )

    sources = choose_sources(
        len(connectome.neuron_ids)
    )

    print()
    print(
        f"Testing {len(sources)} source neurons..."
    )

    results = []

    for position, source_index in enumerate(
        sources,
        start=1,
    ):

        result = run_source(
            connectome,
            source_index,
        )

        result["class"] = classify(
            result
        )

        results.append(result)

        print(
            f"[{position:02d}/{len(sources)}] "
            f"index={source_index:6d} "
            f"root={result['source_root_id']} "
            f"spikes={result['total_spikes']:>10,} "
            f"unique={result['unique_active']:>7,} "
            f"peak={result['peak_active']:>6,} "
            f"{result['class']}"
        )

    # ----------------------------------------------------------
    # Statistics
    # ----------------------------------------------------------

    total_spikes = [
        r["total_spikes"]
        for r in results
    ]

    downstream_spikes = [
        r["downstream_spikes"]
        for r in results
    ]

    unique_active = [
        r["unique_active"]
        for r in results
    ]

    peak_active = [
        r["peak_active"]
        for r in results
    ]

    durations = [
        r["last_active"] + 1
        for r in results
    ]

    first_downstream = [
        r["first_downstream"]
        for r in results
        if r["first_downstream"] is not None
    ]

    isolated = sum(
        r["class"] == "ISOLATED"
        for r in results
    )

    small = sum(
        r["class"] == "SMALL"
        for r in results
    )

    medium = sum(
        r["class"] == "MEDIUM"
        for r in results
    )

    large = sum(
        r["class"] == "LARGE"
        for r in results
    )

    cascade = sum(
        r["class"] == "CASCADE"
        for r in results
    )

    print()
    print("=" * 70)
    print("STAGE 4M RESULTS")
    print("=" * 70)

    print()
    print(
        f"Source neurons tested: "
        f"{len(results)}"
    )

    print(
        f"Isolated:             "
        f"{isolated}"
    )

    print(
        f"Small:                "
        f"{small}"
    )

    print(
        f"Medium:               "
        f"{medium}"
    )

    print(
        f"Large:                "
        f"{large}"
    )

    print(
        f"Full cascades:        "
        f"{cascade}"
    )

    print()
    print("Total spike statistics:")

    print(
        f"  minimum:            "
        f"{min(total_spikes):,}"
    )

    print(
        f"  median:             "
        f"{statistics.median(total_spikes):,.1f}"
    )

    print(
        f"  maximum:            "
        f"{max(total_spikes):,}"
    )

    print(
        f"  mean:               "
        f"{statistics.mean(total_spikes):,.1f}"
    )

    print()
    print("Unique-neuron activation:")

    print(
        f"  minimum:            "
        f"{min(unique_active):,}"
    )

    print(
        f"  median:             "
        f"{statistics.median(unique_active):,.1f}"
    )

    print(
        f"  maximum:            "
        f"{max(unique_active):,}"
    )

    print()
    print("Peak simultaneous activity:")

    print(
        f"  minimum:            "
        f"{min(peak_active):,}"
    )

    print(
        f"  median:             "
        f"{statistics.median(peak_active):,.1f}"
    )

    print(
        f"  maximum:            "
        f"{max(peak_active):,}"
    )

    print()
    print("Cascade duration:")

    print(
        f"  minimum:            "
        f"{min(durations)} ms"
    )

    print(
        f"  median:             "
        f"{statistics.median(durations):.1f} ms"
    )

    print(
        f"  maximum:            "
        f"{max(durations)} ms"
    )

    if first_downstream:

        print()
        print("First downstream spike:")

        print(
            f"  minimum:            "
            f"{min(first_downstream)} ms"
        )

        print(
            f"  median:             "
            f"{statistics.median(first_downstream):.1f} ms"
        )

        print(
            f"  maximum:            "
            f"{max(first_downstream)} ms"
        )

    # ----------------------------------------------------------
    # Extremes
    # ----------------------------------------------------------

    largest = max(
        results,
        key=lambda r: r["total_spikes"],
    )

    smallest_active = min(
        (
            r
            for r in results
            if r["downstream_spikes"] > 0
        ),
        key=lambda r: r["total_spikes"],
        default=None,
    )

    print()
    print("=" * 70)
    print("EXTREME RESPONSES")
    print("=" * 70)

    print()
    print(
        "Largest response:"
    )

    print(
        f"  source index:       "
        f"{largest['source_index']}"
    )

    print(
        f"  root ID:             "
        f"{largest['source_root_id']}"
    )

    print(
        f"  total spikes:       "
        f"{largest['total_spikes']:,}"
    )

    print(
        f"  unique neurons:     "
        f"{largest['unique_active']:,}"
    )

    if smallest_active:

        print()
        print(
            "Smallest propagating response:"
        )

        print(
            f"  source index:       "
            f"{smallest_active['source_index']}"
        )

        print(
            f"  root ID:             "
            f"{smallest_active['source_root_id']}"
        )

        print(
            f"  total spikes:       "
            f"{smallest_active['total_spikes']:,}"
        )

        print(
            f"  unique neurons:     "
            f"{smallest_active['unique_active']:,}"
        )

    print()
    print("=" * 70)
    print("STAGE 4M INTERPRETATION")
    print("=" * 70)

    if cascade > 0:

        print()
        print(
            "Large recurrent cascades occur for "
            f"{cascade}/{len(results)} sampled sources."
        )

    if isolated > 0:

        print(
            f"{isolated}/{len(results)} sources remain isolated."
        )

    if cascade > 0 and isolated > 0:

        print()
        print(
            "The network therefore exhibits strong "
            "source-dependent response heterogeneity."
        )

        print(
            "A single global cascade size would not "
            "adequately describe this network."
        )

    elif cascade == len(results):

        print()
        print(
            "All sampled sources generated large cascades."
        )

    else:

        print()
        print(
            "No full cascades were observed in the "
            "sampled sources."
        )

    print()
    print(
        "IMPORTANT:"
    )

    print(
        "This experiment characterizes numerical network "
        "dynamics."
    )

    print(
        "It does not demonstrate biological criticality "
        "or power-law avalanche statistics."
    )

    print()
    print("=" * 70)
    print("STAGE 4M TEST COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()