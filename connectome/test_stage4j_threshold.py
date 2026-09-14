"""
connectome/test_stage4j_threshold.py

Stage 4J - Ultra-fine critical threshold search.

Stage 4I established:

    0.2455 -> no propagation
    0.2460 -> massive cascade

Stage 4J resolves this boundary at 0.00005 gain
resolution.

Experiment:
    - Full FAFB v783 population
    - 139,144 neurons
    - Source neuron index 0
    - 25.0 current pulse for 1 ms
    - 200 ms simulation
    - Zero external input after pulse

IMPORTANT:
    The critical gain found here belongs to the current
    mathematical simulator. It is NOT a biological
    measurement of Drosophila synaptic strength.
"""

import time
import torch

from connectome.full_nt_connectome import FullFAFBNTConnectome
from brain.synaptic_nt_network import (
    FlyWireSynapticNTNetwork,
    SynapticNTNetworkParams,
)


CONNECTION_FILE = "data/flywire_test/connections_princeton.download"
CELL_TYPE_FILE = "data/flywire_test/consolidated_cell_types.download"

SOURCE_INDEX = 0
PULSE_CURRENT = 25.0
PULSE_DURATION = 1
SIMULATION_STEPS = 200

GAINS = (
    0.24550,
    0.24555,
    0.24560,
    0.24565,
    0.24570,
    0.24575,
    0.24580,
    0.24585,
    0.24590,
    0.24595,
    0.24600,
)


def run_experiment(connectome, gain):

    params = SynapticNTNetworkParams(
        ach_gain=gain,
        gaba_gain=gain,
        glut_gain=gain,
        da_gain=0.0001,
        ser_gain=0.0001,
        oct_gain=0.0001,
    )

    network = FlyWireSynapticNTNetwork(
        connectome=connectome,
        network_params=params,
        device="cpu",
    )

    network.reset_state()

    external_current = torch.zeros(
        network.num_neurons,
        dtype=torch.float32,
    )

    external_current[SOURCE_INDEX] = PULSE_CURRENT

    total_spikes = 0
    source_spikes = 0
    active_neurons_mask = torch.zeros(
        network.num_neurons,
        dtype=torch.bool,
    )

    peak_active = 0
    peak_timestep = 0
    first_downstream = None
    last_active = -1

    start = time.perf_counter()

    for step in range(SIMULATION_STEPS):

        if step < PULSE_DURATION:
            current = external_current
        else:
            current = None

        spikes = network.step(current)

        spikes_cpu = spikes.detach().cpu()

        spike_count = int(
            spikes_cpu.sum().item()
        )

        total_spikes += spike_count

        source_spikes += int(
            spikes_cpu[SOURCE_INDEX].item()
        )

        active_now = int(
            (spikes_cpu > 0).sum().item()
        )

        if active_now > peak_active:
            peak_active = active_now
            peak_timestep = step

        active_neurons_mask |= (
            spikes_cpu > 0
        )

        downstream_now = spikes_cpu.clone()
        downstream_now[SOURCE_INDEX] = 0

        downstream_count = int(
            downstream_now.sum().item()
        )

        if (
            downstream_count > 0
            and first_downstream is None
        ):
            first_downstream = step

        if active_now > 0:
            last_active = step

    elapsed = (
        time.perf_counter()
        - start
    )

    downstream_spikes = (
        total_spikes - source_spikes
    )

    active_neurons = int(
        active_neurons_mask.sum().item()
    )

    amplification = (
        downstream_spikes
        / max(source_spikes, 1)
    )

    return {
        "gain": gain,
        "total_spikes": total_spikes,
        "source_spikes": source_spikes,
        "downstream_spikes": downstream_spikes,
        "active_neurons": active_neurons,
        "peak_active": peak_active,
        "peak_timestep": peak_timestep,
        "first_downstream": first_downstream,
        "last_active": last_active,
        "amplification": amplification,
        "runtime": elapsed,
    }


def fmt(value):

    if value is None:
        return "NONE"

    return str(value)


def main():

    print("=" * 70)
    print("STAGE 4J - CRITICAL THRESHOLD SEARCH")
    print("=" * 70)
    print()

    print("Experiment:")
    print(f"  Source neuron index: {SOURCE_INDEX}")
    print(f"  Pulse current:       {PULSE_CURRENT}")
    print(f"  Pulse duration:      {PULSE_DURATION} ms")
    print(f"  Simulation:           {SIMULATION_STEPS} ms")
    print("  External input after pulse: ZERO")
    print()

    print("Gain resolution: 0.00005")
    print()

    print("Gain sweep:")

    print(
        "  "
        + ", ".join(
            f"{g:.5f}"
            for g in GAINS
        )
    )

    print()

    print("Loading full FAFB connectome...")

    connectome = FullFAFBNTConnectome(
        connection_file=CONNECTION_FILE,
        cell_type_file=CELL_TYPE_FILE,
    )

    build_start = time.perf_counter()

    connectome.build()

    build_time = (
        time.perf_counter()
        - build_start
    )

    print()

    print(
        f"Connectome build: "
        f"{build_time:.3f} s"
    )

    print(
        f"Population: "
        f"{len(connectome.neuron_ids):,}"
    )

    assert (
        len(connectome.neuron_ids)
        == 139144
    )

    print("Population check: PASS")

    results = []

    for gain in GAINS:

        print()
        print("=" * 70)
        print(f"GAIN {gain:.5f}")
        print("=" * 70)

        result = run_experiment(
            connectome,
            gain,
        )

        results.append(result)

        print(
            f"Total spikes:             "
            f"{result['total_spikes']:,}"
        )

        print(
            f"Downstream spikes:        "
            f"{result['downstream_spikes']:,}"
        )

        print(
            f"Active neurons:           "
            f"{result['active_neurons']:,}"
        )

        print(
            f"Peak active neurons:      "
            f"{result['peak_active']:,}"
        )

        print(
            f"First downstream spike:   "
            f"{fmt(result['first_downstream'])}"
        )

        print(
            f"Last active timestep:     "
            f"{result['last_active']} ms"
        )

        print(
            f"Amplification:            "
            f"{result['amplification']:,.1f}x"
        )

        print(
            f"Runtime:                  "
            f"{result['runtime']:.3f} s"
        )

    print()
    print("=" * 70)
    print("STAGE 4J SUMMARY")
    print("=" * 70)

    print(
        f"{'Gain':>9} "
        f"{'Total':>12} "
        f"{'Downstream':>14} "
        f"{'Active':>10} "
        f"{'Peak':>10} "
        f"{'First':>8} "
        f"{'Last':>8} "
        f"{'Amplification':>15}"
    )

    print("-" * 110)

    for result in results:

        print(
            f"{result['gain']:9.5f} "
            f"{result['total_spikes']:12,} "
            f"{result['downstream_spikes']:14,} "
            f"{result['active_neurons']:10,} "
            f"{result['peak_active']:10,} "
            f"{fmt(result['first_downstream']):>8} "
            f"{result['last_active']:8} "
            f"{result['amplification']:14,.1f}x"
        )

    propagation = [
        r
        for r in results
        if r["downstream_spikes"] > 0
    ]

    non_propagating = [
        r
        for r in results
        if r["downstream_spikes"] == 0
    ]

    print()
    print("=" * 70)
    print("STAGE 4J CRITICAL THRESHOLD")
    print("=" * 70)

    if propagation:

        first_propagating = propagation[0]

        print(
            f"Lowest propagating gain: "
            f"{first_propagating['gain']:.5f}"
        )

    if non_propagating:

        last_non_propagating = (
            non_propagating[-1]
        )

        print(
            f"Highest non-propagating gain: "
            f"{last_non_propagating['gain']:.5f}"
        )

    if propagation and non_propagating:

        low = last_non_propagating["gain"]
        high = first_propagating["gain"]

        print()

        print(
            f"Critical gain bracket: "
            f"{low:.5f} < g_c <= {high:.5f}"
        )

        print(
            f"Bracket width: "
            f"{high - low:.5f}"
        )

    print()
    print("Threshold criterion:")
    print(
        "  Propagation = at least one "
        "downstream spike"
    )

    print()
    print("NOTE:")
    print(
        "  This threshold describes the current"
    )
    print(
        "  simulator configuration only."
    )
    print(
        "  It is not a biological synaptic-strength"
    )
    print(
        "  measurement."
    )

    print()
    print("=" * 70)
    print("STAGE 4J TEST COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()