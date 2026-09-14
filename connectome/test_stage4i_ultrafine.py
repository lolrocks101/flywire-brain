"""
connectome/test_stage4i_ultrafine.py

Stage 4I - Ultra-fine critical regime characterization.

Stage 4H established:

    0.245 -> no downstream propagation
    0.250 -> massive recurrent cascade

Stage 4I performs a finer sweep across this boundary.

Measurements:
    - total spikes
    - downstream spikes
    - active neurons
    - peak simultaneously active neurons
    - first downstream spike
    - final active neurons
    - cascade amplification

Experiment:
    - Full FAFB v783 population
    - 139,144 neurons
    - Source neuron index 0
    - 25.0 current pulse for 1 ms
    - 200 ms simulation
    - Zero external input after pulse

IMPORTANT:
    Synaptic gains are simulation parameters, not biological measurements.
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
    0.2450,
    0.2455,
    0.2460,
    0.2465,
    0.2470,
    0.2475,
    0.2480,
    0.2485,
    0.2490,
    0.2495,
    0.2500,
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

    history = []

    start = time.perf_counter()

    for step in range(SIMULATION_STEPS):

        if step < PULSE_DURATION:
            current = external_current
        else:
            current = None

        spikes = network.step(current)

        history.append(
            spikes.detach().cpu()
        )

    elapsed = time.perf_counter() - start

    history = torch.stack(history)

    active_counts = (history > 0).sum(dim=1)

    total_spikes = int(
        history.sum().item()
    )

    source_spikes = int(
        history[:, SOURCE_INDEX].sum().item()
    )

    downstream_spikes = (
        total_spikes - source_spikes
    )

    active_neurons = int(
        (history.sum(dim=0) > 0).sum().item()
    )

    peak_active = int(
        active_counts.max().item()
    )

    peak_timestep = int(
        active_counts.argmax().item()
    )

    downstream_mask = history.clone()

    downstream_mask[:, SOURCE_INDEX] = 0

    downstream_positions = torch.nonzero(
        downstream_mask > 0,
        as_tuple=False,
    )

    if len(downstream_positions) > 0:

        first_downstream = int(
            downstream_positions[:, 0]
            .min()
            .item()
        )

        last_active = int(
            downstream_positions[:, 0]
            .max()
            .item()
        )

    else:

        first_downstream = None

        active_positions = torch.nonzero(
            history > 0,
            as_tuple=False,
        )

        if len(active_positions) > 0:

            last_active = int(
                active_positions[:, 0]
                .max()
                .item()
            )

        else:

            last_active = -1

    final_active = int(
        active_counts[-1].item()
    )

    if downstream_spikes > 0:

        amplification = (
            downstream_spikes
            / max(source_spikes, 1)
        )

    else:

        amplification = 0.0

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
        "final_active": final_active,
        "amplification": amplification,
        "runtime": elapsed,
    }


def fmt(value):

    if value is None:
        return "NONE"

    return str(value)


def main():

    print("=" * 70)
    print("STAGE 4I - ULTRA-FINE CRITICAL SWEEP")
    print("=" * 70)
    print()

    print("Experiment:")
    print(f"  Source neuron index: {SOURCE_INDEX}")
    print(f"  Pulse current:       {PULSE_CURRENT}")
    print(f"  Pulse duration:      {PULSE_DURATION} ms")
    print(f"  Simulation:           {SIMULATION_STEPS} ms")
    print("  External input after pulse: ZERO")
    print()

    print("Ultra-fine gain sweep:")

    print(
        "  "
        + ", ".join(
            f"{g:.4f}"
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

    assert len(
        connectome.neuron_ids
    ) == 139144

    print("Population check: PASS")

    results = []

    for gain in GAINS:

        print()
        print("=" * 70)
        print(f"GAIN {gain:.4f}")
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
            f"Final active neurons:     "
            f"{result['final_active']:,}"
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
    print("STAGE 4I SUMMARY")
    print("=" * 70)

    print(
        f"{'Gain':>8} "
        f"{'Total':>12} "
        f"{'Downstream':>14} "
        f"{'Active':>10} "
        f"{'Peak':>10} "
        f"{'First':>8} "
        f"{'Final':>10} "
        f"{'Amplification':>15}"
    )

    print("-" * 105)

    for result in results:

        print(
            f"{result['gain']:8.4f} "
            f"{result['total_spikes']:12,} "
            f"{result['downstream_spikes']:14,} "
            f"{result['active_neurons']:10,} "
            f"{result['peak_active']:10,} "
            f"{fmt(result['first_downstream']):>8} "
            f"{result['final_active']:10,} "
            f"{result['amplification']:14,.1f}x"
        )

    print()
    print("=" * 70)
    print("STAGE 4I CRITICAL BOUNDARY")
    print("=" * 70)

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

    if propagation:

        first_propagating = propagation[0]

        print(
            f"Lowest propagating gain: "
            f"{first_propagating['gain']:.4f}"
        )

    if non_propagating:

        last_non_propagating = non_propagating[-1]

        print(
            f"Highest non-propagating gain: "
            f"{last_non_propagating['gain']:.4f}"
        )

    if propagation and non_propagating:

        low = last_non_propagating["gain"]
        high = first_propagating["gain"]

        print()
        print(
            f"Critical gain bracket: "
            f"{low:.4f} < g_c <= {high:.4f}"
        )

        print(
            f"Bracket width: "
            f"{high - low:.4f}"
        )

    print()
    print("=" * 70)
    print("STAGE 4I INTERPRETATION")
    print("=" * 70)

    print(
        "The experiment measures how a single pulse"
    )

    print(
        "transitions from an isolated response into"
    )

    print(
        "large-scale recurrent activity as synaptic"
    )

    print(
        "gain is increased."
    )

    print()

    print(
        "This is a dynamical characterization of the"
    )

    print(
        "current simulator, not a biological estimate"
    )

    print(
        "of real Drosophila synaptic strength."
    )

    print()

    print("=" * 70)
    print("STAGE 4I TEST COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()