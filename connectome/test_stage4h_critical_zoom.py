"""
connectome/test_stage4h_critical_zoom.py

Stage 4H - Critical gain zoom.

Stage 4G found:
    gain 0.20 -> isolated response
    gain 0.25 -> massive recurrent cascade

This experiment zooms into that transition.

Experiment:
    - Full FAFB v783 population
    - 139,144 neurons
    - Source neuron index 0
    - 25.0 current pulse for 1 ms
    - 200 ms simulation
    - Zero external input after pulse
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
    0.200,
    0.205,
    0.210,
    0.215,
    0.220,
    0.225,
    0.230,
    0.235,
    0.240,
    0.245,
    0.250,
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
        history.append(spikes.detach().cpu())

    elapsed = time.perf_counter() - start

    history = torch.stack(history)

    active_counts = (history > 0).sum(dim=1)

    total_spikes = int(history.sum().item())
    source_spikes = int(
        history[:, SOURCE_INDEX].sum().item()
    )
    downstream_spikes = total_spikes - source_spikes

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
            downstream_positions[:, 0].min().item()
        )
    else:
        first_downstream = None

    final_active = int(
        active_counts[-1].item()
    )

    return {
        "gain": gain,
        "total_spikes": total_spikes,
        "source_spikes": source_spikes,
        "downstream_spikes": downstream_spikes,
        "active_neurons": active_neurons,
        "peak_active": peak_active,
        "peak_timestep": peak_timestep,
        "final_active": final_active,
        "first_downstream": first_downstream,
        "runtime": elapsed,
    }


def fmt(value):
    if value is None:
        return "NONE"
    return str(value)


def main():
    print("=" * 70)
    print("STAGE 4H - CRITICAL GAIN ZOOM")
    print("=" * 70)
    print()

    print("Experiment:")
    print(f"  Source neuron index: {SOURCE_INDEX}")
    print(f"  Pulse current:       {PULSE_CURRENT}")
    print(f"  Pulse duration:      {PULSE_DURATION} ms")
    print(f"  Simulation:           {SIMULATION_STEPS} ms")
    print("  External input after pulse: ZERO")
    print()

    print("Fine gain sweep:")
    print("  " + ", ".join(f"{g:.3f}" for g in GAINS))
    print()

    print("Loading full FAFB connectome...")

    connectome = FullFAFBNTConnectome(
        connection_file=CONNECTION_FILE,
        cell_type_file=CELL_TYPE_FILE,
    )

    build_start = time.perf_counter()

    connectome.build()

    build_time = time.perf_counter() - build_start

    print()
    print(f"Connectome build: {build_time:.3f} s")
    print(f"Population: {len(connectome.neuron_ids):,}")

    assert len(connectome.neuron_ids) == 139144

    print("Population check: PASS")

    results = []

    for gain in GAINS:
        print()
        print("=" * 70)
        print(f"GAIN {gain:.3f}")
        print("=" * 70)

        result = run_experiment(
            connectome,
            gain,
        )

        results.append(result)

        print(f"Total spikes:             {result['total_spikes']:,}")
        print(f"Source spikes:            {result['source_spikes']:,}")
        print(f"Downstream spikes:        {result['downstream_spikes']:,}")
        print(f"Active neurons:           {result['active_neurons']:,}")
        print(f"Peak active neurons:      {result['peak_active']:,}")
        print(f"Peak activity timestep:   {result['peak_timestep']} ms")
        print(f"Final active neurons:     {result['final_active']:,}")
        print(
            f"First downstream spike:   "
            f"{fmt(result['first_downstream'])}"
        )
        print(f"Runtime:                  {result['runtime']:.3f} s")

    print()
    print("=" * 70)
    print("STAGE 4H SUMMARY")
    print("=" * 70)

    print(
        f"{'Gain':>7} "
        f"{'Total':>12} "
        f"{'Downstream':>14} "
        f"{'Active':>10} "
        f"{'Peak':>10} "
        f"{'First down':>12} "
        f"{'Final active':>13}"
    )

    print("-" * 95)

    for result in results:
        print(
            f"{result['gain']:7.3f} "
            f"{result['total_spikes']:12,} "
            f"{result['downstream_spikes']:14,} "
            f"{result['active_neurons']:10,} "
            f"{result['peak_active']:10,} "
            f"{fmt(result['first_downstream']):>12} "
            f"{result['final_active']:13,}"
        )

    print()
    print("=" * 70)
    print("STAGE 4H ANALYSIS")
    print("=" * 70)

    propagation = [
        r for r in results
        if r["downstream_spikes"] > 0
    ]

    if propagation:
        first = propagation[0]

        print(
            f"First propagation gain: "
            f"{first['gain']:.3f}"
        )

        print(
            f"First propagation downstream spikes: "
            f"{first['downstream_spikes']:,}"
        )

    else:
        print("No propagation observed.")

    print()

    bounded = [
        r for r in results
        if r["total_spikes"] < 1000
    ]

    if bounded:
        last_bounded = bounded[-1]

        print(
            f"Highest gain remaining below "
            f"1,000 total spikes: "
            f"{last_bounded['gain']:.3f}"
        )

    print()

    cascades = [
        r for r in results
        if r["total_spikes"] > 1_000_000
    ]

    if cascades:
        first_cascade = cascades[0]

        print(
            f"First gain exceeding "
            f"1,000,000 total spikes: "
            f"{first_cascade['gain']:.3f}"
        )

    print()

    print("Critical region is bracketed by the")
    print("highest non-propagating gain and the")
    print("lowest propagating gain.")
    print()

    print("NOTE:")
    print("  Gains are model parameters, not biological")
    print("  measurements. This experiment characterizes")
    print("  the dynamics of the current simulator.")
    print()

    print("=" * 70)
    print("STAGE 4H TEST COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()