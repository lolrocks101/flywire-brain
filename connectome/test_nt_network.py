"""
connectome/test_nt_network.py

Stage 3E integration test:

    FlyWire NT-specific CSR matrices
                +
         Stage 2 LIF neurons
                =
     neurotransmitter-aware network
"""

import time

import numpy as np
import torch

from brain.neuron import LIFParams
from brain.nt_network import (
    FlyWireNTNetwork,
    NTNetworkParams,
)
from connectome.nt_connectome import (
    NeurotransmitterConnectome,
)


CONNECTION_FILE = (
    "data/flywire_test/connections_princeton.download"
)


def main():
    print("=" * 70)
    print("STAGE 3E - NEUROTRANSMITTER-AWARE LIF NETWORK")
    print("=" * 70)

    # ---------------------------------------------------------------
    # Build NT connectome
    # ---------------------------------------------------------------

    print("\nLoading neurotransmitter connectome...")

    t0 = time.perf_counter()

    connectome = NeurotransmitterConnectome(
        CONNECTION_FILE
    )

    connectome.build()

    build_time = time.perf_counter() - t0

    print(
        f"Connectome build time: "
        f"{build_time:.2f} s"
    )

    # ---------------------------------------------------------------
    # Create network
    # ---------------------------------------------------------------

    print("\nCreating NT-aware LIF network...")

    network = FlyWireNTNetwork(
        connectome=connectome,
        neuron_params=LIFParams(
            tau_m=20.0,
            v_rest=0.0,
            v_threshold=1.0,
            v_reset=0.0,
            refractory_steps=2,
            dt=1.0,
            R=1.0,
        ),
        network_params=NTNetworkParams(
            ach_gain=0.001,
            gaba_gain=0.001,
            glut_gain=0.001,
            da_gain=0.0001,
            ser_gain=0.0001,
            oct_gain=0.0001,
        ),
        device="cpu",
    )

    print(
        f"Network neurons: "
        f"{network.num_neurons:,}"
    )

    # ---------------------------------------------------------------
    # Test 1: zero input
    # ---------------------------------------------------------------

    print("\nTest 1: zero input")

    network.reset_state()

    zero_current = torch.zeros(
        network.num_neurons,
        dtype=torch.float32,
    )

    spikes = network.step(zero_current)

    assert spikes.shape == (
        network.num_neurons,
    )

    assert spikes.sum().item() == 0

    print(
        "Zero-input spikes:",
        int(spikes.sum().item()),
    )

    print("PASS")

    # ---------------------------------------------------------------
    # Test 2: force source neuron
    # ---------------------------------------------------------------

    print("\nTest 2: forced source neuron")

    network.reset_state()

    source_index = 0

    external_current = torch.zeros(
        network.num_neurons,
        dtype=torch.float32,
    )

    external_current[source_index] = 25.0

    spikes = network.step(
        external_current
    )

    assert spikes[source_index].item() == 1.0

    print(
        "Source neuron index:",
        source_index,
    )

    print("Source spiked: True")
    print("PASS")

    # ---------------------------------------------------------------
    # Test 3: inspect all six NT channels
    # ---------------------------------------------------------------

    print("\nTest 3: neurotransmitter propagation")

    currents = network.synaptic_currents()

    for nt in network.nt_types:
        current = currents[nt]

        assert current.shape == (
            network.num_neurons,
        )

        assert current.dtype == torch.float32

        active = int(
            torch.count_nonzero(current).item()
        )

        total = float(
            current.sum().item()
        )

        print(
            f"{nt:5s}: "
            f"active targets={active:,} "
            f"total weighted input={total:.6f}"
        )

    print("All six channels: PASS")

    # ---------------------------------------------------------------
    # Test 4: verify net current
    # ---------------------------------------------------------------

    print("\nTest 4: net synaptic current")

    net_current = network.synaptic_current()

    assert net_current.shape == (
        network.num_neurons,
    )

    assert net_current.dtype == torch.float32

    print(
        "Net current min:",
        float(net_current.min().item()),
    )

    print(
        "Net current max:",
        float(net_current.max().item()),
    )

    print(
        "Net current sum:",
        float(net_current.sum().item()),
    )

    print("PASS")

    # ---------------------------------------------------------------
    # Test 5: recurrent step
    # ---------------------------------------------------------------

    print("\nTest 5: recurrent network step")

    zero_current = torch.zeros(
        network.num_neurons,
        dtype=torch.float32,
    )

    t0 = time.perf_counter()

    new_spikes = network.step(
        zero_current
    )

    step_time = time.perf_counter() - t0

    print(
        "Network step time:",
        f"{step_time * 1000:.3f} ms",
    )

    print(
        "Output spikes:",
        int(new_spikes.sum().item()),
    )

    assert new_spikes.shape == (
        network.num_neurons,
    )

    print("PASS")

    # ---------------------------------------------------------------
    # Test 6: 100-step simulation
    # ---------------------------------------------------------------

    print(
        "\nTest 6: 100-step full-network simulation"
    )

    network.reset_state()

    external_current = torch.zeros(
        network.num_neurons,
        dtype=torch.float32,
    )

    external_current[source_index] = 25.0

    t0 = time.perf_counter()

    spike_history = network.run(
        steps=100,
        external_current=external_current,
    )

    simulation_time = (
        time.perf_counter() - t0
    )

    total_spikes = int(
        spike_history.sum().item()
    )

    print(
        "Spike history shape:",
        tuple(spike_history.shape),
    )

    print(
        "Total spikes:",
        total_spikes,
    )

    print(
        "Simulation time:",
        f"{simulation_time:.3f} s",
    )

    print(
        "Average timestep:",
        f"{simulation_time / 100 * 1000:.3f} ms",
    )

    assert spike_history.shape == (
        100,
        network.num_neurons,
    )

    print("PASS")

    print()
    print("=" * 70)
    print("STAGE 3E NETWORK TEST: PASS")
    print("=" * 70)


if __name__ == "__main__":
    main()
