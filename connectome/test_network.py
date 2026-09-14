"""
connectome/test_network.py

Stage 3C integration test:
FlyWire sparse connectome + Stage 2 LIF neurons.
"""

import time

import numpy as np
import torch

from brain.network import FlyWireNetwork
from brain.neuron import LIFParams
from connectome.sparse_connectome import SparseFlyWireConnectome


CONNECTION_FILE = (
    "data/flywire_test/connections_princeton.download"
)


def main():
    print("=" * 70)
    print("STAGE 3C - FLYWIRE CONNECTOME + LIF NETWORK")
    print("=" * 70)

    # ---------------------------------------------------------------
    # Load connectome
    # ---------------------------------------------------------------

    print("\nLoading sparse connectome...")

    t0 = time.perf_counter()

    connectome = SparseFlyWireConnectome(
        CONNECTION_FILE
    )

    connectome.build()

    load_time = time.perf_counter() - t0

    print(f"Neurons: {connectome.matrix.shape[0]:,}")
    print(f"Edges:   {connectome.matrix.nnz:,}")
    print(f"Load/build time: {load_time:.2f} s")

    # ---------------------------------------------------------------
    # Create network
    # ---------------------------------------------------------------

    print("\nCreating LIF network...")

    network = FlyWireNetwork(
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
        synaptic_gain=0.001,
        device="cpu",
    )

    print(f"Network neurons: {network.num_neurons:,}")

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

    assert spikes.shape == (network.num_neurons,)
    assert spikes.sum().item() == 0

    print("Zero-input spikes:", int(spikes.sum().item()))
    print("PASS")

    # ---------------------------------------------------------------
    # Test 2: force one source neuron to spike
    # ---------------------------------------------------------------

    print("\nTest 2: forced source neuron")

    network.reset_state()

    source_index = 0

    external_current = torch.zeros(
        network.num_neurons,
        dtype=torch.float32,
    )

    external_current[source_index] = 25.0

    spikes = network.step(external_current)

    source_spiked = spikes[source_index].item() == 1.0

    print("Source neuron index:", source_index)
    print("Source spiked:", source_spiked)

    assert source_spiked

    print("PASS")

    # ---------------------------------------------------------------
    # Test 3: connectome propagation
    # ---------------------------------------------------------------

    print("\nTest 3: connectome propagation")

    raw_current = connectome.propagate(
        network.spikes.detach().cpu().numpy()
    )

    active_targets = int(np.count_nonzero(raw_current))

    print(
        "Postsynaptic targets receiving signal:",
        active_targets,
    )

    print(
        "Total raw synaptic input:",
        float(raw_current.sum()),
    )

    assert raw_current.shape == (
        network.num_neurons,
    )

    print("PASS")

    # ---------------------------------------------------------------
    # Test 4: one recurrent network step
    # ---------------------------------------------------------------

    print("\nTest 4: recurrent network step")

    zero_current = torch.zeros(
        network.num_neurons,
        dtype=torch.float32,
    )

    t0 = time.perf_counter()

    propagated_spikes = network.step(zero_current)

    step_time = time.perf_counter() - t0

    print(
        "Network step time:",
        f"{step_time * 1000:.3f} ms",
    )

    print(
        "Output spikes:",
        int(propagated_spikes.sum().item()),
    )

    assert propagated_spikes.shape == (
        network.num_neurons,
    )

    print("PASS")

    # ---------------------------------------------------------------
    # Test 5: 100-step full-network simulation
    # ---------------------------------------------------------------

    print("\nTest 5: 100-step full-network simulation")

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

    simulation_time = time.perf_counter() - t0

    total_spikes = int(spike_history.sum().item())

    print(
        "Spike history shape:",
        tuple(spike_history.shape),
    )

    print("Total spikes:", total_spikes)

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

    print("\n" + "=" * 70)
    print("STAGE 3C NETWORK TEST: PASS")
    print("=" * 70)


if __name__ == "__main__":
    main()
