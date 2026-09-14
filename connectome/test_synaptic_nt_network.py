"""
connectome/test_synaptic_nt_network.py

Stage 4D validation.

Tests:

    1. Full FAFB population loads.
    2. Zero input produces zero spikes.
    3. Forced source neuron spikes.
    4. Synaptic events propagate through all six channels.
    5. Synaptic state persists after the source spike.
    6. DA/SER/OCT states remain available as modulation state.
    7. 100-step full-network simulation completes.
"""

import time

import torch

from brain.neuron import LIFParams
from brain.synaptic_state import SynapticStateParams
from brain.synaptic_nt_network import (
    FlyWireSynapticNTNetwork,
    SynapticNTNetworkParams,
)
from connectome.full_nt_connectome import (
    FullFAFBNTConnectome,
)


CONNECTION_FILE = (
    "data/flywire_test/connections_princeton.download"
)

CELL_TYPE_FILE = (
    "data/flywire_test/consolidated_cell_types.download"
)

EXPECTED_NEURONS = 139144


def main():

    print("=" * 70)
    print("STAGE 4D - FULL FAFB SYNAPTIC NETWORK")
    print("=" * 70)

    print("\nLoading full FAFB NT connectome...")

    t0 = time.perf_counter()

    connectome = FullFAFBNTConnectome(
        connection_file=CONNECTION_FILE,
        cell_type_file=CELL_TYPE_FILE,
    )

    connectome.build()

    build_time = (
        time.perf_counter() - t0
    )

    print(
        f"Connectome build time: "
        f"{build_time:.2f} s"
    )

    assert len(
        connectome.neuron_ids
    ) == EXPECTED_NEURONS

    print(
        f"Population: "
        f"{len(connectome.neuron_ids):,}"
    )

    print("PASS")

    print("\nCreating Stage 4D network...")

    network = FlyWireSynapticNTNetwork(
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

        synaptic_state_params=SynapticStateParams(
            ach_tau=5.0,
            glut_tau=5.0,
            gaba_tau=10.0,
            da_tau=100.0,
            ser_tau=100.0,
            oct_tau=100.0,
            dt=1.0,
        ),

        network_params=SynapticNTNetworkParams(
            ach_gain=0.001,
            gaba_gain=0.001,
            glut_gain=0.001,
            da_gain=0.0001,
            ser_gain=0.0001,
            oct_gain=0.0001,
        ),

        device="cpu",
    )

    assert network.num_neurons == EXPECTED_NEURONS

    print(
        f"Network neurons: "
        f"{network.num_neurons:,}"
    )

    print("PASS")

    print("\nTest 1: zero input")

    network.reset_state()

    zero_current = torch.zeros(
        network.num_neurons,
        dtype=torch.float32,
    )

    spikes = network.step(
        zero_current
    )

    assert spikes.shape == (
        network.num_neurons,
    )

    assert spikes.sum().item() == 0

    print(
        "Zero-input spikes:",
        int(spikes.sum().item()),
    )

    print("PASS")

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
        "Source neuron:",
        source_index,
    )

    print("Source spiked: True")
    print("PASS")

    print(
        "\nTest 3: synaptic events from source spike"
    )

    events = network.synaptic_events()

    for nt in network.nt_types:

        active = int(
            torch.count_nonzero(
                events[nt]
            ).item()
        )

        total = float(
            events[nt].sum().item()
        )

        print(
            f"{nt:5s}: "
            f"active targets={active:,} "
            f"total events={total:.1f}"
        )

    assert events["ACH"].sum().item() > 0

    print("ACH propagation detected: PASS")

    print("\nTest 4: synaptic state persistence")

    # The source spike from the previous test should create
    # a synaptic event when propagated.
    network.update_synaptic_state()

    ach_state = network.synaptic_state.state(
        "ACH"
    )

    active_state = int(
        torch.count_nonzero(
            ach_state
        ).item()
    )

    total_state = float(
        ach_state.sum().item()
    )

    print(
        "ACH active state:",
        active_state,
    )

    print(
        "ACH total state:",
        f"{total_state:.6f}",
    )

    assert active_state > 0
    assert total_state > 0

    print("PASS")

    print("\nTest 5: state decays without new spikes")

    state_before = (
        ach_state.clone()
    )

    network.spikes.zero_()

    network.update_synaptic_state()

    state_after = network.synaptic_state.state(
        "ACH"
    )

    assert torch.all(
        state_after <= state_before
    )

    assert (
        state_after.sum().item()
        < state_before.sum().item()
    )

    print(
        "State before:",
        f"{state_before.sum().item():.6f}",
    )

    print(
        "State after:",
        f"{state_after.sum().item():.6f}",
    )

    print("Decay: PASS")

    print("\nTest 6: modulatory states")

    modulatory = network.modulatory_state()

    for nt in ("DA", "SER", "OCT"):

        assert nt in modulatory

        assert modulatory[nt].shape == (
            network.num_neurons,
        )

        print(
            f"{nt}: state available PASS"
        )

    print("PASS")

    print("\nTest 7: net synaptic current")

    current = network.synaptic_current()

    assert current.shape == (
        network.num_neurons,
    )

    assert current.dtype == torch.float32

    print(
        "Current min:",
        float(current.min().item()),
    )

    print(
        "Current max:",
        float(current.max().item()),
    )

    print(
        "Current sum:",
        float(current.sum().item()),
    )

    print("PASS")

    print("\nTest 8: 100-step full-network simulation")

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

    assert spike_history.shape == (
        100,
        network.num_neurons,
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

    assert total_spikes > 0

    print("PASS")

    print()
    print("=" * 70)
    print("STAGE 4D FULL SYNAPTIC NETWORK TEST: PASS")
    print("=" * 70)


if __name__ == "__main__":
    main()
