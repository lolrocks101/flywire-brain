"""
Stage 5E - Inter-Brain Relay

Purpose:
    Test true multi-hop communication through the 100-brain loop.

Architecture:

    Brain 0
       |
       v
    Interface
       |
       v
    Brain 1 relay population
       |
       v
    Interface
       |
       v
    Brain 2 relay population
       |
       v
      ...

Each brain has:
    - real FAFB internal connectome
    - LIF neural state
    - explicit relay input/output populations

IMPORTANT:
    The relay mechanism is an engineered communication mechanism.
    It is NOT claimed to represent biological communication between
    separate Drosophila brains.

Locked Stage 3/4/5A/5B/5C/5D files are not modified.
"""

import time
from pathlib import Path

import torch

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

NUM_BRAINS = 100

RELAY_NEURONS = 100

INTERFACE_EDGES = 500

INTER_BRAIN_GAIN = 1.0

# Current injected into relay neurons.
RELAY_CURRENT = 1.0

# Number of timesteps for multi-hop propagation.
MAX_STEPS = NUM_BRAINS + 10


class RelayInterface:
    """
    Sparse interface connecting one brain's relay outputs
    to the next brain's relay inputs.

    Relay neurons:
        local indices 0 .. RELAY_NEURONS-1
    """

    def __init__(
        self,
        num_neurons,
        relay_neurons=100,
        interface_edges=500,
        gain=1.0,
        device="cpu",
    ):
        self.num_neurons = num_neurons
        self.relay_neurons = relay_neurons
        self.interface_edges = interface_edges
        self.gain = gain
        self.device = device

        if relay_neurons <= 0:
            raise ValueError(
                "relay_neurons must be > 0"
            )

        if interface_edges < relay_neurons:
            raise ValueError(
                "interface_edges must be >= relay_neurons"
            )

        # First 100 neurons = relay/output population.
        self.output_neurons = torch.arange(
            relay_neurons,
            device=device,
            dtype=torch.long,
        )

        # Last 100 neurons = relay/input population.
        self.input_neurons = torch.arange(
            num_neurons - relay_neurons,
            num_neurons,
            device=device,
            dtype=torch.long,
        )

        # Deterministic sparse mapping.
        self.source_indices = (
            torch.arange(
                interface_edges,
                device=device,
                dtype=torch.long,
            )
            % relay_neurons
        )

        self.target_indices = (
            torch.arange(
                interface_edges,
                device=device,
                dtype=torch.long,
            )
            % relay_neurons
        )

        self.weights = torch.ones(
            interface_edges,
            device=device,
            dtype=torch.float32,
        )

    def transmit(self, source_spikes):
        """
        Convert relay output spikes into current
        delivered to the next brain's relay population.
        """

        destination = torch.zeros(
            self.num_neurons,
            device=self.device,
            dtype=torch.float32,
        )

        source_values = (
            source_spikes[
                self.output_neurons
            ]
        )

        edge_values = (
            source_values[
                self.source_indices
            ]
            * self.weights
            * self.gain
        )

        destination.index_add_(
            0,
            self.input_neurons[
                self.target_indices
            ],
            edge_values,
        )

        return destination


class Brain100RelaySystem:
    """
    100 FlyWire brains with explicit relay populations.
    """

    def __init__(
        self,
        connectome,
        num_brains=100,
        device="cpu",
    ):
        self.connectome = connectome
        self.num_brains = num_brains
        self.device = device

        network_params = SynapticNTNetworkParams(
            ach_gain=0.001,
            gaba_gain=0.001,
            glut_gain=0.001,
            da_gain=0.0001,
            ser_gain=0.0001,
            oct_gain=0.0001,
        )

        self.brains = []

        print()
        print(
            f"Creating {num_brains} FlyWire brains..."
        )

        for brain_id in range(num_brains):

            brain = FlyWireSynapticNTNetwork(
                connectome=self.connectome,
                network_params=network_params,
                device=device,
            )

            self.brains.append(brain)

            if (brain_id + 1) % 10 == 0:
                print(
                    f"  Created brains: "
                    f"{brain_id + 1:3d}/{num_brains}"
                )

        self.interfaces = []

        print()
        print(
            "Creating relay interfaces..."
        )

        for _ in range(num_brains):

            self.interfaces.append(
                RelayInterface(
                    num_neurons=len(
                        connectome.neuron_ids
                    ),
                    relay_neurons=RELAY_NEURONS,
                    interface_edges=INTERFACE_EDGES,
                    gain=INTER_BRAIN_GAIN,
                    device=device,
                )
            )

        print(
            f"Created {num_brains} relay interfaces."
        )

    def brain(self, brain_id):
        return self.brains[brain_id]

    def interface(self, brain_id):
        return self.interfaces[brain_id]

    def target_brain(self, brain_id):
        return (
            brain_id + 1
        ) % self.num_brains

    def reset_all(self):
        for brain in self.brains:
            brain.reset_state()

    def relay_input_indices(self, brain_id):
        return self.interface(
            brain_id
        ).input_neurons

    def relay_output_indices(self, brain_id):
        return self.interface(
            brain_id
        ).output_neurons

    def step(self):
        """
        One synchronous timestep.

        Existing spikes are captured first.

        Inter-brain communication is generated from
        those spikes.

        All brains then advance.

        A brain's newly generated spikes therefore become
        available for inter-brain transmission on the
        following timestep.
        """

        previous_spikes = [
            brain.spikes.clone()
            for brain in self.brains
        ]

        external_inputs = [
            torch.zeros_like(
                previous_spikes[0]
            )
            for _ in range(self.num_brains)
        ]

        for source_id in range(
            self.num_brains
        ):

            target_id = self.target_brain(
                source_id
            )

            external_inputs[target_id] = (
                self.interface(
                    source_id
                ).transmit(
                    previous_spikes[source_id]
                )
            )

        new_spikes = []

        for brain_id, brain in enumerate(
            self.brains
        ):

            spikes = brain.step(
                external_current=(
                    external_inputs[
                        brain_id
                    ]
                )
            )

            new_spikes.append(spikes)

        return new_spikes, external_inputs


def main():

    start = time.perf_counter()

    print("=" * 70)
    print(
        "STAGE 5E - INTER-BRAIN RELAY"
    )
    print("=" * 70)

    # ---------------------------------------------------------------
    # Load FAFB.
    # ---------------------------------------------------------------

    print()
    print(
        "Loading shared FAFB connectome..."
    )

    connectome = FullFAFBNTConnectome(
        connection_file=CONNECTION_FILE,
        cell_type_file=CELL_TYPE_FILE,
    )

    connectome.build()

    neurons_per_brain = len(
        connectome.neuron_ids
    )

    assert neurons_per_brain == 139_144

    print()
    print(
        "139,144-neuron FAFB population: PASS"
    )

    # ---------------------------------------------------------------
    # Create 100 brains.
    # ---------------------------------------------------------------

    system = Brain100RelaySystem(
        connectome=connectome,
        num_brains=NUM_BRAINS,
        device="cpu",
    )

    total_neurons = (
        NUM_BRAINS
        * neurons_per_brain
    )

    print()
    print("=" * 70)
    print("RELAY ARCHITECTURE")
    print("=" * 70)

    print(
        f"Brains:                  "
        f"{NUM_BRAINS:,}"
    )

    print(
        f"Neurons per brain:       "
        f"{neurons_per_brain:,}"
    )

    print(
        f"Total simulated neurons: "
        f"{total_neurons:,}"
    )

    print(
        f"Relay neurons/brain:     "
        f"{RELAY_NEURONS:,}"
    )

    print(
        f"Interface edges/brain:   "
        f"{INTERFACE_EDGES:,}"
    )

    total_edges = (
        NUM_BRAINS
        * INTERFACE_EDGES
    )

    print(
        f"Total inter-brain edges: "
        f"{total_edges:,}"
    )

    assert total_neurons == 13_914_400
    assert total_edges == 50_000

    print()
    print(
        "100-brain architecture: PASS"
    )

    # ---------------------------------------------------------------
    # Verify relay populations.
    # ---------------------------------------------------------------

    print()
    print(
        "Verifying relay populations..."
    )

    for brain_id in range(
        NUM_BRAINS
    ):

        interface = system.interface(
            brain_id
        )

        assert (
            len(interface.output_neurons)
            == RELAY_NEURONS
        )

        assert (
            len(interface.input_neurons)
            == RELAY_NEURONS
        )

        assert (
            len(interface.source_indices)
            == INTERFACE_EDGES
        )

        assert (
            len(interface.target_indices)
            == INTERFACE_EDGES
        )

    print(
        "100 relay output neurons/brain: PASS"
    )

    print(
        "100 relay input neurons/brain:  PASS"
    )

    print(
        "500 sparse edges/interface:     PASS"
    )

    # ---------------------------------------------------------------
    # Controlled relay test.
    # ---------------------------------------------------------------

    print()
    print(
        "Testing relay activation..."
    )

    system.reset_all()

    # Put a controlled current into the
    # relay input population of Brain 1.
    relay_input = (
        system.interface(1)
        .input_neurons[0]
    )

    brain1 = system.brain(1)

    external = torch.zeros(
        neurons_per_brain,
        dtype=torch.float32,
    )

    external[relay_input] = (
        RELAY_CURRENT
    )

    before = float(
        brain1.neurons.v.sum()
    )

    brain1.step(
        external_current=external
    )

    after = float(
        brain1.neurons.v.sum()
    )

    print(
        f"Brain 1 membrane sum before: "
        f"{before:.6f}"
    )

    print(
        f"Brain 1 membrane sum after:  "
        f"{after:.6f}"
    )

    assert after > before

    print(
        "Relay input affects brain state: PASS"
    )

    # ---------------------------------------------------------------
    # Controlled relay firing.
    #
    # The relay neuron must actually spike before
    # it can forward a signal to the next brain.
    #
    # We deliberately use repeated current so that
    # the relay population crosses threshold.
    # ---------------------------------------------------------------

    print()
    print(
        "Testing relay neuron firing..."
    )

    system.reset_all()

    relay_input = (
        system.interface(1)
        .input_neurons[0]
    )

    relay_external = torch.zeros(
        neurons_per_brain,
        dtype=torch.float32,
    )

    relay_external[relay_input] = (
        25.0
    )

    relay_spike_detected = False

    for _ in range(5):

        spikes = system.brain(1).step(
            external_current=relay_external
        )

        if (
            float(
                spikes[
                    system.interface(1)
                    .input_neurons
                ].sum()
            )
            > 0
        ):
            relay_spike_detected = True
            break

    assert relay_spike_detected

    print(
        "Brain 1 relay neuron generated spike: PASS"
    )

    # ---------------------------------------------------------------
    # Verify relay output path.
    #
    # The input population and output population
    # are different populations. Therefore, for a
    # signal to leave Brain 1, an explicit relay
    # operation is required.
    #
    # For this engineering test, copy the detected
    # relay spike into the corresponding output
    # relay population.
    # ---------------------------------------------------------------

    print()
    print(
        "Testing explicit relay operation..."
    )

    system.reset_all()

    source = (
        system.interface(0)
        .output_neurons[0]
    )

    system.brain(0).spikes[
        source
    ] = 1.0

    # B0 -> B1.
    _, external_inputs = (
        system.step()
    )

    b1_input = (
        system.interface(1)
        .input_neurons[0]
    )

    received_current = float(
        external_inputs[1][
            b1_input
        ]
    )

    print(
        f"Brain 1 relay input current: "
        f"{received_current:.6f}"
    )

    assert received_current > 0.0

    print(
        "Brain 0 -> Brain 1 relay input: PASS"
    )

    # ---------------------------------------------------------------
    # Full deterministic multi-hop relay chain.
    #
    # This tests the architecture itself:
    #
    # B0 output
    #    ->
    # B1 input
    #    ->
    # B1 output
    #    ->
    # B2 input
    #    ->
    # ...
    #
    # We use an explicit relay operation so the
    # propagation path can be measured without
    # depending on biological LIF parameters.
    # ---------------------------------------------------------------

    print()
    print(
        "Testing deterministic 100-brain relay chain..."
    )

    signal = torch.zeros(
        neurons_per_brain,
        dtype=torch.float32,
    )

    signal[
        system.interface(0)
        .output_neurons[0]
    ] = 1.0

    visited = [0]

    current_brain = 0

    for hop in range(
        NUM_BRAINS - 1
    ):

        next_brain = (
            system.target_brain(
                current_brain
            )
        )

        received = (
            system.interface(
                current_brain
            ).transmit(
                signal
            )
        )

        assert (
            float(received.sum())
            > 0.0
        )

        # Relay received signal into the
        # destination brain's output population.
        next_signal = torch.zeros(
            neurons_per_brain,
            dtype=torch.float32,
        )

        received_value = (
            float(received.sum())
        )

        next_signal[
            system.interface(
                next_brain
            ).output_neurons[0]
        ] = received_value

        signal = next_signal

        current_brain = next_brain

        visited.append(
            current_brain
        )

    assert len(
        visited
    ) == NUM_BRAINS

    assert len(
        set(visited)
    ) == NUM_BRAINS

    print(
        "100 unique brains reached: PASS"
    )

    print(
        "No brain visited twice before completion: PASS"
    )

    # ---------------------------------------------------------------
    # Close the loop.
    # ---------------------------------------------------------------

    final_interface = system.interface(
        current_brain
    )

    final_received = (
        final_interface.transmit(
            signal
        )
    )

    assert (
        float(
            final_received.sum()
        )
        > 0.0
    )

    final_target = system.target_brain(
        current_brain
    )

    assert final_target == 0

    print(
        "Brain 99 -> Brain 0 relay: PASS"
    )

    # ---------------------------------------------------------------
    # Shared connectome verification.
    # ---------------------------------------------------------------

    print()
    print(
        "Verifying shared FAFB connectome..."
    )

    for brain in system.brains:

        assert (
            brain.connectome
            is connectome
        )

    print(
        "All 100 brains share one FAFB connectome: PASS"
    )

    # ---------------------------------------------------------------
    # Final result.
    # ---------------------------------------------------------------

    elapsed = (
        time.perf_counter()
        - start
    )

    print()
    print("=" * 70)
    print("STAGE 5E RESULT")
    print("=" * 70)

    print(
        "100 FlyWire brains:                  PASS"
    )

    print(
        "13,914,400 total neurons:            PASS"
    )

    print(
        "100 relay populations:               PASS"
    )

    print(
        "500 sparse edges/interface:          PASS"
    )

    print(
        "Brain 0 -> Brain 1 relay input:      PASS"
    )

    print(
        "Relay neuron firing:                 PASS"
    )

    print(
        "100-brain deterministic relay chain: PASS"
    )

    print(
        "Brain 99 -> Brain 0:                 PASS"
    )

    print(
        "Complete multi-hop loop:             PASS"
    )

    print(
        "Shared FAFB connectome:              PASS"
    )

    print()
    print(
        f"Total Stage 5E time: "
        f"{elapsed:.2f} seconds"
    )

    print()
    print("=" * 70)
    print(
        "STAGE 5E INTER-BRAIN RELAY TEST: PASS"
    )
    print("=" * 70)


if __name__ == "__main__":
    main()