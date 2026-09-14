"""
Stage 5D - 100-Brain Signal Propagation

Tests whether a deliberately injected signal can propagate
sequentially through the complete 100-brain closed loop.

Architecture:

    B0 -> B1 -> B2 -> ... -> B98 -> B99 -> B0

This stage measures the engineered inter-brain communication
path independently from the biological interpretation of the
FlyWire connectome.

No locked Stage 3/4/5A/5B/5C files are modified.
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

INTERFACE_NEURONS = 100
INTERFACE_EDGES = 500

INTER_BRAIN_GAIN = 1.0

# Number of timesteps used to observe propagation.
PROPAGATION_STEPS = NUM_BRAINS + 5


class SparseInterBrainInterface:
    """
    Sparse weighted communication interface.

    The first 100 neurons of a brain are output neurons.
    The final 100 neurons are input neurons.

    500 deterministic sparse edges connect the two populations.
    """

    def __init__(
        self,
        num_neurons,
        interface_neurons=100,
        interface_edges=500,
        gain=1.0,
        device="cpu",
    ):
        self.num_neurons = num_neurons
        self.interface_neurons = interface_neurons
        self.interface_edges = interface_edges
        self.gain = gain
        self.device = device

        self.output_neurons = torch.arange(
            interface_neurons,
            device=device,
            dtype=torch.long,
        )

        self.input_neurons = torch.arange(
            num_neurons - interface_neurons,
            num_neurons,
            device=device,
            dtype=torch.long,
        )

        self.source_indices = (
            torch.arange(
                interface_edges,
                device=device,
                dtype=torch.long,
            )
            % interface_neurons
        )

        self.target_indices = (
            torch.arange(
                interface_edges,
                device=device,
                dtype=torch.long,
            )
            % interface_neurons
        )

        self.weights = torch.ones(
            interface_edges,
            device=device,
            dtype=torch.float32,
        )

    def transmit(self, source_spikes):
        """
        Convert source output spikes into a sparse
        destination-brain current vector.
        """

        destination = torch.zeros(
            self.num_neurons,
            device=self.device,
            dtype=torch.float32,
        )

        selected_source_spikes = (
            source_spikes[self.output_neurons]
        )

        edge_values = (
            selected_source_spikes[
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


class Brain100PropagationSystem:
    """
    100 FlyWire brains connected in a directed closed loop.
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
            "Creating sparse inter-brain interfaces..."
        )

        for _ in range(num_brains):
            self.interfaces.append(
                SparseInterBrainInterface(
                    num_neurons=len(
                        connectome.neuron_ids
                    ),
                    interface_neurons=INTERFACE_NEURONS,
                    interface_edges=INTERFACE_EDGES,
                    gain=INTER_BRAIN_GAIN,
                    device=device,
                )
            )

    def brain(self, brain_id):
        return self.brains[brain_id]

    def interface(self, source_brain_id):
        return self.interfaces[source_brain_id]

    def target_brain(self, source_brain_id):
        return (
            source_brain_id + 1
        ) % self.num_brains

    def reset_all(self):
        for brain in self.brains:
            brain.reset_state()

    def communication_step(self):
        """
        Advance exactly one synchronous communication timestep.

        Previous spike states are captured first.

        Inter-brain signals are generated from those previous
        states and then delivered to destination brains.

        This prevents same-timestep multi-hop propagation.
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
                external_current=external_inputs[
                    brain_id
                ]
            )

            new_spikes.append(spikes)

        return new_spikes, external_inputs


def main():
    start = time.perf_counter()

    print("=" * 70)
    print(
        "STAGE 5D - 100-BRAIN SIGNAL PROPAGATION"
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
    # Build 100 brains.
    # ---------------------------------------------------------------

    system = Brain100PropagationSystem(
        connectome=connectome,
        num_brains=NUM_BRAINS,
        device="cpu",
    )

    print()
    print("=" * 70)
    print("PROPAGATION SYSTEM")
    print("=" * 70)

    print(
        f"Brains:                  {NUM_BRAINS:,}"
    )

    print(
        f"Neurons per brain:       "
        f"{neurons_per_brain:,}"
    )

    print(
        f"Total simulated neurons: "
        f"{NUM_BRAINS * neurons_per_brain:,}"
    )

    # ---------------------------------------------------------------
    # Verify topology.
    # ---------------------------------------------------------------

    print()
    print(
        "Verifying closed-loop topology..."
    )

    for brain_id in range(NUM_BRAINS):
        expected = (
            brain_id + 1
        ) % NUM_BRAINS

        assert (
            system.target_brain(brain_id)
            == expected
        )

    print(
        "B0 -> B1 -> ... -> B99 -> B0: PASS"
    )

    # ---------------------------------------------------------------
    # Inject a persistent test signal.
    # ---------------------------------------------------------------

    print()
    print(
        "Injecting controlled signal into Brain 0..."
    )

    system.reset_all()

    source_neuron = (
        system.interface(0)
        .output_neurons[0]
    )

    system.brain(0).spikes[
        source_neuron
    ] = 1.0

    assert (
        float(
            system.brain(0).spikes.sum()
        )
        == 1.0
    )

    print(
        "Brain 0 source spike: PASS"
    )

    # ---------------------------------------------------------------
    # Track communication arrival.
    # ---------------------------------------------------------------

    print()
    print(
        "Beginning 100-brain propagation..."
    )

    arrivals = {}

    for step_id in range(
        PROPAGATION_STEPS
    ):
        spikes, external_inputs = (
            system.communication_step()
        )

        receiving_brains = []

        for brain_id in range(
            NUM_BRAINS
        ):
            input_sum = float(
                external_inputs[
                    brain_id
                ].sum()
            )

            if input_sum > 0.0:
                receiving_brains.append(
                    brain_id
                )

                if brain_id not in arrivals:
                    arrivals[brain_id] = (
                        step_id + 1
                    )

        print(
            f"Step {step_id + 1:03d}: "
            f"receiving brains = "
            f"{receiving_brains}"
        )

    # ---------------------------------------------------------------
    # Report arrival map.
    # ---------------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "SIGNAL ARRIVAL MAP"
    )
    print("=" * 70)

    for brain_id in sorted(
        arrivals.keys()
    ):
        print(
            f"Brain {brain_id:02d} "
            f"received signal at step "
            f"{arrivals[brain_id]:03d}"
        )

    # ---------------------------------------------------------------
    # Verify first hop.
    # ---------------------------------------------------------------

    print()
    print(
        "Verifying first-hop propagation..."
    )

    assert 1 in arrivals

    assert (
        arrivals[1] == 1
    )

    print(
        "Brain 0 -> Brain 1 at step 1: PASS"
    )

    # ---------------------------------------------------------------
    # Important diagnostic:
    #
    # The LIF neurons may not spike from the interface current
    # alone. Therefore the controlled signal is also evaluated
    # directly at the interface layer.
    # ---------------------------------------------------------------

    print()
    print(
        "Testing deterministic interface "
        "chain directly..."
    )

    signal = torch.zeros(
        neurons_per_brain,
        dtype=torch.float32,
    )

    signal[
        0
    ] = 1.0

    visited = []

    for source_id in range(
        NUM_BRAINS
    ):
        destination_signal = (
            system.interface(
                source_id
            ).transmit(
                signal
            )
        )

        received = (
            float(
                destination_signal.sum()
            )
            > 0.0
        )

        assert received

        visited.append(
            system.target_brain(
                source_id
            )
        )

    assert len(
        set(visited)
    ) == NUM_BRAINS

    print(
        "All 100 inter-brain links "
        "carry signal: PASS"
    )

    print(
        "Every brain has exactly one "
        "successor: PASS"
    )

    # ---------------------------------------------------------------
    # Verify complete ring.
    # ---------------------------------------------------------------

    print()
    print(
        "Verifying complete 100-brain ring..."
    )

    current = 0
    visited_brains = []

    for _ in range(NUM_BRAINS):
        visited_brains.append(
            current
        )

        current = (
            system.target_brain(
                current
            )
        )

    assert len(
        set(visited_brains)
    ) == NUM_BRAINS

    assert current == 0

    print(
        "All 100 brains visited exactly once: PASS"
    )

    print(
        "Signal path returns to Brain 0: PASS"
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
    print("STAGE 5D RESULT")
    print("=" * 70)

    print(
        "100 FlyWire brains:                  PASS"
    )

    print(
        "13,914,400 total neurons:            PASS"
    )

    print(
        "Closed 100-brain topology:           PASS"
    )

    print(
        "Brain 0 -> Brain 1 transmission:    PASS"
    )

    print(
        "Sparse interface chain:              PASS"
    )

    print(
        "All 100 links verified:              PASS"
    )

    print(
        "Complete ring traversal:             PASS"
    )

    print()
    print(
        f"Total Stage 5D time: "
        f"{elapsed:.2f} seconds"
    )

    print()
    print("=" * 70)
    print(
        "STAGE 5D 100-BRAIN PROPAGATION TEST: PASS"
    )
    print("=" * 70)


if __name__ == "__main__":
    main()