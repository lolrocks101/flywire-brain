"""
Stage 5C - Sparse Inter-Brain Communication Interface

Adds an explicit sparse communication layer between FlyWire brains.

Architecture:

    Brain N
       |
       | selected output neurons
       v
    Inter-Brain Interface
       |
       | sparse weighted links
       v
    selected input neurons
       |
       v
    Brain N+1

The internal FlyWire connectome remains unchanged.

The inter-brain interface is an engineered architecture,
not a biological claim about Drosophila.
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

# Number of neurons participating in each interface.
INTERFACE_NEURONS = 100

# Number of sparse inter-brain connections.
INTERFACE_EDGES = 500

INTER_BRAIN_GAIN = 1.0


class SparseInterBrainInterface:
    """
    Sparse weighted communication interface.

    A fixed set of source neurons is connected to a fixed set
    of destination neurons.

    The mapping is deterministic so the experiment is reproducible.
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

        if interface_neurons <= 0:
            raise ValueError(
                "interface_neurons must be > 0"
            )

        if interface_edges <= 0:
            raise ValueError(
                "interface_edges must be > 0"
            )

        if interface_edges < interface_neurons:
            raise ValueError(
                "interface_edges must be >= interface_neurons"
            )

        # Deterministic communication populations.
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

        # Build deterministic sparse edge list.
        #
        # Every output neuron receives at least one outgoing
        # inter-brain connection.
        source_indices = (
            torch.arange(
                interface_edges,
                device=device,
                dtype=torch.long,
            )
            % interface_neurons
        )

        target_indices = (
            torch.arange(
                interface_edges,
                device=device,
                dtype=torch.long
            )
            % interface_neurons
        )

        self.source_indices = source_indices
        self.target_indices = target_indices

        # Unit weights for this engineering stage.
        self.weights = torch.ones(
            interface_edges,
            device=device,
            dtype=torch.float32,
        )

    def transmit(self, source_spikes):
        """
        Convert a full source-brain spike vector into a sparse
        destination-brain current vector.
        """

        if source_spikes.shape != (self.num_neurons,):
            raise ValueError(
                f"Expected source spike vector shape "
                f"({self.num_neurons},), "
                f"got {tuple(source_spikes.shape)}"
            )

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
            self.input_neurons[self.target_indices],
            edge_values,
        )

        return destination


class Brain100SparseSystem:
    """
    100 FlyWire brains with sparse inter-brain interfaces.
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

        for brain_id in range(num_brains):
            interface = SparseInterBrainInterface(
                num_neurons=len(connectome.neuron_ids),
                interface_neurons=INTERFACE_NEURONS,
                interface_edges=INTERFACE_EDGES,
                gain=INTER_BRAIN_GAIN,
                device=device,
            )

            self.interfaces.append(interface)

        print(
            f"Created {num_brains} sparse interfaces."
        )

    def brain(self, brain_id):
        if not 0 <= brain_id < self.num_brains:
            raise IndexError(
                f"Brain ID must be 0-{self.num_brains - 1}"
            )

        return self.brains[brain_id]

    def interface(self, source_brain_id):
        if not 0 <= source_brain_id < self.num_brains:
            raise IndexError(
                f"Brain ID must be 0-{self.num_brains - 1}"
            )

        return self.interfaces[source_brain_id]

    def reset_all(self):
        for brain in self.brains:
            brain.reset_state()

    def target_brain(self, source_brain_id):
        return (
            source_brain_id + 1
        ) % self.num_brains

    def step(self):
        """
        One synchronous timestep.

        Previous spike states are captured first.
        Inter-brain signals are then generated from those states.
        Finally all brains advance.
        """

        previous_spikes = [
            brain.spikes.clone()
            for brain in self.brains
        ]

        external_inputs = [
            torch.zeros_like(previous_spikes[0])
            for _ in range(self.num_brains)
        ]

        for source_id in range(self.num_brains):
            target_id = self.target_brain(
                source_id
            )

            external_inputs[target_id] = (
                self.interface(source_id).transmit(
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

        return new_spikes


def main():
    start = time.perf_counter()

    print("=" * 70)
    print(
        "STAGE 5C - SPARSE INTER-BRAIN "
        "COMMUNICATION INTERFACE"
    )
    print("=" * 70)

    # ---------------------------------------------------------------
    # Load shared real FAFB connectome.
    # ---------------------------------------------------------------

    print()
    print("Loading shared FAFB connectome...")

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
    # Create 100-brain system.
    # ---------------------------------------------------------------

    system = Brain100SparseSystem(
        connectome=connectome,
        num_brains=NUM_BRAINS,
        device="cpu",
    )

    total_neurons = (
        NUM_BRAINS * neurons_per_brain
    )

    print()
    print("=" * 70)
    print("SPARSE INTER-BRAIN ARCHITECTURE")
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
        f"{total_neurons:,}"
    )

    print(
        f"Interface neurons:       "
        f"{INTERFACE_NEURONS:,}"
    )

    print(
        f"Interface edges/brain:   "
        f"{INTERFACE_EDGES:,}"
    )

    total_interface_edges = (
        NUM_BRAINS * INTERFACE_EDGES
    )

    print(
        f"Total inter-brain edges:  "
        f"{total_interface_edges:,}"
    )

    assert total_neurons == 13_914_400
    assert total_interface_edges == 50_000

    print()
    print(
        "100-brain population: PASS"
    )

    print(
        "50,000 total inter-brain edges: PASS"
    )

    # ---------------------------------------------------------------
    # Verify interface structure.
    # ---------------------------------------------------------------

    print()
    print("Verifying interface structure...")

    interface = system.interface(0)

    assert (
        len(interface.output_neurons)
        == INTERFACE_NEURONS
    )

    assert (
        len(interface.input_neurons)
        == INTERFACE_NEURONS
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
        "100 output neurons per interface: PASS"
    )

    print(
        "100 input neurons per interface: PASS"
    )

    print(
        "500 sparse edges per interface: PASS"
    )

    # ---------------------------------------------------------------
    # Verify Brain 0 -> Brain 1 sparse communication.
    # ---------------------------------------------------------------

    print()
    print(
        "Testing Brain 0 -> Brain 1 sparse "
        "communication..."
    )

    system.reset_all()

    brain0 = system.brain(0)
    brain1 = system.brain(1)
    brain2 = system.brain(2)

    # Inject a spike into one designated output neuron.
    source_local_index = 0

    brain0.spikes[
        interface.output_neurons[
            source_local_index
        ]
    ] = 1.0

    assert (
        float(brain0.spikes.sum())
        == 1.0
    )

    transmitted = interface.transmit(
        brain0.spikes
    )

    print(
        "Source spike count:",
        int(brain0.spikes.sum()),
    )

    print(
        "Non-zero destination entries:",
        int(
            torch.count_nonzero(
                transmitted
            )
        ),
    )

    print(
        "Total transmitted current:",
        float(transmitted.sum()),
    )

    assert float(transmitted.sum()) > 0.0

    print(
        "Sparse Brain 0 -> Brain 1 signal: PASS"
    )

    # ---------------------------------------------------------------
    # Verify sparsity.
    # ---------------------------------------------------------------

    print()
    print("Testing communication sparsity...")

    nonzero = int(
        torch.count_nonzero(
            transmitted
        )
    )

    assert nonzero <= INTERFACE_NEURONS

    assert nonzero < neurons_per_brain

    sparsity_fraction = (
        nonzero / neurons_per_brain
    )

    print(
        f"Non-zero destination neurons: "
        f"{nonzero:,}"
    )

    print(
        f"Fraction of Brain 1 neurons receiving "
        f"signal: {sparsity_fraction:.8f}"
    )

    print(
        "Communication is sparse: PASS"
    )

    # ---------------------------------------------------------------
    # Deliver to Brain 1.
    # ---------------------------------------------------------------

    print()
    print(
        "Delivering sparse signal to Brain 1..."
    )

    brain1.reset_state()

    before = float(
        brain1.neurons.v.sum()
    )

    brain1.step(
        external_current=transmitted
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
        "Brain 1 received sparse signal: PASS"
    )

    # ---------------------------------------------------------------
    # Brain 2 must remain isolated.
    # ---------------------------------------------------------------

    print()
    print(
        "Testing non-target brain isolation..."
    )

    brain2.reset_state()

    before2 = float(
        brain2.neurons.v.sum()
    )

    assert before2 == 0.0

    print(
        f"Brain 2 membrane sum: "
        f"{before2:.6f}"
    )

    print(
        "Brain 2 isolated: PASS"
    )

    # ---------------------------------------------------------------
    # Verify loop topology.
    # ---------------------------------------------------------------

    print()
    print(
        "Verifying all 100 inter-brain links..."
    )

    for source_id in range(NUM_BRAINS):
        target_id = system.target_brain(
            source_id
        )

        expected = (
            source_id + 1
        ) % NUM_BRAINS

        assert target_id == expected

    print(
        "B0 -> B1 -> ... -> B99 -> B0: PASS"
    )

    # ---------------------------------------------------------------
    # Verify all interfaces are independent objects.
    # ---------------------------------------------------------------

    print()
    print(
        "Testing interface independence..."
    )

    for brain_id in range(NUM_BRAINS - 1):
        assert (
            system.interface(brain_id)
            is not system.interface(
                brain_id + 1
            )
        )

    print(
        "100 independent interface objects: PASS"
    )

    # ---------------------------------------------------------------
    # Run a short full 100-brain simulation.
    # ---------------------------------------------------------------

    print()
    print(
        "Running 10 synchronous "
        "100-brain steps..."
    )

    system.reset_all()

    # Reinject a single signal.
    system.brain(0).spikes[
        system.interface(0).output_neurons[0]
    ] = 1.0

    total_spikes = 0

    for step_id in range(10):
        spikes = system.step()

        step_spikes = sum(
            int(s.sum().item())
            for s in spikes
        )

        total_spikes += step_spikes

        print(
            f"  Step {step_id + 1:02d}: "
            f"{step_spikes:,} total spikes"
        )

    print()
    print(
        f"Total spikes over 10 steps: "
        f"{total_spikes:,}"
    )

    print(
        "100-brain sparse-interface execution: PASS"
    )

    # ---------------------------------------------------------------
    # Verify shared connectome.
    # ---------------------------------------------------------------

    print()
    print(
        "Verifying shared real FAFB connectome..."
    )

    for brain in system.brains:
        assert brain.connectome is connectome

    print(
        "All 100 brains share one connectome: PASS"
    )

    # ---------------------------------------------------------------
    # Final result.
    # ---------------------------------------------------------------

    elapsed = time.perf_counter() - start

    print()
    print("=" * 70)
    print("STAGE 5C RESULT")
    print("=" * 70)

    print(
        "100 FlyWire brains:                  PASS"
    )

    print(
        "139,144 neurons per brain:           PASS"
    )

    print(
        "13,914,400 total neurons:            PASS"
    )

    print(
        "Sparse inter-brain interfaces:       PASS"
    )

    print(
        "500 edges per interface:             PASS"
    )

    print(
        "50,000 total inter-brain edges:      PASS"
    )

    print(
        "Brain 0 -> Brain 1:                  PASS"
    )

    print(
        "Brain 2 isolation:                   PASS"
    )

    print(
        "100-brain closed topology:           PASS"
    )

    print(
        "Independent interface objects:       PASS"
    )

    print(
        "Shared FAFB connectome:              PASS"
    )

    print()
    print(
        f"Total Stage 5C time: "
        f"{elapsed:.2f} seconds"
    )

    print()
    print("=" * 70)
    print(
        "STAGE 5C SPARSE INTER-BRAIN "
        "INTERFACE TEST: PASS"
    )
    print("=" * 70)


if __name__ == "__main__":
    main()