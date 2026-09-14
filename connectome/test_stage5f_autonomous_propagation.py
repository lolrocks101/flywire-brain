"""
Stage 5F - 100-Brain Autonomous Propagation

Architecture
------------
100 independent simulated FlyWire FAFB brains:

    B0 -> B1 -> B2 -> ... -> B98 -> B99 -> B0

Each brain:
    - 139,144 neurons
    - independent membrane state
    - independent refractory state
    - independent synaptic state
    - independent spike state
    - one shared immutable/reference FlyWire connectome

Engineered Inter-Brain Communication Interface (IBI)
-----------------------------------------------------
Each brain-to-brain interface:

    relay population       = first 100 neurons
    edges/source neuron    = 5
    edges/interface        = 500
    interfaces             = 100
    total IBI edges        = 50,000
    IBI edge weight        = 0.2

Autonomous relay drive
----------------------
The previous version used RELAY_DRIVE=25.

That produced:

    0.2 * 25 = 5 current / destination neuron

With the Stage-2 LIF model:

    dt/tau = 1/20 = 0.05

therefore:

    delta-V = 5 * 0.05 = 0.25

which is below threshold 1.0.

The corrected drive is 100:

    0.2 * 100 = 20 current / destination neuron

therefore:

    delta-V = 20 * 0.05 = 1.0

which reaches threshold and causes the receiving relay neurons to spike.

IMPORTANT
---------
The IBI is engineered communication infrastructure.
It is NOT biological FlyWire connectivity.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import torch

from brain.nt_network import FlyWireNTNetwork
from connectome.full_nt_connectome import FullFAFBNTConnectome


# ============================================================================
# Configuration
# ============================================================================

NUM_BRAINS = 100

RELAY_SIZE = 100

EDGES_PER_SOURCE = 5

EDGES_PER_INTERFACE = (
    RELAY_SIZE * EDGES_PER_SOURCE
)

TOTAL_IBI_EDGES = (
    NUM_BRAINS * EDGES_PER_INTERFACE
)

IBI_WEIGHT = 0.2

# IMPORTANT:
# 25 was insufficient because it produced only 5 current per receiving
# neuron. 100 produces 20 current per receiving neuron, which gives
# exactly one threshold crossing with dt/tau = 0.05.
RELAY_DRIVE = 100.0

NUM_STEPS = 105

DEVICE = "cpu"


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CONNECTION_FILE = (
    PROJECT_ROOT
    / "data"
    / "flywire_test"
    / "connections_princeton.download"
)

CELL_TYPE_FILE = (
    PROJECT_ROOT
    / "data"
    / "flywire_test"
    / "consolidated_cell_types.download"
)


# ============================================================================
# Sparse engineered Inter-Brain Interface
# ============================================================================

@dataclass
class SparseInterBrainInterface:
    """
    Deterministic sparse engineered interface.

    Each source relay neuron has exactly five outgoing edges:

        destination = (source + repeat) % target_size

    Example for source neuron 0:

        0 -> 0
        0 -> 1
        0 -> 2
        0 -> 3
        0 -> 4
    """

    source_size: int
    target_size: int
    edges_per_source: int
    weight: float

    def __post_init__(self):

        sources = []
        destinations = []
        weights = []

        for source in range(
            self.source_size
        ):

            for repeat in range(
                self.edges_per_source
            ):

                destination = (
                    source + repeat
                ) % self.target_size

                sources.append(source)
                destinations.append(destination)
                weights.append(self.weight)

        self.sources = torch.tensor(
            sources,
            dtype=torch.long,
            device=DEVICE,
        )

        self.destinations = torch.tensor(
            destinations,
            dtype=torch.long,
            device=DEVICE,
        )

        self.weights = torch.tensor(
            weights,
            dtype=torch.float32,
            device=DEVICE,
        )

    @property
    def num_edges(self) -> int:
        return int(
            self.sources.numel()
        )

    @torch.no_grad()
    def propagate(
        self,
        source_spikes: torch.Tensor,
    ) -> torch.Tensor:
        """
        Convert source relay spikes into target relay current.

        Output is normalized IBI current before RELAY_DRIVE scaling.
        """

        if source_spikes.ndim != 1:
            raise ValueError(
                "source_spikes must be 1D."
            )

        if source_spikes.numel() != (
            self.source_size
        ):
            raise ValueError(
                f"Expected {self.source_size} "
                f"source spikes, got "
                f"{source_spikes.numel()}."
            )

        current = torch.zeros(
            self.target_size,
            dtype=torch.float32,
            device=source_spikes.device,
        )

        active_sources = torch.nonzero(
            source_spikes > 0,
            as_tuple=False,
        ).flatten()

        for source_index in (
            active_sources.tolist()
        ):

            mask = (
                self.sources
                == source_index
            )

            target_indices = (
                self.destinations[mask]
            )

            target_weights = (
                self.weights[mask]
            )

            current.index_add_(
                0,
                target_indices,
                target_weights,
            )

        return current


# ============================================================================
# Connectome
# ============================================================================

def build_connectome():

    if not CONNECTION_FILE.exists():
        raise FileNotFoundError(
            "Missing connection file:\n"
            f"{CONNECTION_FILE}"
        )

    if not CELL_TYPE_FILE.exists():
        raise FileNotFoundError(
            "Missing cell-type file:\n"
            f"{CELL_TYPE_FILE}"
        )

    connectome = FullFAFBNTConnectome(
        connection_file=str(
            CONNECTION_FILE
        ),
        cell_type_file=str(
            CELL_TYPE_FILE
        ),
    )

    connectome.build()

    return connectome


# ============================================================================
# Brain construction
# ============================================================================

def make_brains(
    connectome,
) -> List[FlyWireNTNetwork]:

    brains = []

    for _ in range(NUM_BRAINS):

        brain = FlyWireNTNetwork(
            connectome=connectome,
            device=DEVICE,
        )

        brains.append(brain)

    return brains


def reset_brains(
    brains: List[FlyWireNTNetwork],
):

    for brain in brains:
        brain.reset_state()


# ============================================================================
# Main
# ============================================================================

def main():

    print("=" * 78)
    print(
        "STAGE 5F - 100-BRAIN AUTONOMOUS PROPAGATION"
    )
    print("=" * 78)

    # ========================================================================
    # Connectome
    # ========================================================================

    print(
        "\nLoading full FAFB connectome..."
    )

    connectome = build_connectome()

    population = len(
        connectome.neuron_ids
    )

    print(
        f"\nFull FAFB population: "
        f"{population:,}"
    )

    assert population == 139_144

    # ========================================================================
    # 100 brains
    # ========================================================================

    print(
        "\nCreating 100 independent FlyWire brains..."
    )

    brains = make_brains(
        connectome
    )

    total_neurons = (
        NUM_BRAINS * population
    )

    print(
        f"Brains: {NUM_BRAINS}"
    )

    print(
        f"Neurons/brain: {population:,}"
    )

    print(
        f"Total simulated neurons: "
        f"{total_neurons:,}"
    )

    assert total_neurons == 13_914_400

    # ========================================================================
    # Independent state
    # ========================================================================

    print(
        "\nChecking independent brain state..."
    )

    assert brains[0] is not brains[1]

    assert (
        brains[0].neurons.v.data_ptr()
        !=
        brains[1].neurons.v.data_ptr()
    )

    assert (
        brains[0].spikes.data_ptr()
        !=
        brains[1].spikes.data_ptr()
    )

    print(
        "Independent brain objects: PASS"
    )

    print(
        "Independent membrane state: PASS"
    )

    print(
        "Independent spike state: PASS"
    )

    # ========================================================================
    # Shared connectome
    # ========================================================================

    print(
        "\nChecking shared connectome..."
    )

    for brain in brains:

        assert (
            brain.connectome
            is connectome
        )

    print(
        "All 100 brains share one connectome object: PASS"
    )

    # ========================================================================
    # IBI construction
    # ========================================================================

    print(
        "\nBuilding engineered IBI ring..."
    )

    interfaces = []

    for _ in range(NUM_BRAINS):

        interface = (
            SparseInterBrainInterface(
                source_size=RELAY_SIZE,
                target_size=RELAY_SIZE,
                edges_per_source=(
                    EDGES_PER_SOURCE
                ),
                weight=IBI_WEIGHT,
            )
        )

        interfaces.append(
            interface
        )

    total_edges = sum(
        interface.num_edges
        for interface in interfaces
    )

    print(
        f"Relay neurons/interface: "
        f"{RELAY_SIZE}"
    )

    print(
        f"Edges/source relay neuron: "
        f"{EDGES_PER_SOURCE}"
    )

    print(
        f"Edges/interface: "
        f"{EDGES_PER_INTERFACE}"
    )

    print(
        f"Total IBI edges: "
        f"{total_edges:,}"
    )

    assert total_edges == 50_000

    # ========================================================================
    # IBI sanity
    # ========================================================================

    print(
        "\nTesting one-source IBI transmission..."
    )

    test_spikes = torch.zeros(
        RELAY_SIZE,
        dtype=torch.float32,
        device=DEVICE,
    )

    test_spikes[0] = 1.0

    test_output = (
        interfaces[0].propagate(
            test_spikes
        )
    )

    active_targets = int(
        (
            test_output > 0
        ).sum().item()
    )

    normalized_current = float(
        test_output.sum().item()
    )

    scaled_current = (
        test_output
        * RELAY_DRIVE
    )

    max_target_current = float(
        scaled_current.max().item()
    )

    total_transmitted_current = float(
        scaled_current.sum().item()
    )

    print(
        f"Source spikes: "
        f"{int(test_spikes.sum().item())}"
    )

    print(
        f"Active destination relay neurons: "
        f"{active_targets}"
    )

    print(
        f"Normalized current: "
        f"{normalized_current:.3f}"
    )

    print(
        f"Current/destination neuron: "
        f"{max_target_current:.3f}"
    )

    print(
        f"Total transmitted current: "
        f"{total_transmitted_current:.3f}"
    )

    assert active_targets == 5

    assert abs(
        normalized_current - 1.0
    ) < 1e-6

    assert abs(
        max_target_current - 20.0
    ) < 1e-6

    assert abs(
        total_transmitted_current - 100.0
    ) < 1e-6

    print(
        "IBI fan-out/current calculation: PASS"
    )

    # ========================================================================
    # LIF threshold sanity
    # ========================================================================

    print(
        "\nTesting receiving-neuron threshold..."
    )

    reset_brains(
        brains
    )

    threshold_test_current = torch.zeros(
        population,
        dtype=torch.float32,
        device=DEVICE,
    )

    threshold_test_current[
        0
    ] = 20.0

    threshold_test_spikes = (
        brains[1].step(
            threshold_test_current
        )
    )

    assert (
        threshold_test_spikes[0].item()
        == 1.0
    )

    print(
        "20-current receiving relay neuron spike: PASS"
    )

    # Reset before actual experiment.
    reset_brains(
        brains
    )

    # ========================================================================
    # Autonomous propagation
    # ========================================================================

    print(
        "\nStarting autonomous propagation..."
    )

    print(
        "External source: B0 relay neuron 0 "
        "at step 1 only."
    )

    print(
        "No manual inter-brain spike copying."
    )

    print(
        f"Relay drive: {RELAY_DRIVE:.1f}"
    )

    print()

    # Previous-step relay spikes.
    previous_spikes = [
        torch.zeros(
            RELAY_SIZE,
            dtype=torch.float32,
            device=DEVICE,
        )
        for _ in range(NUM_BRAINS)
    ]

    propagation_results = []

    first_spike_step = [
        None
        for _ in range(NUM_BRAINS)
    ]

    relay_spike_counts = [
        0
        for _ in range(NUM_BRAINS)
    ]

    unique_relay_neurons = [
        set()
        for _ in range(NUM_BRAINS)
    ]

    per_step_counts = []

    # ========================================================================
    # Synchronous simulation
    # ========================================================================

    for step in range(
        1,
        NUM_STEPS + 1,
    ):

        # --------------------------------------------------------------------
        # Route previous-step spikes.
        # --------------------------------------------------------------------

        incoming_currents = [
            torch.zeros(
                RELAY_SIZE,
                dtype=torch.float32,
                device=DEVICE,
            )
            for _ in range(NUM_BRAINS)
        ]

        for source_brain in range(
            NUM_BRAINS
        ):

            destination_brain = (
                source_brain + 1
            ) % NUM_BRAINS

            interface_output = (
                interfaces[
                    source_brain
                ].propagate(
                    previous_spikes[
                        source_brain
                    ]
                )
            )

            incoming_currents[
                destination_brain
            ] += (
                interface_output
                * RELAY_DRIVE
            )

        # --------------------------------------------------------------------
        # Advance every brain.
        # --------------------------------------------------------------------

        new_spikes = []

        receiving_brains = []

        total_step_relay_spikes = 0

        for brain_index, brain in enumerate(
            brains
        ):

            external_current = torch.zeros(
                population,
                dtype=torch.float32,
                device=DEVICE,
            )

            # Only external source injection.
            if (
                step == 1
                and brain_index == 0
            ):

                external_current[0] = (
                    RELAY_DRIVE
                )

            # Engineered IBI current.
            external_current[
                :RELAY_SIZE
            ] += incoming_currents[
                brain_index
            ]

            # Actual network API.
            spikes = brain.step(
                external_current
            )

            spikes = (
                spikes
                .detach()
                .clone()
            )

            new_spikes.append(
                spikes
            )

            relay_spikes = (
                spikes[
                    :RELAY_SIZE
                ]
            )

            relay_count = int(
                relay_spikes.sum().item()
            )

            total_step_relay_spikes += (
                relay_count
            )

            if relay_count > 0:

                receiving_brains.append(
                    brain_index
                )

                relay_spike_counts[
                    brain_index
                ] += relay_count

                active_indices = (
                    torch.nonzero(
                        relay_spikes > 0,
                        as_tuple=False,
                    )
                    .flatten()
                    .tolist()
                )

                unique_relay_neurons[
                    brain_index
                ].update(
                    active_indices
                )

                if (
                    first_spike_step[
                        brain_index
                    ]
                    is None
                ):

                    first_spike_step[
                        brain_index
                    ] = step

        # --------------------------------------------------------------------
        # Synchronous state transfer.
        # --------------------------------------------------------------------

        previous_spikes = [
            spikes[
                :RELAY_SIZE
            ].detach().clone()
            for spikes in new_spikes
        ]

        propagation_results.append(
            receiving_brains
        )

        per_step_counts.append(
            total_step_relay_spikes
        )

        if receiving_brains:

            labels = [
                f"B{i}"
                for i in receiving_brains
            ]

            print(
                f"Step {step:03d}: "
                f"{labels} "
                f"(relay spikes="
                f"{total_step_relay_spikes:,})"
            )

        else:

            print(
                f"Step {step:03d}: []"
            )

    # ========================================================================
    # First activation report
    # ========================================================================

    print()
    print("=" * 78)
    print(
        "PROPAGATION ANALYSIS"
    )
    print("=" * 78)

    print(
        "\nFirst relay activation by brain:"
    )

    for brain_index in range(
        NUM_BRAINS
    ):

        print(
            f"  B{brain_index:02d}: "
            f"{first_spike_step[brain_index]}"
        )

    # ========================================================================
    # Every brain must activate
    # ========================================================================

    activated_brains = [
        i
        for i in range(NUM_BRAINS)
        if first_spike_step[i] is not None
    ]

    assert len(
        activated_brains
    ) == NUM_BRAINS

    print(
        "\nAll 100 brains activated: PASS"
    )

    # ========================================================================
    # First activation sequence
    # ========================================================================

    first_activation_sequence = []

    seen = set()

    for receiving in (
        propagation_results
    ):

        for brain_index in receiving:

            if brain_index not in seen:

                seen.add(
                    brain_index
                )

                first_activation_sequence.append(
                    brain_index
                )

    print(
        "\nFirst activation sequence:"
    )

    print(
        "  "
        + " -> ".join(
            f"B{i}"
            for i in first_activation_sequence
        )
    )

    expected_sequence = list(
        range(NUM_BRAINS)
    )

    assert (
        first_activation_sequence
        == expected_sequence
    )

    print(
        "100-brain first-pass sequence: PASS"
    )

    # ========================================================================
    # Timing
    # ========================================================================

    print(
        "\nFirst activation timing:"
    )

    for brain_index in range(
        NUM_BRAINS
    ):

        print(
            f"  B{brain_index:02d}: "
            f"step "
            f"{first_spike_step[brain_index]}"
        )

    # Because communication is synchronous:
    #
    # B0 external source -> B0 at step 1
    # B0 spike -> B1 at step 2
    # B1 spike -> B2 at step 3
    #
    # Therefore expected first activation:
    #
    # B0 = 1
    # B1 = 2
    # ...
    # B99 = 100
    #
    # Depending on relay fan-out and recurrent activation, later brains
    # may also activate simultaneously after their first activation.
    timing_pass = True

    for brain_index in range(
        NUM_BRAINS
    ):

        expected = brain_index + 1

        actual = first_spike_step[
            brain_index
        ]

        if actual != expected:

            timing_pass = False

            print(
                f"  TIMING MISMATCH: "
                f"B{brain_index:02d} "
                f"expected step {expected}, "
                f"got {actual}"
            )

    assert timing_pass

    print(
        "Autonomous first-hop timing: PASS"
    )

    # ========================================================================
    # B99 -> B0 return
    # ========================================================================

    b0_activation_steps = []

    for step_index, receiving in enumerate(
        propagation_results,
        start=1,
    ):

        if 0 in receiving:

            b0_activation_steps.append(
                step_index
            )

    print(
        "\nB0 activation steps:"
    )

    print(
        f"  {b0_activation_steps}"
    )

    assert 1 in b0_activation_steps

    assert any(
        step > 1
        for step in b0_activation_steps
    )

    print(
        "B99 -> B0 returning signal: PASS"
    )

    # ========================================================================
    # All links
    # ========================================================================

    print(
        "\nChecking all 100 IBI links..."
    )

    for source_brain in range(
        NUM_BRAINS
    ):

        signal = torch.zeros(
            RELAY_SIZE,
            dtype=torch.float32,
            device=DEVICE,
        )

        signal[0] = 1.0

        output = (
            interfaces[
                source_brain
            ].propagate(
                signal
            )
        )

        assert (
            float(
                output.sum().item()
            )
            > 0
        )

        assert (
            int(
                (output > 0).sum().item()
            )
            == 5
        )

    print(
        "All 100 IBI links carry signal: PASS"
    )

    # ========================================================================
    # Relay diagnostics
    # ========================================================================

    print()
    print("=" * 78)
    print(
        "RELAY POPULATION DIAGNOSTICS"
    )
    print("=" * 78)

    print(
        "\nPer-brain relay activity:"
    )

    for brain_index in range(
        NUM_BRAINS
    ):

        total = relay_spike_counts[
            brain_index
        ]

        unique = len(
            unique_relay_neurons[
                brain_index
            ]
        )

        print(
            f"  B{brain_index:02d}: "
            f"total relay spikes="
            f"{total:,}, "
            f"unique relay neurons="
            f"{unique}"
        )

    print(
        "\nPer-step relay spike totals:"
    )

    for step_index, count in enumerate(
        per_step_counts,
        start=1,
    ):

        if count > 0:

            print(
                f"  Step {step_index:03d}: "
                f"{count:,}"
            )

    # ========================================================================
    # Architecture checks
    # ========================================================================

    print()
    print("=" * 78)
    print(
        "ARCHITECTURE CHECKS"
    )
    print("=" * 78)

    assert len(brains) == 100

    assert all(
        brain.connectome is connectome
        for brain in brains
    )

    assert len(interfaces) == 100

    assert all(
        interface.num_edges == 500
        for interface in interfaces
    )

    assert total_edges == 50_000

    assert len(
        first_activation_sequence
    ) == 100

    print(
        "100 brains: PASS"
    )

    print(
        "13,914,400 total neurons: PASS"
    )

    print(
        "Shared FAFB connectome: PASS"
    )

    print(
        "Independent brain state: PASS"
    )

    print(
        "100 engineered IBI interfaces: PASS"
    )

    print(
        "50,000 engineered IBI edges: PASS"
    )

    print(
        "Autonomous closed-loop propagation: PASS"
    )

    # ========================================================================
    # Final
    # ========================================================================

    print()
    print("=" * 78)
    print(
        "STAGE 5F AUTONOMOUS PROPAGATION: PASS"
    )
    print("=" * 78)

    print()
    print(
        "Locked architecture:"
    )

    print(
        f"  FAFB population/brain: "
        f"{population:,}"
    )

    print(
        f"  Independent brains: "
        f"{NUM_BRAINS}"
    )

    print(
        f"  Total simulated neurons: "
        f"{total_neurons:,}"
    )

    print(
        f"  Relay population/brain: "
        f"{RELAY_SIZE}"
    )

    print(
        f"  IBI edges/interface: "
        f"{EDGES_PER_INTERFACE}"
    )

    print(
        f"  Total engineered IBI edges: "
        f"{total_edges:,}"
    )

    print(
        "  Topology: "
        "B0 -> B1 -> ... -> B99 -> B0"
    )

    print(
        "  Propagation: autonomous"
    )

    print(
        "  External source injections: 1"
    )

    print(
        "  Manual inter-brain copying: 0"
    )

    print()
    print(
        "100-brain autonomous communication "
        "architecture verified."
    )


if __name__ == "__main__":
    main()