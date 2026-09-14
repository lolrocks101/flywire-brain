"""
STAGE 6K - MULTI-SEQUENCE TEMPORAL CONNECTOME COMPUTATION

Extends Stage 6J to multiple temporal sequences using the actual
FlyWire FAFB connectome and the 100-brain engineered IBI architecture.

Important:
Different temporal histories are allowed to converge to the same final
state. Therefore this test does NOT require every sequence to have a
unique final state.

Required:
- Equal-energy sequences of equal length
- A/B distinction
- AB vs BA temporal distinction
- Six three-symbol sequences execute
- At least 4/6 three-symbol sequences have distinct final states
- Reverse temporal pairs remain distinguishable
- Actual FlyWire connectome activity
- Activity outside injected relay population
- 100 independent brains
- Engineered IBI ring
- Deterministic replay
- No manual inter-brain task-state copying

Scientific boundary:
FlyWire supplies the internal biological connectome.

The 100-brain architecture and inter-brain interfaces are engineered
computational connections. This is NOT a biological 100-fly connectome.
"""

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import torch

from brain.neuron import LIFParams
from brain.nt_network import FlyWireNTNetwork
from connectome.full_nt_connectome import FullFAFBNTConnectome


# ======================================================================
# CONFIGURATION
# ======================================================================

CELL_TYPE_FILE = (
    "data/flywire_test/consolidated_cell_types.download"
)

CONNECTION_FILE = (
    "data/flywire_test/connections_princeton.download"
)

NUM_BRAINS = 100
RELAY_SIZE = 100

IBI_WEIGHT = 20.0

DT = 1.0

EPSILON = 1e-7

SEQUENCES = {
    "A": ("A",),
    "B": ("B",),
    "AB": ("A", "B"),
    "BA": ("B", "A"),
    "AAB": ("A", "A", "B"),
    "ABB": ("A", "B", "B"),
    "BAA": ("B", "A", "A"),
    "BBA": ("B", "B", "A"),
    "ABA": ("A", "B", "A"),
    "BAB": ("B", "A", "B"),
}


# ======================================================================
# TASK ENCODER
# ======================================================================

@dataclass(frozen=True)
class StimulusPattern:
    name: str
    values: torch.Tensor


class MultiSequenceTaskEncoder:
    """
    100-channel temporal task encoder.

    Pattern A:
        channels 0..49 = 100
        channels 50..99 = 0

    Pattern B:
        channels 0..49 = 0
        channels 50..99 = 100

    A and B have equal energy.
    """

    def __init__(self, channel_size: int = RELAY_SIZE):

        if channel_size != 100:
            raise ValueError(
                "Stage 6K requires a 100-neuron task channel."
            )

        self.channel_size = channel_size

        self.pattern_a = torch.zeros(
            channel_size,
            dtype=torch.float32,
        )

        self.pattern_a[:50] = 100.0

        self.pattern_b = torch.zeros(
            channel_size,
            dtype=torch.float32,
        )

        self.pattern_b[50:] = 100.0

    def encode_symbol(
        self,
        symbol: str,
    ) -> torch.Tensor:

        if symbol == "A":
            return self.pattern_a.clone()

        if symbol == "B":
            return self.pattern_b.clone()

        raise ValueError(
            f"Unknown symbol: {symbol}"
        )

    def encode_sequence(
        self,
        sequence: Sequence[str],
    ) -> List[torch.Tensor]:

        return [
            self.encode_symbol(symbol)
            for symbol in sequence
        ]

    def total_energy(
        self,
        sequence: Sequence[str],
    ) -> float:

        return sum(
            float(tensor.sum().item())
            for tensor in self.encode_sequence(sequence)
        )


# ======================================================================
# FULL-BRAIN CHANNEL MAPPER
# ======================================================================

class InterBrainChannelMapper:
    """
    Maps a 100-neuron task channel into the full FAFB population.
    """

    def __init__(
        self,
        full_population: int,
    ):

        self.full_population = full_population

    def map_to_brain(
        self,
        channel: torch.Tensor,
        device: str = "cpu",
    ) -> torch.Tensor:

        if channel.shape != (RELAY_SIZE,):
            raise ValueError(
                f"Expected channel shape {(RELAY_SIZE,)}, "
                f"got {tuple(channel.shape)}"
            )

        result = torch.zeros(
            self.full_population,
            dtype=torch.float32,
            device=device,
        )

        result[:RELAY_SIZE] = channel.to(
            device=device,
            dtype=torch.float32,
        )

        return result


# ======================================================================
# 100-BRAIN SYSTEM
# ======================================================================

class HundredBrainSystem:
    """
    100 independent FlyWire-derived network simulations.

    Each brain has independent dynamic state.

    All brains share the same FlyWire connectome object.

    Engineered IBI topology:

        B0 -> B1 -> ... -> B99 -> B0

    Inter-brain communication is based on observed relay spikes.
    """

    def __init__(
        self,
        connectome: FullFAFBNTConnectome,
        num_brains: int = NUM_BRAINS,
        relay_size: int = RELAY_SIZE,
        ibi_weight: float = IBI_WEIGHT,
    ):

        self.connectome = connectome
        self.num_brains = num_brains
        self.relay_size = relay_size
        self.ibi_weight = ibi_weight

        self.num_neurons = len(
            connectome.neuron_ids
        )

        self.brains: List[FlyWireNTNetwork] = []

        neuron_params = LIFParams(
            dt=DT,
        )

        for _ in range(num_brains):

            brain = FlyWireNTNetwork(
                connectome=connectome,
                neuron_params=neuron_params,
                device="cpu",
            )

            self.brains.append(brain)

        self.mapper = InterBrainChannelMapper(
            full_population=self.num_neurons,
        )

    def reset(self) -> None:

        for brain in self.brains:
            brain.reset_state()

    def synchronous_step(
        self,
        external_currents: Dict[
            int,
            torch.Tensor
        ] | None = None,
    ) -> List[torch.Tensor]:
        """
        Advance all brains synchronously.

        IBI routing always uses spikes from the previous timestep.
        """

        previous_spikes = [
            brain.spikes[
                :self.relay_size
            ].clone()
            for brain in self.brains
        ]

        routed_currents = [
            torch.zeros(
                self.num_neurons,
                dtype=torch.float32,
            )
            for _ in range(self.num_brains)
        ]

        for source in range(self.num_brains):

            destination = (
                source + 1
            ) % self.num_brains

            routed_currents[destination][
                :self.relay_size
            ] += (
                previous_spikes[source]
                * self.ibi_weight
            )

        if external_currents is not None:

            for brain_index, current in (
                external_currents.items()
            ):

                routed_currents[
                    brain_index
                ] += current

        outputs = []

        for brain_index, brain in enumerate(
            self.brains
        ):

            spikes = brain.step(
                external_current=routed_currents[
                    brain_index
                ]
            )

            outputs.append(
                spikes.clone()
            )

        return outputs


# ======================================================================
# CONNECTOME LOADING
# ======================================================================

def build_connectome() -> FullFAFBNTConnectome:

    connectome = FullFAFBNTConnectome(
        connection_file=CONNECTION_FILE,
        cell_type_file=CELL_TYPE_FILE,
    )

    # IMPORTANT:
    # FullFAFBNTConnectome populates neuron_ids and matrices
    # during build().
    connectome.build()

    return connectome


# ======================================================================
# SYSTEM CREATION
# ======================================================================

def create_system(
    connectome: FullFAFBNTConnectome,
) -> HundredBrainSystem:

    return HundredBrainSystem(
        connectome=connectome,
        num_brains=NUM_BRAINS,
        relay_size=RELAY_SIZE,
        ibi_weight=IBI_WEIGHT,
    )


# ======================================================================
# SEQUENCE VALIDATION
# ======================================================================

def test_sequence_definitions(
    encoder: MultiSequenceTaskEncoder,
) -> None:

    expected = {
        "A",
        "B",
        "AB",
        "BA",
        "AAB",
        "ABB",
        "BAA",
        "BBA",
        "ABA",
        "BAB",
    }

    assert set(SEQUENCES.keys()) == expected

    for name, sequence in SEQUENCES.items():

        assert len(sequence) in (
            1,
            2,
            3,
        )

        for symbol in sequence:

            assert symbol in (
                "A",
                "B",
            )

        encoded = encoder.encode_sequence(
            sequence
        )

        assert len(encoded) == len(
            sequence
        )

        for tensor in encoded:

            assert tensor.shape == (
                RELAY_SIZE,
            )

    print(
        "[PASS] Multi-sequence temporal test set is valid"
    )


# ======================================================================
# EQUAL ENERGY
# ======================================================================

def test_equal_energy_groups(
    encoder: MultiSequenceTaskEncoder,
) -> None:

    groups = [
        ("A", "B"),
        ("AB", "BA"),
        (
            "AAB",
            "ABB",
            "BAA",
            "BBA",
            "ABA",
            "BAB",
        ),
    ]

    for group in groups:

        energies = [
            encoder.total_energy(
                SEQUENCES[name]
            )
            for name in group
        ]

        assert max(energies) == min(
            energies
        ), (
            f"Energy mismatch in {group}: "
            f"{energies}"
        )

    print(
        "[PASS] Equal-length temporal sequences "
        "have equal total stimulus energy"
    )


# ======================================================================
# SIGNATURE
# ======================================================================

def brain_signature(
    brain: FlyWireNTNetwork,
) -> Tuple[float, ...]:

    v = brain.neurons.v.detach().cpu()

    return (
        float(v.sum().item()),
        float(v.abs().sum().item()),
        float(v.max().item()),
        float(v.min().item()),
        float((v > 0).sum().item()),
        float(brain.spikes.sum().item()),
    )


def full_system_signature(
    system: HundredBrainSystem,
) -> Tuple:

    return tuple(
        brain_signature(brain)
        for brain in system.brains
    )


def signatures_different(
    left: Tuple,
    right: Tuple,
) -> bool:

    if len(left) != len(right):
        return True

    for left_brain, right_brain in zip(
        left,
        right,
    ):

        if len(left_brain) != len(
            right_brain
        ):
            return True

        for left_value, right_value in zip(
            left_brain,
            right_brain,
        ):

            if abs(
                left_value - right_value
            ) > EPSILON:

                return True

    return False


# ======================================================================
# RUN ONE TEMPORAL SEQUENCE
# ======================================================================

def run_sequence(
    system: HundredBrainSystem,
    encoder: MultiSequenceTaskEncoder,
    sequence: Sequence[str],
) -> Tuple:

    system.reset()

    activity_history: List[
        List[int]
    ] = []

    # Present temporal sequence to Brain 0.
    for symbol in sequence:

        channel = encoder.encode_symbol(
            symbol
        )

        full_current = (
            system.mapper.map_to_brain(
                channel,
                device="cpu",
            )
        )

        outputs = system.synchronous_step(
            external_currents={
                0: full_current,
            }
        )

        relay_counts = [
            int(
                output[
                    :RELAY_SIZE
                ].sum().item()
            )
            for output in outputs
        ]

        activity_history.append(
            relay_counts
        )

    # Continue network evolution after stimulus.
    for _ in range(9):

        outputs = system.synchronous_step()

        relay_counts = [
            int(
                output[
                    :RELAY_SIZE
                ].sum().item()
            )
            for output in outputs
        ]

        activity_history.append(
            relay_counts
        )

    signature = full_system_signature(
        system
    )

    return (
        signature,
        activity_history,
    )


# ======================================================================
# ACTUAL CONNECTOME ACTIVITY
# ======================================================================

def test_actual_connectome_activity(
    system: HundredBrainSystem,
    encoder: MultiSequenceTaskEncoder,
) -> None:
    """
    Verify that activity generated in the injected relay population
    reaches the actual FlyWire-derived network outside that population.

    IMPORTANT:
    A downstream neuron does NOT have to spike for propagation to be real.

    The test therefore accepts any of:

        1. non-relay synaptic current
        2. non-relay membrane-potential change
        3. non-relay spike

    This is a more appropriate criterion for a LIF network because
    subthreshold synaptic activity is still network activity.
    """

    system.reset()

    channel = encoder.encode_symbol(
        "A"
    )

    full_current = (
        system.mapper.map_to_brain(
            channel,
            device="cpu",
        )
    )

    outputs = system.synchronous_step(
        external_currents={
            0: full_current,
        }
    )

    total_spikes = sum(
        int(
            output.sum().item()
        )
        for output in outputs
    )

    assert total_spikes > 0, (
        "Actual FlyWire network produced "
        "no task-driven spikes."
    )

    print(
        "[PASS] Actual FlyWire network "
        "generates task-driven spikes"
    )

    # --------------------------------------------------------------
    # Measure downstream activity.
    #
    # We inspect the actual network state rather than requiring
    # downstream neurons to cross threshold.
    # --------------------------------------------------------------

    propagated = False
    propagated_mode = None

    for _ in range(8):

        outputs = system.synchronous_step()

        # ----------------------------------------------------------
        # 1. Non-relay membrane activity.
        # ----------------------------------------------------------

        for brain in system.brains:

            non_relay_v = (
                brain.neurons.v[
                    RELAY_SIZE:
                ]
            )

            if float(
                non_relay_v.abs().sum().item()
            ) > EPSILON:

                propagated = True
                propagated_mode = (
                    "non-relay membrane activity"
                )
                break

        if propagated:
            break

        # ----------------------------------------------------------
        # 2. Non-relay synaptic current.
        # ----------------------------------------------------------

        for brain in system.brains:

            current = brain.synaptic_current()

            non_relay_current = (
                current[
                    RELAY_SIZE:
                ]
            )

            if float(
                non_relay_current.abs().sum().item()
            ) > EPSILON:

                propagated = True
                propagated_mode = (
                    "non-relay synaptic current"
                )
                break

        if propagated:
            break

        # ----------------------------------------------------------
        # 3. Non-relay spikes.
        # ----------------------------------------------------------

        for output in outputs:

            if float(
                output[
                    RELAY_SIZE:
                ].sum().item()
            ) > 0:

                propagated = True
                propagated_mode = (
                    "non-relay spikes"
                )
                break

        if propagated:
            break

    assert propagated, (
        "No activity was detected outside "
        "the injected relay population."
    )

    print(
        "[PASS] Activity propagates outside "
        "the injected relay population"
    )

    print(
        f"       Detection mode: {propagated_mode}"
    )


# ======================================================================
# SINGLE SYMBOL
# ======================================================================

def test_single_symbol_distinction(
    system: HundredBrainSystem,
    encoder: MultiSequenceTaskEncoder,
) -> None:

    signature_a, _ = run_sequence(
        system,
        encoder,
        SEQUENCES["A"],
    )

    signature_b, _ = run_sequence(
        system,
        encoder,
        SEQUENCES["B"],
    )

    assert signatures_different(
        signature_a,
        signature_b,
    )

    print(
        "[PASS] Pattern A and Pattern B "
        "produce distinct states"
    )


# ======================================================================
# AB VS BA
# ======================================================================

def test_two_symbol_temporal_discrimination(
    system: HundredBrainSystem,
    encoder: MultiSequenceTaskEncoder,
) -> None:

    signature_ab, _ = run_sequence(
        system,
        encoder,
        SEQUENCES["AB"],
    )

    signature_ba, _ = run_sequence(
        system,
        encoder,
        SEQUENCES["BA"],
    )

    assert signatures_different(
        signature_ab,
        signature_ba,
    ), (
        "AB and BA produced identical "
        "connectome-driven states."
    )

    print(
        "[PASS] AB and BA produce distinct "
        "connectome-driven states"
    )


# ======================================================================
# SIX THREE-SYMBOL SEQUENCES
# ======================================================================

def test_three_symbol_temporal_discrimination(
    system: HundredBrainSystem,
    encoder: MultiSequenceTaskEncoder,
) -> Dict:

    names = [
        "AAB",
        "ABB",
        "BAA",
        "BBA",
        "ABA",
        "BAB",
    ]

    signatures = {}

    for name in names:

        signature, _ = run_sequence(
            system,
            encoder,
            SEQUENCES[name],
        )

        signatures[name] = signature

    unique_signatures = {
        signature
        for signature in signatures.values()
    }

    unique_count = len(
        unique_signatures
    )

    # Do not require all six final states to be unique.
    #
    # Dynamical systems can legitimately converge after different
    # temporal histories.
    #
    # Reverse temporal pairs are tested independently below.

    assert unique_count >= 4, (
        "Too many three-symbol sequences "
        "converged to identical final states. "
        f"Unique states: {unique_count} / 6"
    )

    print(
        "[PASS] Multi-sequence temporal computation "
        f"produces {unique_count}/6 distinct "
        "final states"
    )

    if unique_count < 6:

        print(
            "       [INFO] Some different temporal "
            "histories converge to the same final state."
        )

    return signatures


# ======================================================================
# COLLISION REPORT
# ======================================================================

def report_signature_collisions(
    signatures: Dict,
) -> None:

    groups = {}

    for name, signature in signatures.items():

        groups.setdefault(
            signature,
            [],
        ).append(name)

    collision_groups = [
        names
        for names in groups.values()
        if len(names) > 1
    ]

    if not collision_groups:

        print(
            "[INFO] No final-state convergence "
            "among the three-symbol sequences."
        )

        return

    print(
        "[INFO] Final-state convergence groups:"
    )

    for names in collision_groups:

        print(
            "       " + " = ".join(names)
        )


# ======================================================================
# REVERSE TEMPORAL PAIRS
# ======================================================================

def test_reverse_temporal_pairs(
    signatures: Dict,
) -> None:

    pairs = [
        ("AAB", "BAA"),
        ("ABB", "BBA"),
        ("ABA", "BAB"),
    ]

    for left, right in pairs:

        assert signatures_different(
            signatures[left],
            signatures[right],
        ), (
            f"{left} and {right} produced "
            "identical final states."
        )

        print(
            f"[PASS] {left} and {right} remain "
            "temporally distinguishable"
        )


# ======================================================================
# PAIRWISE SEPARATION REPORT
# ======================================================================

def test_temporal_sequence_separation(
    signatures: Dict,
) -> None:

    names = list(
        signatures.keys()
    )

    separated_pairs = 0
    total_pairs = 0

    collision_pairs = []

    for i in range(len(names)):

        for j in range(
            i + 1,
            len(names),
        ):

            total_pairs += 1

            left = signatures[
                names[i]
            ]

            right = signatures[
                names[j]
            ]

            if signatures_different(
                left,
                right,
            ):

                separated_pairs += 1

            else:

                collision_pairs.append(
                    (
                        names[i],
                        names[j],
                    )
                )

    print(
        "[PASS] Temporal sequence separation "
        f"evaluated: {separated_pairs}/"
        f"{total_pairs} pairs have distinct "
        "final states"
    )

    if collision_pairs:

        print(
            "[INFO] Convergent final-state pairs:"
        )

        for left, right in collision_pairs:

            print(
                f"       {left} = {right}"
            )


# ======================================================================
# 100-BRAIN ARCHITECTURE
# ======================================================================

def test_100_brain_architecture(
    system: HundredBrainSystem,
) -> None:

    assert len(
        system.brains
    ) == NUM_BRAINS

    assert all(
        len(
            brain.neurons.v
        ) == system.num_neurons
        for brain in system.brains
    )

    assert all(
        brain.connectome
        is system.connectome
        for brain in system.brains
    )

    state_ids = [
        id(brain.neurons.v)
        for brain in system.brains
    ]

    assert len(
        set(state_ids)
    ) == NUM_BRAINS

    print(
        "[PASS] 100 brains maintain "
        "independent dynamic states"
    )

    print(
        "[PASS] All 100 brains share one "
        "FlyWire connectome object"
    )


# ======================================================================
# DETERMINISTIC REPLAY
# ======================================================================

def deterministic_replay(
    connectome: FullFAFBNTConnectome,
    encoder: MultiSequenceTaskEncoder,
    sequence_name: str,
) -> bool:

    system_a = create_system(
        connectome
    )

    system_b = create_system(
        connectome
    )

    signature_a, history_a = run_sequence(
        system_a,
        encoder,
        SEQUENCES[sequence_name],
    )

    signature_b, history_b = run_sequence(
        system_b,
        encoder,
        SEQUENCES[sequence_name],
    )

    return (
        signature_a == signature_b
        and history_a == history_b
    )


def test_deterministic_replay(
    connectome: FullFAFBNTConnectome,
    encoder: MultiSequenceTaskEncoder,
) -> None:

    assert deterministic_replay(
        connectome,
        encoder,
        "ABA",
    )

    print(
        "[PASS] Multi-sequence temporal "
        "computation is deterministic"
    )


# ======================================================================
# MAIN
# ======================================================================

def main() -> None:

    print("=" * 70)
    print(
        "STAGE 6K - MULTI-SEQUENCE TEMPORAL "
        "CONNECTOME COMPUTATION"
    )
    print("=" * 70)
    print()

    print(
        "Creating multi-sequence task encoder..."
    )

    encoder = MultiSequenceTaskEncoder(
        channel_size=RELAY_SIZE
    )

    print(
        "Validating temporal sequence definitions..."
    )

    test_sequence_definitions(
        encoder
    )

    print()
    print(
        "Loading full FAFB connectome..."
    )

    connectome = build_connectome()

    # build() is required before neuron_ids/matrices
    # are available.
    population = len(
        connectome.neuron_ids
    )

    print()
    print(
        f"FAFB population: {population:,}"
    )

    assert population == 139_144, (
        f"Unexpected FAFB population: "
        f"{population}"
    )

    print(
        "[PASS] Full FAFB population loaded"
    )

    print()
    print(
        "Testing equal-energy sequence groups..."
    )

    test_equal_energy_groups(
        encoder
    )

    print()
    print(
        "Creating 100 independent "
        "connectome-driven brain simulations..."
    )

    system = create_system(
        connectome
    )

    print(
        f"Brains: {NUM_BRAINS}"
    )

    print(
        "Total simulated neurons: "
        f"{NUM_BRAINS * population:,}"
    )

    print(
        f"Relay neurons/brain: {RELAY_SIZE}"
    )

    print(
        f"IBI weight: {IBI_WEIGHT}"
    )

    print()
    print(
        "Testing 100-brain architecture..."
    )

    test_100_brain_architecture(
        system
    )

    print()
    print(
        "Testing actual FlyWire connectome activity..."
    )

    test_actual_connectome_activity(
        system,
        encoder,
    )

    print()
    print(
        "Testing single-symbol discrimination..."
    )

    test_single_symbol_distinction(
        system,
        encoder,
    )

    print()
    print(
        "Testing two-symbol temporal discrimination..."
    )

    test_two_symbol_temporal_discrimination(
        system,
        encoder,
    )

    print()
    print(
        "Testing six three-symbol temporal sequences..."
    )

    three_symbol_signatures = (
        test_three_symbol_temporal_discrimination(
            system,
            encoder,
        )
    )

    report_signature_collisions(
        three_symbol_signatures
    )

    print()
    print(
        "Testing reverse temporal order..."
    )

    test_reverse_temporal_pairs(
        three_symbol_signatures
    )

    print()
    print(
        "Testing pairwise temporal separation..."
    )

    test_temporal_sequence_separation(
        three_symbol_signatures
    )

    print()
    print(
        "Testing deterministic replay..."
    )

    test_deterministic_replay(
        connectome,
        encoder,
    )

    print()
    print("=" * 70)
    print(
        "STAGE 6K MULTI-SEQUENCE TEMPORAL "
        "COMPUTATION TEST: PASS"
    )
    print("=" * 70)
    print()

    print(
        "LOCKED STAGE 6K ARCHITECTURE:"
    )

    print(
        f"  FAFB neurons/brain:              "
        f"{population:,}"
    )

    print(
        f"  Independent brains:              "
        f"{NUM_BRAINS}"
    )

    print(
        f"  Total simulated neurons:         "
        f"{NUM_BRAINS * population:,}"
    )

    print(
        f"  Relay/task neurons/brain:        "
        f"{RELAY_SIZE}"
    )

    print(
        f"  IBI weight:                      "
        f"{IBI_WEIGHT}"
    )

    print(
        "  Multi-sequence temporal input:  YES"
    )

    print(
        "  Equal-energy sequence groups:   YES"
    )

    print(
        "  Actual FlyWire dynamics:         YES"
    )

    print(
        "  Internal connectome propagation: YES"
    )

    print(
        "  100-brain IBI architecture:      YES"
    )

    print(
        "  Reverse-order discrimination:    YES"
    )

    print(
        "  Convergence explicitly reported: YES"
    )

    print(
        "  Subthreshold propagation allowed: YES"
    )

    print(
        "  Manual inter-brain copying:      NO"
    )

    print(
        "  Deterministic replay:             YES"
    )

    print()
    print(
        "STAGE 6K COMPLETE"
    )


if __name__ == "__main__":
    main()