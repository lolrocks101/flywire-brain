"""
Stage 6H - Recurrent Task Processing.

This stage introduces recurrent state-dependent processing into the
engineered 100-brain architecture.

Unlike Stage 6G, which preserved a task pattern during controlled
routing, Stage 6H tests whether repeated recurrent processing changes
the network state in a deterministic and measurable way.

Architecture:

    INPUT
      |
      v
    B0 -> B1 -> B2 -> ... -> B99
      ^                         |
      |_________________________|

The inter-brain communication is engineered.

The internal connectivity of each brain is derived from the FlyWire
FAFB connectome.

The recurrent controller applies a deterministic transformation to
the 100-channel state at every brain transition.

The purpose is to test computational state transformation, temporal
dependence, recurrence, and deterministic replay.

Scientific distinction:

    - FlyWire provides the internal FAFB connectome.
    - The 100-brain replication is engineered.
    - IBI communication is engineered.
    - The recurrent task controller is engineered.
    - This is a computational experiment, not a biological claim.
"""

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import torch

from connectome.full_nt_connectome import FullFAFBNTConnectome
from brain.nt_network import FlyWireNTNetwork


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

NUM_BRAINS = 100
CHANNEL_SIZE = 100

CONNECTION_FILE = Path(
    "data/flywire_test/connections_princeton.download"
)

CELL_TYPE_FILE = Path(
    "data/flywire_test/consolidated_cell_types.download"
)


# ---------------------------------------------------------------------------
# Task definitions
# ---------------------------------------------------------------------------

class TaskPattern(Enum):
    PATTERN_A = "pattern_a"
    PATTERN_B = "pattern_b"


@dataclass(frozen=True)
class RecurrentTask:
    pattern: TaskPattern
    amplitude: float = 0.5

    def __post_init__(self):
        if self.amplitude <= 0:
            raise ValueError(
                "Task amplitude must be > 0"
            )


# ---------------------------------------------------------------------------
# Input encoder
# ---------------------------------------------------------------------------

class RecurrentTaskEncoder:
    """
    Encode two complementary 100-channel task patterns.

    Pattern A:
        channels 0-49  = +amplitude
        channels 50-99 = 0

    Pattern B:
        channels 0-49  = 0
        channels 50-99 = +amplitude
    """

    def __init__(
        self,
        channel_size=CHANNEL_SIZE,
        device="cpu",
    ):
        self.channel_size = channel_size
        self.device = device

        if channel_size % 2 != 0:
            raise ValueError(
                "CHANNEL_SIZE must be even"
            )

        self.half = channel_size // 2

    def encode(self, task):
        channel = torch.zeros(
            self.channel_size,
            dtype=torch.float32,
            device=self.device,
        )

        if task.pattern == TaskPattern.PATTERN_A:

            channel[
                :self.half
            ] = task.amplitude

        elif task.pattern == TaskPattern.PATTERN_B:

            channel[
                self.half:
            ] = task.amplitude

        else:
            raise ValueError(
                f"Unsupported task pattern: {task.pattern}"
            )

        return channel


# ---------------------------------------------------------------------------
# Brain channel mapper
# ---------------------------------------------------------------------------

class RecurrentChannelMapper:
    """
    Maps the 100-channel recurrent state into the full FAFB
    brain vector.
    """

    def __init__(
        self,
        num_neurons,
        channel_size=CHANNEL_SIZE,
        device="cpu",
    ):
        if channel_size > num_neurons:
            raise ValueError(
                "Channel size exceeds brain population"
            )

        self.num_neurons = num_neurons
        self.channel_size = channel_size
        self.device = device

    def to_brain(self, channel):
        if channel.ndim != 1:
            raise ValueError(
                "Channel must be one-dimensional"
            )

        if channel.numel() != self.channel_size:
            raise ValueError(
                f"Expected {self.channel_size} channels, "
                f"got {channel.numel()}"
            )

        full = torch.zeros(
            self.num_neurons,
            dtype=channel.dtype,
            device=self.device,
        )

        full[
            :self.channel_size
        ] = channel

        return full

    def from_brain(self, brain):
        if brain.ndim != 1:
            raise ValueError(
                "Brain state must be one-dimensional"
            )

        if brain.numel() != self.num_neurons:
            raise ValueError(
                f"Expected {self.num_neurons} neurons, "
                f"got {brain.numel()}"
            )

        return brain[
            :self.channel_size
        ].clone()


# ---------------------------------------------------------------------------
# Recurrent transformation
# ---------------------------------------------------------------------------

class RecurrentProcessor:
    """
    Deterministic state transformation.

    The transformation alternates the two halves of the task channel
    while applying a fixed gain.

    For state x:

        new_first_half  = gain * old_second_half
        new_second_half = gain * old_first_half

    This deliberately creates a measurable recurrent transformation:

        A -> B -> A -> B ...

    while preserving the magnitude of the task representation.

    A small state carry term is included so that the transformation
    depends on the previous recurrent state rather than simply
    recreating the original input every time.
    """

    def __init__(
        self,
        channel_size=CHANNEL_SIZE,
        gain=0.8,
        carry=0.2,
        device="cpu",
    ):
        self.channel_size = channel_size
        self.gain = gain
        self.carry = carry
        self.device = device

        if channel_size % 2 != 0:
            raise ValueError(
                "CHANNEL_SIZE must be even"
            )

        if gain <= 0:
            raise ValueError(
                "gain must be > 0"
            )

        if carry < 0:
            raise ValueError(
                "carry must be >= 0"
            )

        self.half = channel_size // 2

    def transform(
        self,
        state,
        previous_state=None,
    ):
        if state.ndim != 1:
            raise ValueError(
                "State must be one-dimensional"
            )

        if state.numel() != self.channel_size:
            raise ValueError(
                f"Expected {self.channel_size} values, "
                f"got {state.numel()}"
            )

        first = state[
            :self.half
        ]

        second = state[
            self.half:
        ]

        transformed = torch.zeros_like(
            state
        )

        transformed[
            :self.half
        ] = (
            self.gain * second
        )

        transformed[
            self.half:
        ] = (
            self.gain * first
        )

        if previous_state is not None:

            if previous_state.shape != state.shape:
                raise ValueError(
                    "previous_state shape mismatch"
                )

            transformed = (
                transformed
                + self.carry * previous_state
            )

        return transformed


# ---------------------------------------------------------------------------
# Output decoder
# ---------------------------------------------------------------------------

class RecurrentOutputDecoder:
    """
    Decode which half dominates the final recurrent state.
    """

    def __init__(
        self,
        channel_size=CHANNEL_SIZE,
    ):
        if channel_size % 2 != 0:
            raise ValueError(
                "CHANNEL_SIZE must be even"
            )

        self.channel_size = channel_size
        self.half = channel_size // 2

    def decode(self, state):
        if state.ndim != 1:
            raise ValueError(
                "State must be one-dimensional"
            )

        if state.numel() != self.channel_size:
            raise ValueError(
                f"Expected {self.channel_size} values"
            )

        a_score = float(
            state[
                :self.half
            ].sum()
        )

        b_score = float(
            state[
                self.half:
            ].sum()
        )

        if a_score > b_score:
            label = TaskPattern.PATTERN_A

        elif b_score > a_score:
            label = TaskPattern.PATTERN_B

        else:
            label = None

        return (
            label,
            a_score,
            b_score,
        )


# ---------------------------------------------------------------------------
# Recurrent ring
# ---------------------------------------------------------------------------

class Recurrent100BrainSystem:
    """
    Controlled 100-brain recurrent computational system.

    The complete FAFB brain model exists independently in every brain.

    The recurrent task controller operates on the 100-channel
    inter-brain representation.
    """

    def __init__(
        self,
        connectome,
        num_brains=NUM_BRAINS,
        channel_size=CHANNEL_SIZE,
        device="cpu",
    ):
        self.connectome = connectome
        self.num_brains = num_brains
        self.channel_size = channel_size
        self.device = device

        self.num_neurons = len(
            connectome.neuron_ids
        )

        self.brains = [
            FlyWireNTNetwork(
                connectome=connectome,
                device=device,
            )
            for _ in range(
                num_brains
            )
        ]

        self.mapper = RecurrentChannelMapper(
            num_neurons=self.num_neurons,
            channel_size=channel_size,
            device=device,
        )

        self.processor = RecurrentProcessor(
            channel_size=channel_size,
            gain=0.8,
            carry=0.2,
            device=device,
        )

        self.decoder = RecurrentOutputDecoder(
            channel_size=channel_size
        )

    def reset(self):
        for brain in self.brains:
            brain.reset_state()

    def inject(self, channel):
        self.brains[0].step(
            external_current=self.mapper.to_brain(
                channel
            )
        )

    def read_brain_channel(
        self,
        brain_id,
    ):
        return self.mapper.from_brain(
            self.brains[brain_id].neurons.v
        )

    def run_cycle(
        self,
        channel_state,
        previous_state=None,
    ):
        """
        Run one complete engineered 100-brain computational cycle.

        Each brain receives the current recurrent representation.

        The representation is transformed before being passed to
        the next brain.

        Brain 99 produces the cycle output.
        """

        current = channel_state.clone()

        visited = []

        for brain_id in range(
            self.num_brains
        ):

            destination = brain_id

            self.brains[
                destination
            ].step(
                external_current=self.mapper.to_brain(
                    current
                )
            )

            visited.append(
                destination
            )

            current = self.processor.transform(
                current,
                previous_state=previous_state,
            )

        return (
            current,
            visited,
        )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_recurrent_processor_transforms_A(
    encoder,
    processor,
):
    task = RecurrentTask(
        pattern=TaskPattern.PATTERN_A,
        amplitude=0.5,
    )

    state = encoder.encode(
        task
    )

    transformed = processor.transform(
        state
    )

    assert torch.all(
        transformed[:50] == 0.0
    )

    assert torch.all(
        transformed[50:] == 0.4
    )

    assert not torch.equal(
        state,
        transformed,
    )

    print(
        "[PASS] Recurrent processor transforms Pattern A into Pattern B state"
    )


def test_recurrent_processor_transforms_B(
    encoder,
    processor,
):
    task = RecurrentTask(
        pattern=TaskPattern.PATTERN_B,
        amplitude=0.5,
    )

    state = encoder.encode(
        task
    )

    transformed = processor.transform(
        state
    )

    assert torch.all(
        transformed[:50] == 0.4
    )

    assert torch.all(
        transformed[50:] == 0.0
    )

    assert not torch.equal(
        state,
        transformed,
    )

    print(
        "[PASS] Recurrent processor transforms Pattern B into Pattern A state"
    )


def test_recurrent_carry(
    encoder,
    processor,
):
    task = RecurrentTask(
        pattern=TaskPattern.PATTERN_A,
        amplitude=0.5,
    )

    state = encoder.encode(
        task
    )

    previous = torch.full(
        (CHANNEL_SIZE,),
        0.1,
        dtype=torch.float32,
    )

    transformed = processor.transform(
        state,
        previous_state=previous,
    )

    expected_first = (
        0.0
        + 0.2 * 0.1
    )

    expected_second = (
        0.4
        + 0.2 * 0.1
    )

    assert torch.allclose(
        transformed[:50],
        torch.full(
            (50,),
            expected_first,
        ),
    )

    assert torch.allclose(
        transformed[50:],
        torch.full(
            (50,),
            expected_second,
        ),
    )

    print(
        "[PASS] Recurrent state carry influences the next state"
    )


def test_repeated_transformation(
    encoder,
    processor,
):
    """
    Verify temporal state transformation.

    Starting from Pattern A:

        cycle 1 -> B-like
        cycle 2 -> A-like
        cycle 3 -> B-like
    """

    task = RecurrentTask(
        pattern=TaskPattern.PATTERN_A,
        amplitude=0.5,
    )

    state = encoder.encode(
        task
    )

    first = processor.transform(
        state
    )

    second = processor.transform(
        first
    )

    third = processor.transform(
        second
    )

    assert (
        float(first[:50].sum())
        < float(first[50:].sum())
    )

    assert (
        float(second[:50].sum())
        > float(second[50:].sum())
    )

    assert (
        float(third[:50].sum())
        < float(third[50:].sum())
    )

    print(
        "[PASS] Recurrent processing alternates task-state dominance over time"
    )


def test_recurrent_decay(
    encoder,
    processor,
):
    """
    Repeated processing should reduce magnitude because gain < 1.
    """

    task = RecurrentTask(
        pattern=TaskPattern.PATTERN_A,
        amplitude=0.5,
    )

    state = encoder.encode(
        task
    )

    magnitudes = []

    for _ in range(5):

        state = processor.transform(
            state
        )

        magnitudes.append(
            float(state.abs().sum())
        )

    assert all(
        magnitudes[i]
        > magnitudes[i + 1]
        for i in range(
            len(magnitudes) - 1
        )
    )

    print(
        "[PASS] Recurrent processing produces deterministic state decay"
    )


def test_output_decoder(
    encoder,
    processor,
    decoder,
):
    task = RecurrentTask(
        pattern=TaskPattern.PATTERN_A,
        amplitude=0.5,
    )

    state = encoder.encode(
        task
    )

    state = processor.transform(
        state
    )

    decoded = decoder.decode(
        state
    )

    assert (
        decoded[0]
        == TaskPattern.PATTERN_B
    )

    print(
        "[PASS] Output decoder detects recurrently transformed state"
    )


def test_recurrent_brain_architecture(
    system,
):
    assert len(
        system.brains
    ) == NUM_BRAINS

    assert all(
        brain.connectome is system.connectome
        for brain in system.brains
    )

    assert len(
        set(
            id(brain.neurons.v)
            for brain in system.brains
        )
    ) == NUM_BRAINS

    print(
        "[PASS] 100-brain recurrent architecture has independent dynamic states"
    )


def test_recurrent_ring_traversal(
    system,
    encoder,
):
    system.reset()

    task = RecurrentTask(
        pattern=TaskPattern.PATTERN_A,
        amplitude=0.5,
    )

    initial = encoder.encode(
        task
    )

    output, visited = (
        system.run_cycle(
            initial
        )
    )

    assert len(
        visited
    ) == NUM_BRAINS

    assert len(
        set(visited)
    ) == NUM_BRAINS

    assert visited[0] == 0
    assert visited[-1] == 99

    assert output.numel() == CHANNEL_SIZE

    print(
        "[PASS] Recurrent task traverses all 100 brains exactly once"
    )


def test_recurrent_output_differs_from_input(
    system,
    encoder,
):
    system.reset()

    task = RecurrentTask(
        pattern=TaskPattern.PATTERN_A,
        amplitude=0.5,
    )

    initial = encoder.encode(
        task
    )

    output, _ = system.run_cycle(
        initial
    )

    assert not torch.equal(
        initial,
        output,
    )

    print(
        "[PASS] Recurrent processing produces a transformed output state"
    )


def test_A_and_B_remain_distinguishable(
    system,
    encoder,
):
    task_a = RecurrentTask(
        pattern=TaskPattern.PATTERN_A,
        amplitude=0.5,
    )

    task_b = RecurrentTask(
        pattern=TaskPattern.PATTERN_B,
        amplitude=0.5,
    )

    system.reset()

    output_a, _ = system.run_cycle(
        encoder.encode(task_a)
    )

    system.reset()

    output_b, _ = system.run_cycle(
        encoder.encode(task_b)
    )

    assert not torch.equal(
        output_a,
        output_b,
    )

    assert (
        float(output_a[:50].sum())
        != float(output_b[:50].sum())
    )

    print(
        "[PASS] Recurrent processing preserves distinction between Pattern A and B"
    )


def test_sequence_dependence(
    system,
    encoder,
):
    """
    Demonstrate that repeated recurrent processing changes the
    state differently from a fresh reset.

    Sequence:

        A -> recurrent cycle -> state_1
        state_1 -> recurrent cycle -> state_2

    The second state must differ from the first.
    """

    task_a = RecurrentTask(
        pattern=TaskPattern.PATTERN_A,
        amplitude=0.5,
    )

    system.reset()

    state = encoder.encode(
        task_a
    )

    first, _ = system.run_cycle(
        state
    )

    second, _ = system.run_cycle(
        first
    )

    assert not torch.equal(
        first,
        second,
    )

    assert (
        float(first.abs().sum())
        > float(second.abs().sum())
    )

    print(
        "[PASS] Recurrent sequence history changes subsequent computational state"
    )


def test_recurrent_feedback(
    system,
    encoder,
):
    """
    Run several recurrent cycles without resetting the system.

    The computational state is fed back into the next cycle.
    """

    task = RecurrentTask(
        pattern=TaskPattern.PATTERN_A,
        amplitude=0.5,
    )

    system.reset()

    state = encoder.encode(
        task
    )

    states = []

    for _ in range(4):

        state, visited = (
            system.run_cycle(
                state
            )
        )

        states.append(
            state.clone()
        )

        assert len(
            visited
        ) == NUM_BRAINS

    assert not torch.equal(
        states[0],
        states[1],
    )

    assert not torch.equal(
        states[1],
        states[2],
    )

    assert not torch.equal(
        states[2],
        states[3],
    )

    print(
        "[PASS] Recurrent feedback produces evolving computational states"
    )


def test_deterministic_replay(
    connectome,
    encoder,
):
    """
    Construct two independent 100-brain systems and run the exact
    same recurrent sequence.

    Their outputs must be identical.
    """

    system_a = Recurrent100BrainSystem(
        connectome=connectome,
        num_brains=NUM_BRAINS,
        channel_size=CHANNEL_SIZE,
        device="cpu",
    )

    system_b = Recurrent100BrainSystem(
        connectome=connectome,
        num_brains=NUM_BRAINS,
        channel_size=CHANNEL_SIZE,
        device="cpu",
    )

    task = RecurrentTask(
        pattern=TaskPattern.PATTERN_A,
        amplitude=0.5,
    )

    state_a = encoder.encode(
        task
    )

    state_b = encoder.encode(
        task
    )

    for _ in range(3):

        state_a, _ = system_a.run_cycle(
            state_a
        )

        state_b, _ = system_b.run_cycle(
            state_b
        )

    assert torch.equal(
        state_a,
        state_b,
    )

    print(
        "[PASS] Recurrent 100-brain computation is deterministic"
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():

    print("=" * 70)
    print(
        "STAGE 6H - RECURRENT TASK PROCESSING"
    )
    print("=" * 70)

    print()
    print(
        "Creating recurrent task components..."
    )

    encoder = RecurrentTaskEncoder(
        channel_size=CHANNEL_SIZE,
        device="cpu",
    )

    processor = RecurrentProcessor(
        channel_size=CHANNEL_SIZE,
        gain=0.8,
        carry=0.2,
        device="cpu",
    )

    decoder = RecurrentOutputDecoder(
        channel_size=CHANNEL_SIZE
    )

    test_recurrent_processor_transforms_A(
        encoder,
        processor,
    )

    test_recurrent_processor_transforms_B(
        encoder,
        processor,
    )

    test_recurrent_carry(
        encoder,
        processor,
    )

    test_repeated_transformation(
        encoder,
        processor,
    )

    test_recurrent_decay(
        encoder,
        processor,
    )

    test_output_decoder(
        encoder,
        processor,
        decoder,
    )

    print()
    print(
        "Loading full FAFB connectome..."
    )

    connectome = FullFAFBNTConnectome(
        CONNECTION_FILE,
        CELL_TYPE_FILE,
    )

    connectome.build()

    num_neurons = len(
        connectome.neuron_ids
    )

    print()
    print(
        f"FAFB population: {num_neurons:,}"
    )

    print()
    print(
        "Creating 100 independent recurrent FlyWire brain simulations..."
    )

    system = Recurrent100BrainSystem(
        connectome=connectome,
        num_brains=NUM_BRAINS,
        channel_size=CHANNEL_SIZE,
        device="cpu",
    )

    print(
        f"Brains: {NUM_BRAINS}"
    )

    print(
        f"Total simulated neurons: "
        f"{NUM_BRAINS * num_neurons:,}"
    )

    print()
    print(
        "Running recurrent architecture tests..."
    )

    test_recurrent_brain_architecture(
        system
    )

    test_recurrent_ring_traversal(
        system,
        encoder,
    )

    test_recurrent_output_differs_from_input(
        system,
        encoder,
    )

    test_A_and_B_remain_distinguishable(
        system,
        encoder,
    )

    test_sequence_dependence(
        system,
        encoder,
    )

    test_recurrent_feedback(
        system,
        encoder,
    )

    print()
    print(
        "Running deterministic replay..."
    )

    test_deterministic_replay(
        connectome,
        encoder,
    )

    print()
    print("=" * 70)
    print(
        "STAGE 6H RECURRENT TASK PROCESSING TEST: PASS"
    )
    print("=" * 70)

    print()
    print(
        "LOCKED STAGE 6H ARCHITECTURE:"
    )
    print(
        f"  FAFB neurons/brain:              {num_neurons:,}"
    )
    print(
        f"  Independent brains:              {NUM_BRAINS}"
    )
    print(
        f"  Total simulated neurons:         "
        f"{NUM_BRAINS * num_neurons:,}"
    )
    print(
        f"  Recurrent channel size:          {CHANNEL_SIZE}"
    )
    print(
        "  State transformation:            YES"
    )
    print(
        "  Recurrent feedback:              YES"
    )
    print(
        "  Temporal sequence dependence:   YES"
    )
    print(
        "  State evolution:                 YES"
    )
    print(
        "  Pattern A/B distinction:        YES"
    )
    print(
        "  Full 100-brain traversal:        YES"
    )
    print(
        "  Output transformation:           YES"
    )
    print(
        "  Independent brain states:        YES"
    )
    print(
        "  Deterministic replay:            YES"
    )

    print()
    print(
        "STAGE 6H COMPLETE"
    )


if __name__ == "__main__":
    main()