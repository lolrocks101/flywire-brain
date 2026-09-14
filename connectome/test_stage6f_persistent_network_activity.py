"""
Stage 6F - Persistent Inter-Brain Network Activity.

Tests temporal persistence of engineered inter-brain communication
signals across multiple timesteps.

This stage verifies:

    - sustained excitatory input
    - sustained inhibitory input
    - membrane integration over time
    - repeated multi-timestep signals
    - signal termination
    - absence of residual external current after termination
    - simultaneous persistent signals
    - 100-brain compatibility
    - deterministic replay

Scientific distinction:
    - FlyWire supplies the internal FAFB connectome.
    - The 100-brain replication is engineered.
    - Inter-brain communication is engineered.
    - Persistent activity here is a property of this simulation,
      not a claim about biological inter-fly communication.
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
# Signal definitions
# ---------------------------------------------------------------------------

class PersistentSignalType(Enum):
    EXCITATORY = "excitatory"
    INHIBITORY = "inhibitory"


@dataclass(frozen=True)
class PersistentIBISignal:
    source_brain: int
    destination_brain: int
    signal_type: PersistentSignalType
    amplitude: float
    start_timestep: int
    duration: int

    def __post_init__(self):
        if self.source_brain < 0:
            raise ValueError(
                "source_brain must be >= 0"
            )

        if self.destination_brain < 0:
            raise ValueError(
                "destination_brain must be >= 0"
            )

        if self.amplitude < 0:
            raise ValueError(
                "amplitude must be >= 0"
            )

        if self.start_timestep < 0:
            raise ValueError(
                "start_timestep must be >= 0"
            )

        if self.duration <= 0:
            raise ValueError(
                "duration must be > 0"
            )

    @property
    def end_timestep(self):
        return (
            self.start_timestep
            + self.duration
        )

    def active(self, timestep):
        return (
            self.start_timestep
            <= timestep
            < self.end_timestep
        )


# ---------------------------------------------------------------------------
# Encoder
# ---------------------------------------------------------------------------

class PersistentIBIEncoder:
    """
    Converts a time-dependent IBI signal into a 100-neuron
    channel vector.

    EXCITATORY -> positive current
    INHIBITORY -> negative current
    """

    def __init__(
        self,
        channel_size=CHANNEL_SIZE,
        device="cpu",
    ):
        self.channel_size = channel_size
        self.device = device

    def encode(
        self,
        signal,
        timestep,
    ):
        output = torch.zeros(
            self.channel_size,
            dtype=torch.float32,
            device=self.device,
        )

        if not signal.active(timestep):
            return output

        if signal.signal_type == PersistentSignalType.EXCITATORY:
            output[:] = signal.amplitude

        elif signal.signal_type == PersistentSignalType.INHIBITORY:
            output[:] = -signal.amplitude

        else:
            raise ValueError(
                f"Unsupported signal type: "
                f"{signal.signal_type}"
            )

        return output


# ---------------------------------------------------------------------------
# Channel mapper
# ---------------------------------------------------------------------------

class PersistentIBIChannelMapper:
    """
    Maps the 100-neuron engineered IBI channel into the
    complete FAFB brain vector.
    """

    def __init__(
        self,
        num_neurons,
        channel_size=CHANNEL_SIZE,
        device="cpu",
    ):
        if channel_size > num_neurons:
            raise ValueError(
                "channel_size cannot exceed num_neurons"
            )

        self.num_neurons = num_neurons
        self.channel_size = channel_size
        self.device = device

    def to_brain(
        self,
        channel_signal,
    ):
        if channel_signal.ndim != 1:
            raise ValueError(
                "channel_signal must be 1-D"
            )

        if channel_signal.numel() != self.channel_size:
            raise ValueError(
                f"Expected {self.channel_size} channel values, "
                f"got {channel_signal.numel()}"
            )

        brain_signal = torch.zeros(
            self.num_neurons,
            dtype=channel_signal.dtype,
            device=self.device,
        )

        brain_signal[
            :self.channel_size
        ] = channel_signal

        return brain_signal


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------

def route_persistent_signals(
    brains,
    signals,
    encoder,
    mapper,
    timestep,
):
    """
    Encode and route every active signal for one timestep.

    Signals targeting the same destination are accumulated
    before the destination brain advances.
    """

    routed = {}

    for signal in signals:

        channel = encoder.encode(
            signal,
            timestep,
        )

        if torch.count_nonzero(channel).item() == 0:
            continue

        full_signal = mapper.to_brain(
            channel
        )

        destination = signal.destination_brain

        if destination not in routed:
            routed[destination] = torch.zeros_like(
                full_signal
            )

        routed[destination] += full_signal

    for destination, current in routed.items():

        brains[destination].step(
            external_current=current
        )

    return routed


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_signal_activation_window(
    encoder,
):
    """
    Verify exact start/end timing.

    Signal:
        starts at t=2
        lasts 3 timesteps
        active at t=2,3,4
        inactive at t=0,1,5
    """

    signal = PersistentIBISignal(
        source_brain=0,
        destination_brain=1,
        signal_type=PersistentSignalType.EXCITATORY,
        amplitude=2.0,
        start_timestep=2,
        duration=3,
    )

    assert not signal.active(0)
    assert not signal.active(1)

    assert signal.active(2)
    assert signal.active(3)
    assert signal.active(4)

    assert not signal.active(5)

    for timestep in [0, 1, 5, 6]:
        encoded = encoder.encode(
            signal,
            timestep,
        )

        assert torch.all(
            encoded == 0.0
        )

    for timestep in [2, 3, 4]:
        encoded = encoder.encode(
            signal,
            timestep,
        )

        assert torch.all(
            encoded == 2.0
        )

    print(
        "[PASS] Persistent signal activation window is exact"
    )


def test_sustained_excitatory(
    brains,
    encoder,
    mapper,
):
    """
    Apply a subthreshold excitatory current continuously.

    The membrane should integrate upward over repeated timesteps.
    """

    destination = 1

    brains[destination].reset_state()

    signal = PersistentIBISignal(
        source_brain=0,
        destination_brain=destination,
        signal_type=PersistentSignalType.EXCITATORY,
        amplitude=0.5,
        start_timestep=0,
        duration=5,
    )

    membrane_sums = []

    for timestep in range(5):

        before = (
            brains[destination]
            .neurons
            .v[:CHANNEL_SIZE]
            .clone()
        )

        route_persistent_signals(
            brains,
            [signal],
            encoder,
            mapper,
            timestep,
        )

        after = (
            brains[destination]
            .neurons
            .v[:CHANNEL_SIZE]
            .clone()
        )

        assert torch.all(
            after > before
        )

        membrane_sums.append(
            float(after.sum())
        )

    assert all(
        membrane_sums[i]
        < membrane_sums[i + 1]
        for i in range(
            len(membrane_sums) - 1
        )
    )

    print(
        "[PASS] Sustained EXCITATORY input integrates over time"
    )


def test_sustained_inhibitory(
    brains,
    encoder,
    mapper,
):
    """
    Start neurons above rest and apply sustained inhibition.

    The membrane should decrease over repeated timesteps.
    """

    destination = 2

    brains[destination].reset_state()

    brains[destination].neurons.v[
        :CHANNEL_SIZE
    ] = 0.8

    signal = PersistentIBISignal(
        source_brain=0,
        destination_brain=destination,
        signal_type=PersistentSignalType.INHIBITORY,
        amplitude=0.5,
        start_timestep=0,
        duration=5,
    )

    membrane_sums = []

    for timestep in range(5):

        before = (
            brains[destination]
            .neurons
            .v[:CHANNEL_SIZE]
            .clone()
        )

        route_persistent_signals(
            brains,
            [signal],
            encoder,
            mapper,
            timestep,
        )

        after = (
            brains[destination]
            .neurons
            .v[:CHANNEL_SIZE]
            .clone()
        )

        assert torch.all(
            after < before
        )

        membrane_sums.append(
            float(after.sum())
        )

    assert all(
        membrane_sums[i]
        > membrane_sums[i + 1]
        for i in range(
            len(membrane_sums) - 1
        )
    )

    print(
        "[PASS] Sustained INHIBITORY input integrates over time"
    )


def test_signal_termination(
    brains,
    encoder,
    mapper,
):
    """
    Apply excitation for three timesteps, then terminate it.

    After termination, the IBI external current must become zero.
    The brain itself may continue its normal membrane dynamics,
    but no external IBI current may remain.
    """

    destination = 3

    brains[destination].reset_state()

    signal = PersistentIBISignal(
        source_brain=0,
        destination_brain=destination,
        signal_type=PersistentSignalType.EXCITATORY,
        amplitude=0.5,
        start_timestep=0,
        duration=3,
    )

    active_currents = []

    for timestep in range(3):

        routed = route_persistent_signals(
            brains,
            [signal],
            encoder,
            mapper,
            timestep,
        )

        assert destination in routed

        active_currents.append(
            routed[destination]
            .clone()
        )

    for current in active_currents:
        assert torch.all(
            current[:CHANNEL_SIZE] == 0.5
        )

    terminated = route_persistent_signals(
        brains,
        [signal],
        encoder,
        mapper,
        timestep=3,
    )

    assert destination not in terminated

    print(
        "[PASS] Persistent IBI signal terminates with zero external drive"
    )


def test_delayed_signal(
    brains,
    encoder,
    mapper,
):
    """
    Signal begins at timestep 4.

    Earlier timesteps must not affect the destination.
    """

    destination = 4

    brains[destination].reset_state()

    signal = PersistentIBISignal(
        source_brain=0,
        destination_brain=destination,
        signal_type=PersistentSignalType.EXCITATORY,
        amplitude=0.5,
        start_timestep=4,
        duration=2,
    )

    before = (
        brains[destination]
        .neurons
        .v
        .clone()
    )

    for timestep in range(4):

        routed = route_persistent_signals(
            brains,
            [signal],
            encoder,
            mapper,
            timestep,
        )

        assert destination not in routed

    after_wait = (
        brains[destination]
        .neurons
        .v
        .clone()
    )

    assert torch.equal(
        before,
        after_wait,
    )

    routed = route_persistent_signals(
        brains,
        [signal],
        encoder,
        mapper,
        timestep=4,
    )

    assert destination in routed

    assert torch.all(
        brains[destination]
        .neurons
        .v[:CHANNEL_SIZE]
        > before[:CHANNEL_SIZE]
    )

    print(
        "[PASS] Delayed persistent signal begins at exact timestep"
    )


def test_simultaneous_persistent_signals(
    brains,
    encoder,
    mapper,
):
    """
    Three signals operate simultaneously:

        B0 -> B10 : EXCITATORY +0.5
        B1 -> B10 : EXCITATORY +0.25
        B2 -> B20 : INHIBITORY -0.5

    B10 receives +0.75 total.
    B20 receives -0.5.
    """

    brains[10].reset_state()
    brains[20].reset_state()

    brains[20].neurons.v[
        :CHANNEL_SIZE
    ] = 0.8

    signals = [
        PersistentIBISignal(
            source_brain=0,
            destination_brain=10,
            signal_type=PersistentSignalType.EXCITATORY,
            amplitude=0.5,
            start_timestep=0,
            duration=4,
        ),
        PersistentIBISignal(
            source_brain=1,
            destination_brain=10,
            signal_type=PersistentSignalType.EXCITATORY,
            amplitude=0.25,
            start_timestep=0,
            duration=4,
        ),
        PersistentIBISignal(
            source_brain=2,
            destination_brain=20,
            signal_type=PersistentSignalType.INHIBITORY,
            amplitude=0.5,
            start_timestep=0,
            duration=4,
        ),
    ]

    before10 = (
        brains[10]
        .neurons
        .v[:CHANNEL_SIZE]
        .clone()
    )

    before20 = (
        brains[20]
        .neurons
        .v[:CHANNEL_SIZE]
        .clone()
    )

    routed = route_persistent_signals(
        brains,
        signals,
        encoder,
        mapper,
        timestep=0,
    )

    assert 10 in routed
    assert 20 in routed

    assert torch.all(
        routed[10][:CHANNEL_SIZE]
        == 0.75
    )

    assert torch.all(
        routed[20][:CHANNEL_SIZE]
        == -0.5
    )

    assert torch.all(
        brains[10]
        .neurons
        .v[:CHANNEL_SIZE]
        > before10
    )

    assert torch.all(
        brains[20]
        .neurons
        .v[:CHANNEL_SIZE]
        < before20
    )

    print(
        "[PASS] Simultaneous persistent signals coexist correctly"
    )


def test_persistent_signal_cancellation(
    brains,
    encoder,
    mapper,
):
    """
    Persistent excitation and inhibition of equal amplitude
    target the same brain for multiple timesteps.

    Net external IBI current must remain zero.
    """

    destination = 30

    brains[destination].reset_state()

    signals = [
        PersistentIBISignal(
            source_brain=0,
            destination_brain=destination,
            signal_type=PersistentSignalType.EXCITATORY,
            amplitude=0.5,
            start_timestep=0,
            duration=4,
        ),
        PersistentIBISignal(
            source_brain=1,
            destination_brain=destination,
            signal_type=PersistentSignalType.INHIBITORY,
            amplitude=0.5,
            start_timestep=0,
            duration=4,
        ),
    ]

    before = (
        brains[destination]
        .neurons
        .v
        .clone()
    )

    for timestep in range(4):

        routed = route_persistent_signals(
            brains,
            signals,
            encoder,
            mapper,
            timestep,
        )

        assert destination in routed

        assert torch.all(
            routed[destination] == 0.0
        )

        after = (
            brains[destination]
            .neurons
            .v
            .clone()
        )

        assert torch.equal(
            after,
            before,
        )

    print(
        "[PASS] Persistent EXCITATORY/INHIBITORY cancellation remains exact"
    )


def test_persistent_100_brain_compatibility(
    encoder,
    mapper,
):
    """
    Create one persistent signal for every brain in the
    100-brain ring.

    Even brain IDs send excitation.
    Odd brain IDs send inhibition.
    """

    signals = []

    for brain_id in range(
        NUM_BRAINS
    ):

        destination = (
            brain_id + 1
        ) % NUM_BRAINS

        signal_type = (
            PersistentSignalType.EXCITATORY
            if brain_id % 2 == 0
            else PersistentSignalType.INHIBITORY
        )

        signals.append(
            PersistentIBISignal(
                source_brain=brain_id,
                destination_brain=destination,
                signal_type=signal_type,
                amplitude=0.5,
                start_timestep=2,
                duration=5,
            )
        )

    assert len(signals) == NUM_BRAINS

    for timestep in range(8):

        routed = {}

        for signal in signals:

            channel = encoder.encode(
                signal,
                timestep,
            )

            if torch.count_nonzero(
                channel
            ).item() == 0:
                continue

            full = mapper.to_brain(
                channel
            )

            destination = (
                signal.destination_brain
            )

            if destination not in routed:
                routed[destination] = torch.zeros_like(
                    full
                )

            routed[destination] += full

        if timestep < 2:
            assert len(routed) == 0

        elif 2 <= timestep < 7:
            assert len(routed) == NUM_BRAINS

        else:
            assert len(routed) == 0

    print(
        "[PASS] All 100 brains support persistent IBI signaling"
    )


def test_deterministic_persistent_replay(
    encoder,
    mapper,
):
    """
    Encode a fixed persistent signal sequence twice.

    Every timestep must be identical.
    """

    signal = PersistentIBISignal(
        source_brain=12,
        destination_brain=13,
        signal_type=PersistentSignalType.EXCITATORY,
        amplitude=0.75,
        start_timestep=3,
        duration=6,
    )

    first = []

    for timestep in range(12):

        channel = encoder.encode(
            signal,
            timestep,
        )

        first.append(
            mapper.to_brain(
                channel
            )
        )

    second = []

    for timestep in range(12):

        channel = encoder.encode(
            signal,
            timestep,
        )

        second.append(
            mapper.to_brain(
                channel
            )
        )

    assert len(first) == len(second)

    for a, b in zip(first, second):

        assert torch.equal(
            a,
            b,
        )

    print(
        "[PASS] Persistent IBI replay is deterministic"
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print(
        "STAGE 6F - PERSISTENT INTER-BRAIN NETWORK ACTIVITY"
    )
    print("=" * 70)

    print()
    print(
        "Creating persistent IBI encoder..."
    )

    encoder = PersistentIBIEncoder(
        channel_size=CHANNEL_SIZE,
        device="cpu",
    )

    test_signal_activation_window(
        encoder
    )

    test_deterministic_persistent_replay(
        encoder,
        PersistentIBIChannelMapper(
            num_neurons=139144,
            channel_size=CHANNEL_SIZE,
            device="cpu",
        ),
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
        "Creating persistent IBI channel mapper..."
    )

    mapper = PersistentIBIChannelMapper(
        num_neurons=num_neurons,
        channel_size=CHANNEL_SIZE,
        device="cpu",
    )

    print(
        f"Channel size: {CHANNEL_SIZE}"
    )

    print(
        f"Full brain vector: {num_neurons:,}"
    )

    print()
    print(
        "Creating 100 independent FlyWire brain simulations..."
    )

    brains = [
        FlyWireNTNetwork(
            connectome=connectome,
            device="cpu",
        )
        for _ in range(NUM_BRAINS)
    ]

    print(
        f"Brains: {len(brains)}"
    )

    print(
        f"Total simulated neurons: "
        f"{NUM_BRAINS * num_neurons:,}"
    )

    print()

    test_sustained_excitatory(
        brains,
        encoder,
        mapper,
    )

    test_sustained_inhibitory(
        brains,
        encoder,
        mapper,
    )

    test_signal_termination(
        brains,
        encoder,
        mapper,
    )

    test_delayed_signal(
        brains,
        encoder,
        mapper,
    )

    test_simultaneous_persistent_signals(
        brains,
        encoder,
        mapper,
    )

    test_persistent_signal_cancellation(
        brains,
        encoder,
        mapper,
    )

    test_persistent_100_brain_compatibility(
        encoder,
        mapper,
    )

    print()
    print("=" * 70)
    print(
        "STAGE 6F PERSISTENT NETWORK ACTIVITY TEST: PASS"
    )
    print("=" * 70)

    print()
    print("LOCKED STAGE 6F ARCHITECTURE:")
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
        f"  IBI channel size:                {CHANNEL_SIZE}"
    )
    print(
        "  Sustained EXCITATORY:             YES"
    )
    print(
        "  Sustained INHIBITORY:             YES"
    )
    print(
        "  Temporal integration:             YES"
    )
    print(
        "  Delayed activation:               YES"
    )
    print(
        "  Signal termination:               YES"
    )
    print(
        "  Simultaneous persistent signals:  YES"
    )
    print(
        "  Persistent cancellation:          YES"
    )
    print(
        "  100-brain compatibility:          YES"
    )
    print(
        "  Deterministic replay:             YES"
    )

    print()
    print(
        "STAGE 6F COMPLETE"
    )


if __name__ == "__main__":
    main()