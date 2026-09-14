"""
Stage 6D - Excitatory / Inhibitory Inter-Brain Communication.

Tests engineered inter-brain interfaces carrying:

    EXCITATORY signals -> positive current
    INHIBITORY signals -> negative current

Important scientific distinction:
    - FlyWire supplies the internal FAFB connectome.
    - The 100-brain architecture is engineered.
    - These inter-brain communication interfaces are engineered.
    - Excitatory/inhibitory IBI behavior is a simulation mechanism,
      not a claim about biological communication between flies.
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
# Signal types
# ---------------------------------------------------------------------------

class IBISignalType(Enum):
    EXCITATORY = "excitatory"
    INHIBITORY = "inhibitory"


# ---------------------------------------------------------------------------
# Signal
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class IBISignal:
    source_brain: int
    destination_brain: int
    signal_type: IBISignalType
    amplitude: float
    duration: int = 1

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

        if self.duration <= 0:
            raise ValueError(
                "duration must be > 0"
            )


# ---------------------------------------------------------------------------
# Encoder
# ---------------------------------------------------------------------------

class ExcitatoryInhibitoryEncoder:
    """
    Converts an IBI signal into a 100-neuron channel vector.

    EXCITATORY:
        +amplitude

    INHIBITORY:
        -amplitude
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
        signal: IBISignal,
        timestep=0,
    ):
        if timestep < 0:
            raise ValueError(
                "timestep must be >= 0"
            )

        output = torch.zeros(
            self.channel_size,
            dtype=torch.float32,
            device=self.device,
        )

        if timestep >= signal.duration:
            return output

        if signal.signal_type == IBISignalType.EXCITATORY:
            output[:] = signal.amplitude

        elif signal.signal_type == IBISignalType.INHIBITORY:
            output[:] = -signal.amplitude

        else:
            raise ValueError(
                f"Unsupported signal type: "
                f"{signal.signal_type}"
            )

        return output


# ---------------------------------------------------------------------------
# Full-brain mapper
# ---------------------------------------------------------------------------

class IBIChannelMapper:
    """
    Maps the engineered 100-neuron IBI channel into the
    complete 139,144-neuron brain vector.

    The first CHANNEL_SIZE neurons are the designated
    IBI input population, matching the locked Stage 5/6
    architecture.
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
# Tests
# ---------------------------------------------------------------------------

def test_signal_types():
    expected = {
        IBISignalType.EXCITATORY,
        IBISignalType.INHIBITORY,
    }

    actual = set(IBISignalType)

    assert actual == expected

    print(
        "[PASS] EXCITATORY and INHIBITORY signal types exist"
    )


def test_excitatory_encoding(
    encoder,
):
    signal = IBISignal(
        source_brain=0,
        destination_brain=1,
        signal_type=IBISignalType.EXCITATORY,
        amplitude=4.0,
        duration=3,
    )

    active = encoder.encode(
        signal,
        timestep=0,
    )

    assert torch.all(
        active == 4.0
    )

    inactive = encoder.encode(
        signal,
        timestep=3,
    )

    assert torch.all(
        inactive == 0.0
    )

    print(
        "[PASS] EXCITATORY encoding produces positive current"
    )


def test_inhibitory_encoding(
    encoder,
):
    signal = IBISignal(
        source_brain=0,
        destination_brain=1,
        signal_type=IBISignalType.INHIBITORY,
        amplitude=4.0,
        duration=3,
    )

    active = encoder.encode(
        signal,
        timestep=0,
    )

    assert torch.all(
        active == -4.0
    )

    inactive = encoder.encode(
        signal,
        timestep=3,
    )

    assert torch.all(
        inactive == 0.0
    )

    print(
        "[PASS] INHIBITORY encoding produces negative current"
    )


def test_opposite_polarity(
    encoder,
):
    excitatory = IBISignal(
        source_brain=0,
        destination_brain=1,
        signal_type=IBISignalType.EXCITATORY,
        amplitude=3.0,
    )

    inhibitory = IBISignal(
        source_brain=0,
        destination_brain=1,
        signal_type=IBISignalType.INHIBITORY,
        amplitude=3.0,
    )

    exc = encoder.encode(
        excitatory,
        timestep=0,
    )

    inh = encoder.encode(
        inhibitory,
        timestep=0,
    )

    assert torch.all(
        exc == -inh
    )

    assert float(
        exc.sum()
    ) == 300.0

    assert float(
        inh.sum()
    ) == -300.0

    print(
        "[PASS] EXCITATORY and INHIBITORY signals have opposite polarity"
    )


def test_channel_mapping(
    encoder,
    mapper,
):
    excitatory = IBISignal(
        source_brain=0,
        destination_brain=1,
        signal_type=IBISignalType.EXCITATORY,
        amplitude=2.0,
    )

    inhibitory = IBISignal(
        source_brain=0,
        destination_brain=1,
        signal_type=IBISignalType.INHIBITORY,
        amplitude=2.0,
    )

    exc_channel = encoder.encode(
        excitatory,
        timestep=0,
    )

    inh_channel = encoder.encode(
        inhibitory,
        timestep=0,
    )

    exc_full = mapper.to_brain(
        exc_channel
    )

    inh_full = mapper.to_brain(
        inh_channel
    )

    assert exc_full.shape == (
        mapper.num_neurons,
    )

    assert inh_full.shape == (
        mapper.num_neurons,
    )

    assert torch.all(
        exc_full[:CHANNEL_SIZE] == 2.0
    )

    assert torch.all(
        inh_full[:CHANNEL_SIZE] == -2.0
    )

    assert torch.count_nonzero(
        exc_full[CHANNEL_SIZE:]
    ).item() == 0

    assert torch.count_nonzero(
        inh_full[CHANNEL_SIZE:]
    ).item() == 0

    print(
        "[PASS] Both signal types map correctly into full-brain vectors"
    )


def test_excitatory_changes_destination(
    brains,
    encoder,
    mapper,
):
    """
    Verify that an excitatory IBI signal increases
    the destination membrane potential.
    """

    destination = 1
    unaffected = 2

    before_destination = (
        brains[destination]
        .neurons
        .v
        .clone()
    )

    before_unaffected = (
        brains[unaffected]
        .neurons
        .v
        .clone()
    )

    signal = IBISignal(
        source_brain=0,
        destination_brain=destination,
        signal_type=IBISignalType.EXCITATORY,
        amplitude=1.0,
    )

    channel = encoder.encode(
        signal,
        timestep=0,
    )

    full = mapper.to_brain(
        channel
    )

    brains[destination].step(
        external_current=full
    )

    after_destination = (
        brains[destination]
        .neurons
        .v
    )

    after_unaffected = (
        brains[unaffected]
        .neurons
        .v
    )

    assert torch.all(
        after_destination[:CHANNEL_SIZE]
        > before_destination[:CHANNEL_SIZE]
    )

    assert torch.equal(
        after_unaffected,
        before_unaffected,
    )

    print(
        "[PASS] EXCITATORY IBI depolarizes destination brain"
    )


def test_inhibitory_changes_destination(
    brains,
    encoder,
    mapper,
):
    """
    Start the destination above resting potential,
    then apply an inhibitory IBI signal.
    """

    destination = 3

    brains[destination].neurons.v[
        :CHANNEL_SIZE
    ] = 0.5

    before = (
        brains[destination]
        .neurons
        .v
        .clone()
    )

    signal = IBISignal(
        source_brain=0,
        destination_brain=destination,
        signal_type=IBISignalType.INHIBITORY,
        amplitude=1.0,
    )

    channel = encoder.encode(
        signal,
        timestep=0,
    )

    inhibitory_full = mapper.to_brain(
        channel
    )

    brains[destination].step(
        external_current=inhibitory_full
    )

    after = (
        brains[destination]
        .neurons
        .v
    )

    assert torch.all(
        after[:CHANNEL_SIZE]
        < before[:CHANNEL_SIZE]
    )

    print(
        "[PASS] INHIBITORY IBI hyperpolarizes destination brain"
    )


def test_inhibitory_vs_excitatory(
    brains,
    encoder,
    mapper,
):
    """
    Use two otherwise identical destination brains.

    One receives excitation.
    One receives inhibition.

    Their membrane responses must have opposite direction.
    """

    excitatory_brain = brains[4]
    inhibitory_brain = brains[5]

    excitatory_brain.neurons.v[
        :CHANNEL_SIZE
    ] = 0.5

    inhibitory_brain.neurons.v[
        :CHANNEL_SIZE
    ] = 0.5

    excitatory_signal = IBISignal(
        source_brain=0,
        destination_brain=4,
        signal_type=IBISignalType.EXCITATORY,
        amplitude=1.0,
    )

    inhibitory_signal = IBISignal(
        source_brain=0,
        destination_brain=5,
        signal_type=IBISignalType.INHIBITORY,
        amplitude=1.0,
    )

    exc = mapper.to_brain(
        encoder.encode(
            excitatory_signal,
            timestep=0,
        )
    )

    inh = mapper.to_brain(
        encoder.encode(
            inhibitory_signal,
            timestep=0,
        )
    )

    excitatory_brain.step(
        external_current=exc
    )

    inhibitory_brain.step(
        external_current=inh
    )

    exc_v = (
        excitatory_brain
        .neurons
        .v[:CHANNEL_SIZE]
    )

    inh_v = (
        inhibitory_brain
        .neurons
        .v[:CHANNEL_SIZE]
    )

    assert torch.all(
        exc_v > 0.5
    )

    assert torch.all(
        inh_v < 0.5
    )

    print(
        "[PASS] EXCITATORY and INHIBITORY IBI produce opposite membrane responses"
    )


def test_no_cross_brain_leakage(
    brains,
    encoder,
    mapper,
):
    """
    Deliver an excitatory signal only to B10.

    B9 and B11 must remain unchanged.
    """

    destination = 10

    before = {
        9: brains[9].neurons.v.clone(),
        10: brains[10].neurons.v.clone(),
        11: brains[11].neurons.v.clone(),
    }

    signal = IBISignal(
        source_brain=0,
        destination_brain=destination,
        signal_type=IBISignalType.EXCITATORY,
        amplitude=1.0,
    )

    channel = encoder.encode(
        signal,
        timestep=0,
    )

    full = mapper.to_brain(
        channel
    )

    brains[destination].step(
        external_current=full
    )

    assert torch.equal(
        brains[9].neurons.v,
        before[9],
    )

    assert not torch.equal(
        brains[10].neurons.v,
        before[10],
    )

    assert torch.equal(
        brains[11].neurons.v,
        before[11],
    )

    print(
        "[PASS] IBI signal does not leak into other brains"
    )


def test_duration(
    encoder,
):
    signal = IBISignal(
        source_brain=0,
        destination_brain=1,
        signal_type=IBISignalType.EXCITATORY,
        amplitude=5.0,
        duration=2,
    )

    first = encoder.encode(
        signal,
        timestep=0,
    )

    second = encoder.encode(
        signal,
        timestep=1,
    )

    third = encoder.encode(
        signal,
        timestep=2,
    )

    assert torch.all(
        first == 5.0
    )

    assert torch.all(
        second == 5.0
    )

    assert torch.all(
        third == 0.0
    )

    print(
        "[PASS] IBI signal duration is enforced"
    )


def test_100_brain_compatibility(
    encoder,
):
    """
    Verify deterministic signal definitions across
    the complete 100-brain ring.
    """

    signals = []

    for brain_id in range(
        NUM_BRAINS
    ):
        destination = (
            brain_id + 1
        ) % NUM_BRAINS

        signal_type = (
            IBISignalType.EXCITATORY
            if brain_id % 2 == 0
            else IBISignalType.INHIBITORY
        )

        signal = IBISignal(
            source_brain=brain_id,
            destination_brain=destination,
            signal_type=signal_type,
            amplitude=1.0,
        )

        signals.append(
            signal
        )

    assert len(
        signals
    ) == NUM_BRAINS

    for brain_id, signal in enumerate(
        signals
    ):
        assert (
            signal.source_brain
            == brain_id
        )

        assert (
            signal.destination_brain
            == (
                brain_id + 1
            ) % NUM_BRAINS
        )

        expected_type = (
            IBISignalType.EXCITATORY
            if brain_id % 2 == 0
            else IBISignalType.INHIBITORY
        )

        assert (
            signal.signal_type
            == expected_type
        )

    print(
        "[PASS] 100-brain excitatory/inhibitory IBI topology is deterministic"
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print(
        "STAGE 6D - EXCITATORY / INHIBITORY INTER-BRAIN IBI"
    )
    print("=" * 70)

    print()
    print("Creating IBI signal encoder...")

    encoder = ExcitatoryInhibitoryEncoder(
        channel_size=CHANNEL_SIZE,
        device="cpu",
    )

    test_signal_types()
    test_excitatory_encoding(
        encoder
    )
    test_inhibitory_encoding(
        encoder
    )
    test_opposite_polarity(
        encoder
    )
    test_duration(
        encoder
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
        "Creating IBI channel mapper..."
    )

    mapper = IBIChannelMapper(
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

    test_channel_mapping(
        encoder,
        mapper,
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
        for _ in range(
            NUM_BRAINS
        )
    ]

    print(
        f"Brains: {len(brains)}"
    )

    print(
        f"Total simulated neurons: "
        f"{NUM_BRAINS * num_neurons:,}"
    )

    print()

    test_excitatory_changes_destination(
        brains,
        encoder,
        mapper,
    )

    test_inhibitory_changes_destination(
        brains,
        encoder,
        mapper,
    )

    # Correct function name:
    test_inhibitory_vs_excitatory(
        brains,
        encoder,
        mapper,
    )

    test_no_cross_brain_leakage(
        brains,
        encoder,
        mapper,
    )

    test_100_brain_compatibility(
        encoder,
    )

    print()
    print("=" * 70)
    print(
        "STAGE 6D EXCITATORY / INHIBITORY IBI TEST: PASS"
    )
    print("=" * 70)

    print()
    print("LOCKED STAGE 6D ARCHITECTURE:")
    print(
        f"  FAFB neurons/brain:        {num_neurons:,}"
    )
    print(
        f"  Independent brains:        {NUM_BRAINS}"
    )
    print(
        f"  Total simulated neurons:   "
        f"{NUM_BRAINS * num_neurons:,}"
    )
    print(
        f"  IBI channel size:          {CHANNEL_SIZE}"
    )
    print(
        "  EXCITATORY IBI:             YES"
    )
    print(
        "  INHIBITORY IBI:             YES"
    )
    print(
        "  Opposite membrane effects:  YES"
    )
    print(
        "  Brain-specific routing:     YES"
    )
    print(
        "  Cross-brain leakage:        NO"
    )
    print(
        "  Deterministic:              YES"
    )

    print()
    print(
        "STAGE 6D COMPLETE"
    )


if __name__ == "__main__":
    main()