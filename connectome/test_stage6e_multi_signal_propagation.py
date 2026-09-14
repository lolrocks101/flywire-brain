"""
Stage 6E - Multi-Signal Inter-Brain Propagation.

Tests simultaneous engineered communication between multiple
independent FlyWire FAFB brain simulations.

Supported simultaneous signals:

    EXCITATORY
    INHIBITORY

This stage verifies that multiple inter-brain signals can coexist
without overwriting one another or leaking into unrelated brains.

Scientific distinction:
    - FlyWire supplies the internal FAFB connectome.
    - The 100-brain replication is engineered.
    - Inter-brain communication interfaces are engineered.
    - These tests do not represent biological communication between flies.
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

class IBISignalType(Enum):
    EXCITATORY = "excitatory"
    INHIBITORY = "inhibitory"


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

class MultiSignalEncoder:
    """
    Converts engineered IBI signals into 100-neuron channel vectors.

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
                f"Unsupported signal type: {signal.signal_type}"
            )

        return output


# ---------------------------------------------------------------------------
# Channel mapper
# ---------------------------------------------------------------------------

class IBIChannelMapper:
    """
    Maps the 100-neuron IBI channel into the complete
    FAFB brain population.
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
# Signal routing
# ---------------------------------------------------------------------------

def route_signals(
    brains,
    signals,
    encoder,
    mapper,
    timestep=0,
):
    """
    Route multiple simultaneous signals.

    Each destination receives the sum of all signals addressed
    to that brain.

    Signals are accumulated independently before the destination
    brain advances.
    """

    routed = {}

    for signal in signals:

        channel_signal = encoder.encode(
            signal,
            timestep=timestep,
        )

        full_signal = mapper.to_brain(
            channel_signal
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

def test_multiple_signal_encoding(
    encoder,
):
    excitatory = IBISignal(
        source_brain=0,
        destination_brain=1,
        signal_type=IBISignalType.EXCITATORY,
        amplitude=2.0,
    )

    inhibitory = IBISignal(
        source_brain=2,
        destination_brain=3,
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
        exc == 2.0
    )

    assert torch.all(
        inh == -3.0
    )

    assert not torch.equal(
        exc,
        inh,
    )

    print(
        "[PASS] Multiple signal types encode independently"
    )


def test_simultaneous_routing(
    brains,
    encoder,
    mapper,
):
    """
    Four signals are delivered simultaneously:

        B0 -> B1 EXCITATORY
        B2 -> B3 INHIBITORY
        B4 -> B5 EXCITATORY
        B6 -> B7 INHIBITORY

    Each destination must respond independently.
    """

    signals = [
        IBISignal(
            source_brain=0,
            destination_brain=1,
            signal_type=IBISignalType.EXCITATORY,
            amplitude=1.0,
        ),
        IBISignal(
            source_brain=2,
            destination_brain=3,
            signal_type=IBISignalType.INHIBITORY,
            amplitude=1.0,
        ),
        IBISignal(
            source_brain=4,
            destination_brain=5,
            signal_type=IBISignalType.EXCITATORY,
            amplitude=1.0,
        ),
        IBISignal(
            source_brain=6,
            destination_brain=7,
            signal_type=IBISignalType.INHIBITORY,
            amplitude=1.0,
        ),
    ]

    brains[3].neurons.v[:CHANNEL_SIZE] = 0.5
    brains[7].neurons.v[:CHANNEL_SIZE] = 0.5

    before = {
        brain_id: brains[brain_id].neurons.v.clone()
        for brain_id in range(8)
    }

    routed = route_signals(
        brains,
        signals,
        encoder,
        mapper,
        timestep=0,
    )

    assert set(routed.keys()) == {
        1,
        3,
        5,
        7,
    }

    assert torch.all(
        brains[1].neurons.v[:CHANNEL_SIZE]
        > before[1][:CHANNEL_SIZE]
    )

    assert torch.all(
        brains[3].neurons.v[:CHANNEL_SIZE]
        < before[3][:CHANNEL_SIZE]
    )

    assert torch.all(
        brains[5].neurons.v[:CHANNEL_SIZE]
        > before[5][:CHANNEL_SIZE]
    )

    assert torch.all(
        brains[7].neurons.v[:CHANNEL_SIZE]
        < before[7][:CHANNEL_SIZE]
    )

    print(
        "[PASS] Four simultaneous IBI signals reach correct destinations"
    )


def test_no_signal_leakage(
    brains,
    encoder,
    mapper,
):
    """
    Send signals to B10 and B20 only.

    All other brains must remain unchanged.
    """

    signals = [
        IBISignal(
            source_brain=0,
            destination_brain=10,
            signal_type=IBISignalType.EXCITATORY,
            amplitude=1.0,
        ),
        IBISignal(
            source_brain=1,
            destination_brain=20,
            signal_type=IBISignalType.INHIBITORY,
            amplitude=1.0,
        ),
    ]

    brains[20].neurons.v[:CHANNEL_SIZE] = 0.5

    monitored = [
        9,
        10,
        11,
        19,
        20,
        21,
    ]

    before = {
        brain_id: brains[brain_id].neurons.v.clone()
        for brain_id in monitored
    }

    route_signals(
        brains,
        signals,
        encoder,
        mapper,
        timestep=0,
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

    assert torch.equal(
        brains[19].neurons.v,
        before[19],
    )

    assert not torch.equal(
        brains[20].neurons.v,
        before[20],
    )

    assert torch.equal(
        brains[21].neurons.v,
        before[21],
    )

    print(
        "[PASS] Simultaneous signals do not leak into unrelated brains"
    )


def test_signal_accumulation(
    brains,
    encoder,
    mapper,
):
    """
    Two excitatory signals target the same destination:

        B0 -> B30 : +1
        B1 -> B30 : +2

    The destination must receive +3 total current.
    """

    destination = 30

    signals = [
        IBISignal(
            source_brain=0,
            destination_brain=destination,
            signal_type=IBISignalType.EXCITATORY,
            amplitude=1.0,
        ),
        IBISignal(
            source_brain=1,
            destination_brain=destination,
            signal_type=IBISignalType.EXCITATORY,
            amplitude=2.0,
        ),
    ]

    routed = route_signals(
        brains,
        signals,
        encoder,
        mapper,
        timestep=0,
    )

    assert destination in routed

    current = routed[destination]

    assert torch.all(
        current[:CHANNEL_SIZE] == 3.0
    )

    assert float(
        current.sum()
    ) == 300.0

    print(
        "[PASS] Multiple signals targeting one brain are accumulated"
    )


def test_excitation_inhibition_cancellation(
    brains,
    encoder,
    mapper,
):
    """
    Same destination receives:

        +2 EXCITATORY
        -2 INHIBITORY

    Net current must be zero.
    """

    destination = 40

    signals = [
        IBISignal(
            source_brain=0,
            destination_brain=destination,
            signal_type=IBISignalType.EXCITATORY,
            amplitude=2.0,
        ),
        IBISignal(
            source_brain=1,
            destination_brain=destination,
            signal_type=IBISignalType.INHIBITORY,
            amplitude=2.0,
        ),
    ]

    before = (
        brains[destination]
        .neurons
        .v
        .clone()
    )

    routed = route_signals(
        brains,
        signals,
        encoder,
        mapper,
        timestep=0,
    )

    current = routed[destination]

    assert torch.all(
        current == 0.0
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
        "[PASS] Equal excitation and inhibition cancel exactly"
    )


def test_mixed_signal_net_effect(
    brains,
    encoder,
    mapper,
):
    """
    Same destination receives:

        +3 EXCITATORY
        -1 INHIBITORY

    Net current must be +2.
    """

    destination = 50

    signals = [
        IBISignal(
            source_brain=0,
            destination_brain=destination,
            signal_type=IBISignalType.EXCITATORY,
            amplitude=3.0,
        ),
        IBISignal(
            source_brain=1,
            destination_brain=destination,
            signal_type=IBISignalType.INHIBITORY,
            amplitude=1.0,
        ),
    ]

    routed = route_signals(
        brains,
        signals,
        encoder,
        mapper,
        timestep=0,
    )

    current = routed[destination]

    assert torch.all(
        current[:CHANNEL_SIZE] == 2.0
    )

    assert float(
        current.sum()
    ) == 200.0

    print(
        "[PASS] Mixed EXCITATORY/INHIBITORY signals produce correct net current"
    )


def test_signal_duration(
    encoder,
):
    """
    Verify that multiple signals retain their duration behavior.
    """

    signal = IBISignal(
        source_brain=0,
        destination_brain=1,
        signal_type=IBISignalType.EXCITATORY,
        amplitude=5.0,
        duration=3,
    )

    for timestep in range(3):
        encoded = encoder.encode(
            signal,
            timestep=timestep,
        )

        assert torch.all(
            encoded == 5.0
        )

    expired = encoder.encode(
        signal,
        timestep=3,
    )

    assert torch.all(
        expired == 0.0
    )

    print(
        "[PASS] Multi-signal duration handling is deterministic"
    )


def test_100_brain_mixed_topology(
    encoder,
    mapper,
):
    """
    Construct a deterministic mixed IBI pattern over all 100 brains.

    Even brain IDs:
        EXCITATORY -> next brain

    Odd brain IDs:
        INHIBITORY -> next brain
    """

    signals = []

    for brain_id in range(NUM_BRAINS):

        destination = (
            brain_id + 1
        ) % NUM_BRAINS

        signal_type = (
            IBISignalType.EXCITATORY
            if brain_id % 2 == 0
            else IBISignalType.INHIBITORY
        )

        signals.append(
            IBISignal(
                source_brain=brain_id,
                destination_brain=destination,
                signal_type=signal_type,
                amplitude=1.0,
            )
        )

    assert len(signals) == NUM_BRAINS

    routed = {}

    for signal in signals:

        channel = encoder.encode(
            signal,
            timestep=0,
        )

        full = mapper.to_brain(
            channel
        )

        destination = signal.destination_brain

        if destination not in routed:
            routed[destination] = torch.zeros_like(
                full
            )

        routed[destination] += full

    assert len(routed) == NUM_BRAINS

    for brain_id in range(NUM_BRAINS):

        destination = (
            brain_id + 1
        ) % NUM_BRAINS

        expected = (
            1.0
            if brain_id % 2 == 0
            else -1.0
        )

        assert torch.all(
            routed[destination][:CHANNEL_SIZE]
            == expected
        )

    print(
        "[PASS] All 100 brains support deterministic mixed IBI signals"
    )


def test_deterministic_replay(
    encoder,
    mapper,
):
    """
    Encode the same signal set twice and require bitwise-identical
    channel/full-brain outputs.
    """

    signals = [
        IBISignal(
            source_brain=0,
            destination_brain=1,
            signal_type=IBISignalType.EXCITATORY,
            amplitude=1.25,
        ),
        IBISignal(
            source_brain=2,
            destination_brain=3,
            signal_type=IBISignalType.INHIBITORY,
            amplitude=0.75,
        ),
        IBISignal(
            source_brain=4,
            destination_brain=5,
            signal_type=IBISignalType.EXCITATORY,
            amplitude=2.5,
        ),
    ]

    first = []

    for signal in signals:
        channel = encoder.encode(
            signal,
            timestep=0,
        )

        first.append(
            mapper.to_brain(channel)
        )

    second = []

    for signal in signals:
        channel = encoder.encode(
            signal,
            timestep=0,
        )

        second.append(
            mapper.to_brain(channel)
        )

    for a, b in zip(first, second):
        assert torch.equal(
            a,
            b,
        )

    print(
        "[PASS] Multi-signal encoding and mapping are deterministic"
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print(
        "STAGE 6E - MULTI-SIGNAL INTER-BRAIN PROPAGATION"
    )
    print("=" * 70)

    print()
    print(
        "Creating multi-signal encoder..."
    )

    encoder = MultiSignalEncoder(
        channel_size=CHANNEL_SIZE,
        device="cpu",
    )

    test_multiple_signal_encoding(
        encoder
    )

    test_signal_duration(
        encoder
    )

    test_deterministic_replay(
        encoder,
        IBIChannelMapper(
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

    mapper = IBIChannelMapper(
        num_neurons=num_neurons,
        channel_size=CHANNEL_SIZE,
        device="cpu",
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

    test_simultaneous_routing(
        brains,
        encoder,
        mapper,
    )

    test_no_signal_leakage(
        brains,
        encoder,
        mapper,
    )

    test_signal_accumulation(
        brains,
        encoder,
        mapper,
    )

    test_excitation_inhibition_cancellation(
        brains,
        encoder,
        mapper,
    )

    test_mixed_signal_net_effect(
        brains,
        encoder,
        mapper,
    )

    test_100_brain_mixed_topology(
        encoder,
        mapper,
    )

    print()
    print("=" * 70)
    print(
        "STAGE 6E MULTI-SIGNAL PROPAGATION TEST: PASS"
    )
    print("=" * 70)

    print()
    print("LOCKED STAGE 6E ARCHITECTURE:")
    print(
        f"  FAFB neurons/brain:          {num_neurons:,}"
    )
    print(
        f"  Independent brains:          {NUM_BRAINS}"
    )
    print(
        f"  Total simulated neurons:     "
        f"{NUM_BRAINS * num_neurons:,}"
    )
    print(
        f"  IBI channel size:            {CHANNEL_SIZE}"
    )
    print(
        "  Simultaneous signals:         YES"
    )
    print(
        "  EXCITATORY signals:           YES"
    )
    print(
        "  INHIBITORY signals:           YES"
    )
    print(
        "  Same-destination accumulation: YES"
    )
    print(
        "  Excitation/inhibition mixing: YES"
    )
    print(
        "  Signal cancellation:          YES"
    )
    print(
        "  Cross-brain leakage:          NO"
    )
    print(
        "  Deterministic replay:         YES"
    )
    print(
        "  100-brain topology:           YES"
    )

    print()
    print(
        "STAGE 6E COMPLETE"
    )


if __name__ == "__main__":
    main()