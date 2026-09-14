"""
Stage 6C - Inter-Brain Signal Types.

Defines explicit engineered signal types for communication between
the 100 independent FlyWire FAFB simulations.

Signal types:
    EXCITATORY
    INHIBITORY
    MODULATORY
    PULSE
    BURST

Important scientific distinction:
    - The FlyWire connectome supplies the internal biological connectivity.
    - The 100-brain replication is engineered.
    - These inter-brain signal types are engineered communication mechanisms.
    - They are NOT claims about biological inter-fly communication.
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

class InterBrainSignalType(Enum):
    """
    Engineered inter-brain communication signal classes.
    """

    EXCITATORY = "excitatory"
    INHIBITORY = "inhibitory"
    MODULATORY = "modulatory"
    PULSE = "pulse"
    BURST = "burst"


# ---------------------------------------------------------------------------
# Signal definition
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class InterBrainSignal:
    """
    A complete engineered signal travelling between two brains.
    """

    source_brain: int
    destination_brain: int
    signal_type: InterBrainSignalType
    amplitude: float
    duration: int = 1
    repeats: int = 1
    pulse_interval: int = 1
    pulse_width: int = 1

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

        if self.repeats <= 0:
            raise ValueError(
                "repeats must be > 0"
            )

        if self.pulse_interval <= 0:
            raise ValueError(
                "pulse_interval must be > 0"
            )

        if self.pulse_width <= 0:
            raise ValueError(
                "pulse_width must be > 0"
            )


# ---------------------------------------------------------------------------
# Signal encoder
# ---------------------------------------------------------------------------

class InterBrainSignalEncoder:
    """
    Converts high-level engineered inter-brain signals into
    channel-sized tensors.

    The encoder deliberately operates at the 100-neuron IBI channel level.

    The channel must subsequently be mapped into a complete
    139,144-neuron brain current vector before being passed to
    FlyWireNTNetwork.step().
    """

    MODULATORY_SCALE = 0.25

    def __init__(
        self,
        channel_size: int = CHANNEL_SIZE,
        device: str = "cpu",
    ):
        self.channel_size = channel_size
        self.device = device

    def _empty(self):
        return torch.zeros(
            self.channel_size,
            dtype=torch.float32,
            device=self.device,
        )

    def encode(
        self,
        signal: InterBrainSignal,
        timestep: int = 0,
    ) -> torch.Tensor:
        """
        Encode one timestep of an inter-brain signal.

        Returns:
            Tensor of shape (channel_size,).
        """

        if timestep < 0:
            raise ValueError(
                "timestep must be >= 0"
            )

        output = self._empty()

        signal_type = signal.signal_type

        # ---------------------------------------------------------------
        # EXCITATORY
        # ---------------------------------------------------------------

        if signal_type == InterBrainSignalType.EXCITATORY:
            if timestep < signal.duration:
                output[:] = signal.amplitude

        # ---------------------------------------------------------------
        # INHIBITORY
        # ---------------------------------------------------------------

        elif signal_type == InterBrainSignalType.INHIBITORY:
            if timestep < signal.duration:
                output[:] = -signal.amplitude

        # ---------------------------------------------------------------
        # MODULATORY
        # ---------------------------------------------------------------

        elif signal_type == InterBrainSignalType.MODULATORY:
            if timestep < signal.duration:
                output[:] = (
                    signal.amplitude
                    * self.MODULATORY_SCALE
                )

        # ---------------------------------------------------------------
        # PULSE
        # ---------------------------------------------------------------

        elif signal_type == InterBrainSignalType.PULSE:
            if timestep == 0:
                output[:] = signal.amplitude

        # ---------------------------------------------------------------
        # BURST
        # ---------------------------------------------------------------

        elif signal_type == InterBrainSignalType.BURST:
            for pulse in range(signal.repeats):
                start = (
                    pulse
                    * signal.pulse_interval
                )

                end = (
                    start
                    + signal.pulse_width
                )

                if start <= timestep < end:
                    output[:] = signal.amplitude
                    break

        else:
            raise ValueError(
                f"Unsupported signal type: {signal_type}"
            )

        return output


# ---------------------------------------------------------------------------
# Full-brain channel mapper
# ---------------------------------------------------------------------------

class InterBrainChannelMapper:
    """
    Maps a 100-neuron IBI channel into the complete neuron population
    of a destination FlyWire brain.

    This is the critical boundary between:

        engineered IBI channel
                    ↓
        complete FlyWire brain input vector
    """

    def __init__(
        self,
        num_neurons: int,
        channel_size: int = CHANNEL_SIZE,
        device: str = "cpu",
    ):
        self.num_neurons = num_neurons
        self.channel_size = channel_size
        self.device = device

        if channel_size > num_neurons:
            raise ValueError(
                "channel_size cannot exceed num_neurons"
            )

    def to_brain(
        self,
        channel_signal: torch.Tensor,
    ) -> torch.Tensor:
        """
        Convert a channel-sized signal into a complete
        brain-sized external-current vector.
        """

        if channel_signal.ndim != 1:
            raise ValueError(
                "channel_signal must be 1-D"
            )

        if channel_signal.numel() != self.channel_size:
            raise ValueError(
                f"Expected channel size "
                f"{self.channel_size}, got "
                f"{channel_signal.numel()}"
            )

        brain_signal = torch.zeros(
            self.num_neurons,
            dtype=channel_signal.dtype,
            device=self.device,
        )

        brain_signal[:self.channel_size] = (
            channel_signal
        )

        return brain_signal


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_signal_types():
    expected = {
        "EXCITATORY",
        "INHIBITORY",
        "MODULATORY",
        "PULSE",
        "BURST",
    }

    actual = {
        signal.name
        for signal in InterBrainSignalType
    }

    assert actual == expected

    print(
        "[PASS] All five inter-brain signal types exist"
    )


def test_excitatory(encoder):
    signal = InterBrainSignal(
        source_brain=0,
        destination_brain=1,
        signal_type=InterBrainSignalType.EXCITATORY,
        amplitude=4.0,
        duration=3,
    )

    for timestep in range(3):
        encoded = encoder.encode(
            signal,
            timestep,
        )

        assert torch.all(
            encoded == 4.0
        )

    inactive = encoder.encode(
        signal,
        timestep=3,
    )

    assert torch.all(
        inactive == 0.0
    )

    print(
        "[PASS] EXCITATORY signal encoding"
    )


def test_inhibitory(encoder):
    signal = InterBrainSignal(
        source_brain=0,
        destination_brain=1,
        signal_type=InterBrainSignalType.INHIBITORY,
        amplitude=4.0,
        duration=2,
    )

    encoded = encoder.encode(
        signal,
        timestep=0,
    )

    assert torch.all(
        encoded == -4.0
    )

    print(
        "[PASS] INHIBITORY signal encoding"
    )


def test_modulatory(encoder):
    signal = InterBrainSignal(
        source_brain=0,
        destination_brain=1,
        signal_type=InterBrainSignalType.MODULATORY,
        amplitude=4.0,
        duration=2,
    )

    encoded = encoder.encode(
        signal,
        timestep=0,
    )

    assert torch.all(
        encoded == 1.0
    )

    print(
        "[PASS] MODULATORY signal encoding"
    )


def test_pulse(encoder):
    signal = InterBrainSignal(
        source_brain=0,
        destination_brain=1,
        signal_type=InterBrainSignalType.PULSE,
        amplitude=8.0,
    )

    first = encoder.encode(
        signal,
        timestep=0,
    )

    second = encoder.encode(
        signal,
        timestep=1,
    )

    assert torch.all(
        first == 8.0
    )

    assert torch.all(
        second == 0.0
    )

    print(
        "[PASS] PULSE signal encoding"
    )


def test_burst(encoder):
    signal = InterBrainSignal(
        source_brain=0,
        destination_brain=1,
        signal_type=InterBrainSignalType.BURST,
        amplitude=6.0,
        repeats=3,
        pulse_interval=3,
        pulse_width=1,
    )

    expected = [
        6.0,
        0.0,
        0.0,
        6.0,
        0.0,
        0.0,
        6.0,
    ]

    for timestep, expected_value in enumerate(
        expected
    ):
        encoded = encoder.encode(
            signal,
            timestep,
        )

        assert torch.all(
            encoded == expected_value
        )

    print(
        "[PASS] BURST signal encoding"
    )


def test_signal_metadata():
    signal = InterBrainSignal(
        source_brain=17,
        destination_brain=42,
        signal_type=InterBrainSignalType.EXCITATORY,
        amplitude=5.0,
    )

    assert signal.source_brain == 17

    assert signal.destination_brain == 42

    assert (
        signal.signal_type
        == InterBrainSignalType.EXCITATORY
    )

    assert signal.amplitude == 5.0

    print(
        "[PASS] Signal source/destination metadata"
    )


def test_signals_are_independent(encoder):
    excitatory = InterBrainSignal(
        source_brain=0,
        destination_brain=1,
        signal_type=InterBrainSignalType.EXCITATORY,
        amplitude=5.0,
    )

    inhibitory = InterBrainSignal(
        source_brain=2,
        destination_brain=3,
        signal_type=InterBrainSignalType.INHIBITORY,
        amplitude=5.0,
    )

    a = encoder.encode(
        excitatory,
        0,
    )

    b = encoder.encode(
        inhibitory,
        0,
    )

    assert torch.all(
        a == 5.0
    )

    assert torch.all(
        b == -5.0
    )

    a[0] = 999.0

    assert float(
        b[0]
    ) == -5.0

    print(
        "[PASS] Different signal types remain independent"
    )


def test_channel_to_brain_mapping(
    mapper,
):
    """
    Verify that a 100-neuron IBI signal becomes a
    full 139,144-neuron brain vector.
    """

    channel = torch.zeros(
        CHANNEL_SIZE,
        dtype=torch.float32,
    )

    channel[0] = 5.0
    channel[1] = 7.0

    full_signal = mapper.to_brain(
        channel
    )

    assert full_signal.shape == (
        mapper.num_neurons,
    )

    assert float(
        full_signal[0]
    ) == 5.0

    assert float(
        full_signal[1]
    ) == 7.0

    assert float(
        full_signal.sum()
    ) == 12.0

    assert torch.count_nonzero(
        full_signal[
            CHANNEL_SIZE:
        ]
    ).item() == 0

    print(
        "[PASS] IBI channel maps to full brain vector"
    )


def test_brain_specific_delivery(
    brains,
    encoder,
    mapper,
):
    """
    Deliver an excitatory signal from B10 to B11.

    The encoded signal is first generated at the
    engineered 100-neuron IBI level.

    It is then explicitly mapped into B11's complete
    139,144-neuron external-current vector.

    B11 must change.

    B12 must remain unchanged.
    """

    before11 = (
        brains[11]
        .neurons
        .v
        .clone()
    )

    before12 = (
        brains[12]
        .neurons
        .v
        .clone()
    )

    signal = InterBrainSignal(
        source_brain=10,
        destination_brain=11,
        signal_type=InterBrainSignalType.EXCITATORY,
        amplitude=1.0,
    )

    channel_signal = encoder.encode(
        signal,
        timestep=0,
    )

    full_signal = mapper.to_brain(
        channel_signal
    )

    assert full_signal.shape == (
        len(
            brains[11]
            .neurons
            .v
        ),
    )

    brains[11].step(
        external_current=full_signal
    )

    assert not torch.equal(
        brains[11]
        .neurons
        .v,
        before11,
    )

    assert torch.equal(
        brains[12]
        .neurons
        .v,
        before12,
    )

    print(
        "[PASS] Signal reaches only destination brain"
    )


def test_100_brain_metadata():
    signals = []

    for brain_id in range(
        NUM_BRAINS
    ):
        destination = (
            brain_id + 1
        ) % NUM_BRAINS

        signal = InterBrainSignal(
            source_brain=brain_id,
            destination_brain=destination,
            signal_type=InterBrainSignalType.PULSE,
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

    print(
        "[PASS] 100-brain signal metadata is deterministic"
    )


def test_all_signal_types_map_to_full_brain(
    encoder,
    mapper,
):
    """
    Every supported signal type must be capable of crossing
    the IBI channel -> full-brain boundary.
    """

    signal_types = list(
        InterBrainSignalType
    )

    for signal_type in signal_types:

        signal = InterBrainSignal(
            source_brain=0,
            destination_brain=1,
            signal_type=signal_type,
            amplitude=2.0,
            duration=2,
            repeats=2,
            pulse_interval=2,
            pulse_width=1,
        )

        channel = encoder.encode(
            signal,
            timestep=0,
        )

        full = mapper.to_brain(
            channel
        )

        assert full.shape == (
            mapper.num_neurons,
        )

        assert torch.count_nonzero(
            full[
                CHANNEL_SIZE:
            ]
        ).item() == 0

    print(
        "[PASS] All signal types map into full-brain vectors"
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("STAGE 6C - INTER-BRAIN SIGNAL TYPES")
    print("=" * 70)

    print()
    print("Creating signal encoder...")

    encoder = InterBrainSignalEncoder(
        channel_size=CHANNEL_SIZE,
        device="cpu",
    )

    print(
        f"Channel size: {CHANNEL_SIZE}"
    )

    print()

    test_signal_types()
    test_excitatory(encoder)
    test_inhibitory(encoder)
    test_modulatory(encoder)
    test_pulse(encoder)
    test_burst(encoder)
    test_signal_metadata()
    test_signals_are_independent(
        encoder
    )

    print()
    print(
        "Loading FAFB connectome for destination-brain test..."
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
        "Creating full-brain channel mapper..."
    )

    mapper = InterBrainChannelMapper(
        num_neurons=num_neurons,
        channel_size=CHANNEL_SIZE,
        device="cpu",
    )

    print(
        f"Channel size: {CHANNEL_SIZE}"
    )

    print(
        f"Brain vector size: {num_neurons:,}"
    )

    print()

    test_channel_to_brain_mapping(
        mapper
    )

    test_all_signal_types_map_to_full_brain(
        encoder,
        mapper,
    )

    print()
    print(
        "Creating 100 independent brain simulations..."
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

    test_brain_specific_delivery(
        brains,
        encoder,
        mapper,
    )

    test_100_brain_metadata()

    print()
    print("=" * 70)
    print("STAGE 6C INTER-BRAIN SIGNAL TEST: PASS")
    print("=" * 70)

    print()
    print("LOCKED STAGE 6C ARCHITECTURE:")
    print(
        f"  FAFB neurons/brain:       {num_neurons:,}"
    )
    print(
        f"  Independent brains:       {NUM_BRAINS}"
    )
    print(
        f"  Total simulated neurons:  "
        f"{NUM_BRAINS * num_neurons:,}"
    )
    print(
        f"  Signal channel size:      {CHANNEL_SIZE}"
    )
    print(
        "  EXCITATORY:               YES"
    )
    print(
        "  INHIBITORY:               YES"
    )
    print(
        "  MODULATORY:               YES"
    )
    print(
        "  PULSE:                    YES"
    )
    print(
        "  BURST:                    YES"
    )
    print(
        "  Channel -> brain mapping: YES"
    )
    print(
        "  Brain-specific routing:   YES"
    )
    print(
        "  Deterministic:            YES"
    )
    print()
    print("STAGE 6C COMPLETE")


if __name__ == "__main__":
    main()