"""
Stage 6B - Controlled Stimulus Encoding.

Builds deterministic external stimulus patterns for the
brain-specific input channels created in Stage 6A.

Supported stimulus types:
    - single pulse
    - sustained
    - burst

This stage tests stimulus construction and brain-specific delivery.

Important:
    - FlyWire-derived: 139,144-neuron FAFB population.
    - Engineered: stimulus channels and 100-brain architecture.
    - This is NOT a biological stimulus model.
"""

from dataclasses import dataclass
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
# Stimulus definitions
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Stimulus:
    """
    Deterministic stimulus definition.

    amplitude:
        External current applied to active channel neurons.

    start_step:
        First active timestep.

    duration:
        Number of active timesteps.

    pulse_interval:
        Distance between burst pulses.

    pulse_width:
        Duration of each pulse.

    repeats:
        Number of burst pulses.
    """

    amplitude: float
    start_step: int
    duration: int = 1
    pulse_interval: int = 1
    pulse_width: int = 1
    repeats: int = 1

    def __post_init__(self):
        if self.amplitude < 0:
            raise ValueError("amplitude must be >= 0")

        if self.start_step < 0:
            raise ValueError("start_step must be >= 0")

        if self.duration <= 0:
            raise ValueError("duration must be > 0")

        if self.pulse_interval <= 0:
            raise ValueError("pulse_interval must be > 0")

        if self.pulse_width <= 0:
            raise ValueError("pulse_width must be > 0")

        if self.repeats <= 0:
            raise ValueError("repeats must be > 0")


# ---------------------------------------------------------------------------
# Stimulus encoder
# ---------------------------------------------------------------------------

class StimulusEncoder:
    """
    Converts high-level stimulus definitions into channel-sized
    tensors or complete brain-sized external-current tensors.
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

    # -----------------------------------------------------------------------
    # Channel-level encoders
    # -----------------------------------------------------------------------

    def single_pulse(
        self,
        amplitude: float,
    ) -> torch.Tensor:
        """
        One channel-wide pulse.
        """

        signal = torch.zeros(
            self.channel_size,
            dtype=torch.float32,
            device=self.device,
        )

        signal[:] = amplitude

        return signal

    def sustained(
        self,
        amplitude: float,
        duration: int,
    ) -> torch.Tensor:
        """
        Channel-wide sustained stimulus represented as
        [time, channel].
        """

        if duration <= 0:
            raise ValueError("duration must be > 0")

        signal = torch.zeros(
            duration,
            self.channel_size,
            dtype=torch.float32,
            device=self.device,
        )

        signal[:] = amplitude

        return signal

    def burst(
        self,
        amplitude: float,
        repeats: int,
        pulse_width: int,
        pulse_interval: int,
    ) -> torch.Tensor:
        """
        Repeated channel-wide pulses.

        Example:
            repeats=3
            pulse_width=1
            pulse_interval=3

        produces:

            pulse . . pulse . . pulse
        """

        if repeats <= 0:
            raise ValueError("repeats must be > 0")

        if pulse_width <= 0:
            raise ValueError("pulse_width must be > 0")

        if pulse_interval <= 0:
            raise ValueError("pulse_interval must be > 0")

        total_steps = (
            (repeats - 1) * pulse_interval
            + pulse_width
        )

        signal = torch.zeros(
            total_steps,
            self.channel_size,
            dtype=torch.float32,
            device=self.device,
        )

        for pulse in range(repeats):
            start = pulse * pulse_interval
            end = min(
                start + pulse_width,
                total_steps,
            )

            signal[start:end] = amplitude

        return signal

    # -----------------------------------------------------------------------
    # Full-brain encoding
    # -----------------------------------------------------------------------

    def channel_to_brain(
        self,
        channel_signal: torch.Tensor,
    ) -> torch.Tensor:
        """
        Place a channel-sized vector into the first channel_size
        neurons of a complete brain-sized current vector.
        """

        if channel_signal.ndim != 1:
            raise ValueError(
                "channel_signal must be 1-D"
            )

        if channel_signal.numel() != self.channel_size:
            raise ValueError(
                f"Expected {self.channel_size} channel values, "
                f"got {channel_signal.numel()}"
            )

        full_signal = torch.zeros(
            self.num_neurons,
            dtype=channel_signal.dtype,
            device=self.device,
        )

        full_signal[:self.channel_size] = channel_signal

        return full_signal

    def encode_timestep(
        self,
        stimulus: Stimulus,
        timestep: int,
    ) -> torch.Tensor:
        """
        Generate one complete brain-sized external-current vector
        for a specific simulation timestep.
        """

        if timestep < 0:
            raise ValueError("timestep must be >= 0")

        channel = torch.zeros(
            self.channel_size,
            dtype=torch.float32,
            device=self.device,
        )

        # Single/sustained stimulus.
        if stimulus.repeats == 1:
            if (
                stimulus.start_step
                <= timestep
                < stimulus.start_step + stimulus.duration
            ):
                channel[:] = stimulus.amplitude

        # Burst stimulus.
        else:
            for pulse in range(stimulus.repeats):
                pulse_start = (
                    stimulus.start_step
                    + pulse * stimulus.pulse_interval
                )

                pulse_end = (
                    pulse_start
                    + stimulus.pulse_width
                )

                if pulse_start <= timestep < pulse_end:
                    channel[:] = stimulus.amplitude
                    break

        return self.channel_to_brain(channel)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_single_pulse(encoder):
    signal = encoder.single_pulse(5.0)

    assert signal.shape == (CHANNEL_SIZE,)
    assert torch.all(signal == 5.0)

    print("[PASS] Single-pulse encoding")


def test_sustained(encoder):
    signal = encoder.sustained(
        amplitude=3.0,
        duration=5,
    )

    assert signal.shape == (5, CHANNEL_SIZE)
    assert torch.all(signal == 3.0)

    print("[PASS] Sustained stimulus encoding")


def test_burst(encoder):
    signal = encoder.burst(
        amplitude=7.0,
        repeats=3,
        pulse_width=1,
        pulse_interval=3,
    )

    assert signal.shape == (7, CHANNEL_SIZE)

    expected = [
        7.0,
        0.0,
        0.0,
        7.0,
        0.0,
        0.0,
        7.0,
    ]

    for step, expected_value in enumerate(expected):
        assert torch.all(
            signal[step] == expected_value
        )

    print("[PASS] Burst stimulus encoding")


def test_brain_mapping(encoder):
    channel = torch.zeros(
        CHANNEL_SIZE,
        dtype=torch.float32,
    )

    channel[0] = 10.0
    channel[1] = 20.0

    brain_signal = encoder.channel_to_brain(channel)

    assert brain_signal.shape == (
        encoder.num_neurons,
    )

    assert float(brain_signal[0]) == 10.0
    assert float(brain_signal[1]) == 20.0

    assert float(brain_signal.sum()) == 30.0

    # Everything outside the input channel must remain zero.
    assert torch.count_nonzero(
        brain_signal[CHANNEL_SIZE:]
    ).item() == 0

    print("[PASS] Channel-to-brain mapping")


def test_timed_single_pulse(encoder):
    stimulus = Stimulus(
        amplitude=11.0,
        start_step=5,
        duration=1,
        repeats=1,
    )

    for step in range(10):
        signal = encoder.encode_timestep(
            stimulus,
            step,
        )

        if step == 5:
            assert float(signal.sum()) == 1100.0
        else:
            assert float(signal.sum()) == 0.0

    print("[PASS] Timed single-pulse stimulus")


def test_timed_sustained(encoder):
    stimulus = Stimulus(
        amplitude=2.0,
        start_step=3,
        duration=4,
        repeats=1,
    )

    active_steps = []

    for step in range(10):
        signal = encoder.encode_timestep(
            stimulus,
            step,
        )

        if float(signal.sum()) > 0:
            active_steps.append(step)

    assert active_steps == [3, 4, 5, 6]

    print("[PASS] Timed sustained stimulus")


def test_timed_burst(encoder):
    stimulus = Stimulus(
        amplitude=4.0,
        start_step=2,
        pulse_width=1,
        pulse_interval=3,
        repeats=3,
    )

    active_steps = []

    for step in range(12):
        signal = encoder.encode_timestep(
            stimulus,
            step,
        )

        if float(signal.sum()) > 0:
            active_steps.append(step)

    assert active_steps == [2, 5, 8]

    print("[PASS] Timed burst stimulus")


def test_brain_specific_delivery(
    brains,
    encoder,
):
    """
    Inject a stimulus into Brain 10 only.

    Brain 10 must receive it.
    Brain 11 must remain unchanged.
    """

    before10 = brains[10].neurons.v.clone()
    before11 = brains[11].neurons.v.clone()

    stimulus = Stimulus(
        amplitude=1.0,
        start_step=0,
        duration=1,
        repeats=1,
    )

    external = encoder.encode_timestep(
        stimulus,
        timestep=0,
    )

    brains[10].step(
        external_current=external
    )

    assert not torch.equal(
        brains[10].neurons.v,
        before10,
    )

    assert torch.equal(
        brains[11].neurons.v,
        before11,
    )

    print("[PASS] Stimulus reaches only the selected brain")


def test_determinism(encoder):
    stimulus = Stimulus(
        amplitude=9.0,
        start_step=4,
        pulse_width=2,
        pulse_interval=4,
        repeats=4,
    )

    first = []

    second = []

    for step in range(20):
        first.append(
            encoder.encode_timestep(
                stimulus,
                step,
            )
        )

        second.append(
            encoder.encode_timestep(
                stimulus,
                step,
            )
        )

    for a, b in zip(first, second):
        assert torch.equal(a, b)

    print("[PASS] Stimulus generation is deterministic")


def test_100_brains(
    connectome,
):
    brains = []

    for _ in range(NUM_BRAINS):
        brains.append(
            FlyWireNTNetwork(
                connectome=connectome,
                device="cpu",
            )
        )

    assert len(brains) == NUM_BRAINS

    num_neurons = len(connectome.neuron_ids)

    for brain in brains:
        assert brain.neurons.v.shape == (
            num_neurons,
        )

    print("[PASS] 100 brains accept the stimulus architecture")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("STAGE 6B - CONTROLLED STIMULUS ENCODING")
    print("=" * 70)

    print()
    print("Loading full FAFB connectome...")

    connectome = FullFAFBNTConnectome(
        CONNECTION_FILE,
        CELL_TYPE_FILE,
    )

    connectome.build()

    num_neurons = len(connectome.neuron_ids)

    print()
    print(f"FAFB population: {num_neurons:,}")

    print()
    print("Creating stimulus encoder...")

    encoder = StimulusEncoder(
        num_neurons=num_neurons,
        channel_size=CHANNEL_SIZE,
        device="cpu",
    )

    print(
        f"Stimulus channel size: {CHANNEL_SIZE}"
    )

    print()

    test_single_pulse(encoder)
    test_sustained(encoder)
    test_burst(encoder)
    test_brain_mapping(encoder)
    test_timed_single_pulse(encoder)
    test_timed_sustained(encoder)
    test_timed_burst(encoder)

    print()
    print("Creating 100 independent brain simulations...")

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

    test_brain_specific_delivery(
        brains,
        encoder,
    )

    test_determinism(encoder)

    print()

    # Confirm the complete 100-brain architecture.
    test_100_brains(connectome)

    print()
    print("=" * 70)
    print("STAGE 6B CONTROLLED STIMULUS TEST: PASS")
    print("=" * 70)

    print()
    print("LOCKED STAGE 6B ARCHITECTURE:")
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
        f"  Input channel/brain:      {CHANNEL_SIZE}"
    )
    print(
        f"  Stimulus types:           "
        f"single / sustained / burst"
    )
    print("  Timed stimulation:        YES")
    print("  Brain-specific delivery:  YES")
    print("  Deterministic:             YES")
    print()
    print("STAGE 6B COMPLETE")


if __name__ == "__main__":
    main()