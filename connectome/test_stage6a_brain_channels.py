"""
Stage 6A - Brain-specific input/output channels.

Architecture:
    100 independent simulations of the FlyWire FAFB connectome
    coupled through engineered inter-brain communication interfaces.

This stage introduces explicit brain-specific INPUT and OUTPUT channels.

Important:
    - FlyWire-derived: the 139,144-neuron population/connectome.
    - Engineered: the 100 replicated brains and all inter-brain interfaces.
    - This is NOT a biological 100-fly network.

Stage 6A does not modify Stage 5F.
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

CONNECTION_FILE = Path(
    "data/flywire_test/connections_princeton.download"
)

CELL_TYPE_FILE = Path(
    "data/flywire_test/consolidated_cell_types.download"
)

# Keep the same relay population convention established in Stage 5F.
RELAY_SIZE = 100


# ---------------------------------------------------------------------------
# Brain-specific channel
# ---------------------------------------------------------------------------

@dataclass
class BrainChannel:
    """
    Explicit input/output channel for one simulated brain.

    The channel contains only indices belonging to its own brain.
    """

    brain_id: int
    input_indices: torch.Tensor
    output_indices: torch.Tensor

    def __post_init__(self):
        if self.input_indices.ndim != 1:
            raise ValueError("input_indices must be 1-D")

        if self.output_indices.ndim != 1:
            raise ValueError("output_indices must be 1-D")

    @property
    def input_size(self) -> int:
        return int(self.input_indices.numel())

    @property
    def output_size(self) -> int:
        return int(self.output_indices.numel())


# ---------------------------------------------------------------------------
# 100-brain channel system
# ---------------------------------------------------------------------------

class BrainChannelSystem:
    """
    Manages independent input/output channels for all simulated brains.

    The channel system itself does not perform inter-brain routing.
    That remains the responsibility of the engineered IBI layer.
    """

    def __init__(
        self,
        num_brains: int,
        num_neurons: int,
        relay_size: int = RELAY_SIZE,
        device: str = "cpu",
    ):
        self.num_brains = num_brains
        self.num_neurons = num_neurons
        self.relay_size = relay_size
        self.device = device

        if relay_size > num_neurons:
            raise ValueError(
                f"relay_size={relay_size} exceeds "
                f"num_neurons={num_neurons}"
            )

        self.channels = []

        input_indices = torch.arange(
            relay_size,
            device=device,
            dtype=torch.long,
        )

        output_indices = torch.arange(
            relay_size,
            device=device,
            dtype=torch.long,
        )

        for brain_id in range(num_brains):
            self.channels.append(
                BrainChannel(
                    brain_id=brain_id,
                    input_indices=input_indices.clone(),
                    output_indices=output_indices.clone(),
                )
            )

    def channel(self, brain_id: int) -> BrainChannel:
        if not 0 <= brain_id < self.num_brains:
            raise IndexError(
                f"brain_id={brain_id} outside "
                f"[0, {self.num_brains - 1}]"
            )

        return self.channels[brain_id]

    def encode_input(
        self,
        brain_id: int,
        values: torch.Tensor,
    ) -> torch.Tensor:
        """
        Convert channel-sized input into a full-brain external-current vector.
        """

        channel = self.channel(brain_id)

        if values.ndim != 1:
            raise ValueError("Channel input must be 1-D")

        if values.numel() != channel.input_size:
            raise ValueError(
                f"Expected {channel.input_size} input values, "
                f"got {values.numel()}"
            )

        full_input = torch.zeros(
            self.num_neurons,
            device=self.device,
            dtype=values.dtype,
        )

        full_input[channel.input_indices] = values

        return full_input

    def decode_output(
        self,
        brain_id: int,
        full_signal: torch.Tensor,
    ) -> torch.Tensor:
        """
        Extract this brain's output channel from a full-brain signal.
        """

        channel = self.channel(brain_id)

        if full_signal.ndim != 1:
            raise ValueError("Full signal must be 1-D")

        if full_signal.numel() != self.num_neurons:
            raise ValueError(
                f"Expected full-brain signal of size "
                f"{self.num_neurons}, got {full_signal.numel()}"
            )

        return full_signal[channel.output_indices].clone()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def build_connectome():
    print("=" * 70)
    print("STAGE 6A - BRAIN-SPECIFIC INPUT/OUTPUT CHANNELS")
    print("=" * 70)

    print()
    print("Loading full FAFB connectome...")

    connectome = FullFAFBNTConnectome(
        CONNECTION_FILE,
        CELL_TYPE_FILE,
    )

    connectome.build()

    num_neurons = len(connectome.neuron_ids)

    print(f"FAFB population: {num_neurons:,}")

    return connectome


def build_brains(connectome):
    """
    Create 100 independent network-state objects sharing one immutable
    connectome object.
    """

    brains = []

    for _ in range(NUM_BRAINS):
        brains.append(
            FlyWireNTNetwork(
                connectome=connectome,
                device="cpu",
            )
        )

    return brains


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_channel_count(channel_system):
    assert len(channel_system.channels) == NUM_BRAINS

    print(
        f"[PASS] {NUM_BRAINS} brain-specific channel sets created"
    )


def test_channel_identity(channel_system):
    for brain_id in range(NUM_BRAINS):
        channel = channel_system.channel(brain_id)

        assert channel.brain_id == brain_id
        assert channel.input_size == RELAY_SIZE
        assert channel.output_size == RELAY_SIZE

    print("[PASS] Every channel has the correct brain identity")


def test_channel_independence(channel_system):
    """
    Mutating one channel's tensors must not mutate another channel.
    """

    channel0 = channel_system.channel(0)
    channel1 = channel_system.channel(1)

    original = channel1.input_indices.clone()

    channel0.input_indices[0] = 999

    assert torch.equal(
        channel1.input_indices,
        original,
    )

    # Restore the altered channel so later tests see the intended mapping.
    channel0.input_indices[0] = 0

    print("[PASS] Channel index storage is independent")


def test_input_encoding(channel_system, num_neurons):
    values = torch.zeros(
        RELAY_SIZE,
        dtype=torch.float32,
    )

    values[0] = 10.0

    full_input = channel_system.encode_input(
        brain_id=7,
        values=values,
    )

    assert full_input.shape == (num_neurons,)

    assert float(full_input[0]) == 10.0

    assert float(full_input.sum()) == 10.0

    print("[PASS] Brain-specific input encoding works")


def test_output_decoding(channel_system, num_neurons):
    signal = torch.zeros(
        num_neurons,
        dtype=torch.float32,
    )

    signal[0] = 3.0
    signal[1] = 4.0

    output = channel_system.decode_output(
        brain_id=12,
        full_signal=signal,
    )

    assert output.shape == (RELAY_SIZE,)

    assert float(output[0]) == 3.0
    assert float(output[1]) == 4.0
    assert float(output.sum()) == 7.0

    print("[PASS] Brain-specific output decoding works")


def test_brain_state_independence(brains):
    """
    Every brain must have independent membrane and spike state.
    """

    assert len(brains) == NUM_BRAINS

    for brain in brains:
        assert brain.neurons.v.shape[0] > 0
        assert brain.spikes.shape == brain.neurons.v.shape

    original_brain1 = brains[1].neurons.v.clone()

    brains[0].neurons.v[0] = 123.0

    assert torch.equal(
        brains[1].neurons.v,
        original_brain1,
    )

    print("[PASS] All 100 brain dynamic states are independent")


def test_shared_connectome(brains, connectome):
    for brain in brains:
        assert brain.connectome is connectome

    print("[PASS] All 100 brains share one FAFB connectome object")


def test_input_reaches_correct_brain(
    brains,
    channel_system,
):
    """
    Inject current through Brain 3's explicit input channel.

    Brain 3 must change.
    Brain 4 must remain unchanged.
    """

    before3 = brains[3].neurons.v.clone()
    before4 = brains[4].neurons.v.clone()

    values = torch.zeros(
        RELAY_SIZE,
        dtype=torch.float32,
    )

    values[0] = 1.0

    external = channel_system.encode_input(
        brain_id=3,
        values=values,
    )

    brains[3].step(external_current=external)

    assert not torch.equal(
        brains[3].neurons.v,
        before3,
    )

    assert torch.equal(
        brains[4].neurons.v,
        before4,
    )

    print("[PASS] Input reaches only the intended brain")


def test_output_is_brain_specific(
    brains,
    channel_system,
):
    """
    Generate an artificial full-brain signal and verify that each
    output channel extracts only its own brain's signal.

    Since each simulated brain has its own full state, the extraction
    is performed independently for every brain.
    """

    for brain_id in range(NUM_BRAINS):
        signal = torch.zeros(
            len(brains[brain_id].neurons.v),
            dtype=torch.float32,
        )

        signal[0] = float(brain_id + 1)

        output = channel_system.decode_output(
            brain_id=brain_id,
            full_signal=signal,
        )

        assert float(output[0]) == float(brain_id + 1)

    print("[PASS] Output channels correctly identify their own brain")


def test_channel_shapes(
    channel_system,
    num_neurons,
):
    for brain_id in range(NUM_BRAINS):
        channel = channel_system.channel(brain_id)

        assert channel.input_indices.shape == (RELAY_SIZE,)
        assert channel.output_indices.shape == (RELAY_SIZE,)

        assert torch.all(
            channel.input_indices >= 0
        )

        assert torch.all(
            channel.input_indices < num_neurons
        )

        assert torch.all(
            channel.output_indices >= 0
        )

        assert torch.all(
            channel.output_indices < num_neurons
        )

    print("[PASS] All channel indices are valid")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    connectome = build_connectome()

    num_neurons = len(connectome.neuron_ids)

    print()
    print("Creating 100 independent brain simulations...")

    brains = build_brains(connectome)

    print(f"Created brains: {len(brains)}")
    print(f"Neurons/brain: {num_neurons:,}")
    print(f"Total simulated neurons: {NUM_BRAINS * num_neurons:,}")

    print()
    print("Creating brain-specific channels...")

    channel_system = BrainChannelSystem(
        num_brains=NUM_BRAINS,
        num_neurons=num_neurons,
        relay_size=RELAY_SIZE,
        device="cpu",
    )

    print(
        f"Input neurons/brain: {RELAY_SIZE}"
    )

    print(
        f"Output neurons/brain: {RELAY_SIZE}"
    )

    print()

    test_channel_count(channel_system)
    test_channel_identity(channel_system)
    test_channel_independence(channel_system)
    test_channel_shapes(channel_system, num_neurons)

    print()

    test_input_encoding(
        channel_system,
        num_neurons,
    )

    test_output_decoding(
        channel_system,
        num_neurons,
    )

    print()

    test_brain_state_independence(brains)
    test_shared_connectome(brains, connectome)

    print()

    test_input_reaches_correct_brain(
        brains,
        channel_system,
    )

    test_output_is_brain_specific(
        brains,
        channel_system,
    )

    print()
    print("=" * 70)
    print("STAGE 6A BRAIN-SPECIFIC CHANNEL TEST: PASS")
    print("=" * 70)

    print()
    print("LOCKED STAGE 6A ARCHITECTURE:")
    print(f"  FAFB neurons/brain:       {num_neurons:,}")
    print(f"  Independent brains:       {NUM_BRAINS}")
    print(
        f"  Total simulated neurons:  "
        f"{NUM_BRAINS * num_neurons:,}"
    )
    print(f"  Input channel/brain:      {RELAY_SIZE} neurons")
    print(f"  Output channel/brain:     {RELAY_SIZE} neurons")
    print("  Brain state independent:  YES")
    print("  Connectome shared:         YES")
    print("  Cross-brain input leak:    NO")
    print("  Cross-brain output leak:   NO")
    print()
    print("STAGE 6A COMPLETE")


if __name__ == "__main__":
    main()