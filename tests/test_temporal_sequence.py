"""Exercise Stage 6K's input timing with a small synthetic connectome."""
import numpy as np
import pytest

from connectome import test_stage6k_multi_sequence_temporal_computation as stage


class RelayProbe:
    """One weak synapse from the A population to a non-relay neuron."""

    neuron_ids = range(stage.RELAY_SIZE + 1)
    NT_TYPES = ("ACH", "GABA", "GLUT", "DA", "SER", "OCT")
    matrices = {"ACH": True}

    def propagate(self, spikes, nt_type):
        current = np.zeros_like(spikes)
        if nt_type == "ACH":
            current[-1] = spikes[0]
        return current


def test_third_symbol_survives_recovery():
    # Keep the ring longer than the trial so no spike returns to brain 0.
    system = stage.HundredBrainSystem(RelayProbe(), num_brains=17)
    encoder = stage.MultiSequenceTaskEncoder()
    signatures = {}
    for name, sequence in stage.SEQUENCES.items():
        if len(sequence) != 3:
            continue
        signature, history = stage.run_sequence(system, encoder, sequence)
        signatures[name] = signature
        assert [counts[0] for counts in history if counts[0]] == [50, 50, 50], name
    stage.test_temporal_sequence_separation(signatures)


@pytest.mark.parametrize("left,right", [("ABB", "ABA"), ("BAA", "BAB")])
def test_collision_fails_even_within_tolerance(left, right):
    states = {name: ((float(i),),) for i, name in enumerate(stage.SEQUENCES) if len(name) == 3}
    states[left] = ((states[right][0][0] + stage.EPSILON / 2,),)
    with pytest.raises(AssertionError, match="collisions"):
        stage.test_temporal_sequence_separation(states)
