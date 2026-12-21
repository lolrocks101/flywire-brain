"""Exercise relay timing without a GPU or the full biological network."""
from itertools import product

import torch

from connectome import test_stage6n6_boolean_scaling as scaling


class IsolatedRelays:
    def propagate(self, spikes):
        return {nt: torch.zeros_like(spikes) for nt in scaling.NT_TYPES}


def test_two_gate_truth_table(monkeypatch):
    monkeypatch.setattr(scaling, "DEVICE", "cpu")
    monkeypatch.setattr(scaling, "NUM_BRAINS", 4)
    monkeypatch.setattr(scaling, "NEURONS_PER_BRAIN", scaling.RELAY_CHANNELS_PER_BRAIN)
    circuit = scaling.build_scaling_circuit(2)
    for pattern in product((0, 1), repeat=3):
        expected = scaling.evaluate_circuit_software(circuit, pattern)
        result = scaling.run_circuit(circuit, IsolatedRelays(), pattern)
        history = [0] * scaling.SIM_STEPS
        # The first gate emits at step 3 and the second at step 5.
        history[4] = expected
        assert result["output_history"] == history, pattern
        assert result["deterministic"]
