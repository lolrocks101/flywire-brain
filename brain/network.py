"""
brain/network.py
Stage 3C - FlyWire sparse connectome + Stage 2 LIF neurons.
"""

import numpy as np
import torch

from brain.neuron import LIFNeurons, LIFParams
from connectome.sparse_connectome import SparseFlyWireConnectome


class FlyWireNetwork:
    """
    Couples the FlyWire sparse connectome to the Stage 2 LIF population.

    Connectome convention:
        W[post, pre] = synapse count

    Therefore:
        synaptic_input = W @ previous_spikes
    """

    def __init__(
        self,
        connectome,
        neuron_params=None,
        synaptic_gain=0.001,
        device="cpu",
    ):
        self.connectome = connectome
        self.synaptic_gain = synaptic_gain
        self.device = device

        if connectome.matrix is None:
            raise RuntimeError(
                "Connectome has not been built. "
                "Call connectome.build() first."
            )

        self.num_neurons = connectome.matrix.shape[0]

        self.neurons = LIFNeurons(
            num_neurons=self.num_neurons,
            params=neuron_params or LIFParams(),
            device=device,
            dtype=torch.float32,
        )

        self.spikes = torch.zeros(
            self.num_neurons,
            device=device,
            dtype=torch.float32,
        )

    def reset_state(self):
        """Reset neuron state and previous spikes."""
        self.neurons.reset_state()
        self.spikes.zero_()

    def synaptic_current(self):
        """
        Convert previous timestep spikes into synaptic current.

        W[post, pre] = synapse count
        current = synaptic_gain * W @ spikes
        """

        spikes_cpu = self.spikes.detach().cpu().numpy()

        raw_current = self.connectome.propagate(spikes_cpu)

        current = torch.from_numpy(
            np.asarray(raw_current, dtype=np.float32)
        ).to(self.device)

        return current * self.synaptic_gain

    @torch.no_grad()
    def step(self, external_current=None):
        """
        Advance the network by one timestep.

        Synaptic input is generated from spikes emitted on
        the previous timestep.
        """

        current = self.synaptic_current()

        if external_current is not None:
            current = current + external_current

        self.spikes = self.neurons.step(current)

        return self.spikes

    def run(self, steps, external_current=None):
        """Run the network for a fixed number of timesteps."""

        history = []

        for _ in range(steps):
            spikes = self.step(external_current)
            history.append(spikes)

        return torch.stack(history)
