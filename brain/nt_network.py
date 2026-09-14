"""
brain/nt_network.py

Stage 3E - Neurotransmitter-aware FlyWire network.

Uses the six neurotransmitter-specific sparse matrices from
connectome.nt_connectome.NeurotransmitterConnectome.

Current explicit modeling assumptions:

    ACH  -> excitatory
    GLUT -> excitatory
    GABA -> inhibitory

    DA   -> modulatory/excitatory placeholder
    SER  -> modulatory/excitatory placeholder
    OCT  -> modulatory/excitatory placeholder

These signs and gains are configuration parameters, not claims that
the model fully reproduces Drosophila synaptic physiology.
"""

import numpy as np
import torch

from brain.neuron import LIFNeurons, LIFParams


class NTNetworkParams:
    """
    Synaptic gains for each neurotransmitter channel.

    The values are deliberately small because each matrix entry contains
    synapse counts rather than normalized synaptic weights.
    """

    def __init__(
        self,
        ach_gain=0.001,
        gaba_gain=0.001,
        glut_gain=0.001,
        da_gain=0.0001,
        ser_gain=0.0001,
        oct_gain=0.0001,
    ):
        self.ach_gain = ach_gain
        self.gaba_gain = gaba_gain
        self.glut_gain = glut_gain
        self.da_gain = da_gain
        self.ser_gain = ser_gain
        self.oct_gain = oct_gain


class FlyWireNTNetwork:
    """
    FlyWire connectome coupled to Stage 2 LIF neurons with
    neurotransmitter-specific synaptic currents.
    """

    def __init__(
        self,
        connectome,
        neuron_params=None,
        network_params=None,
        device="cpu",
    ):
        self.connectome = connectome
        self.network_params = (
            network_params or NTNetworkParams()
        )
        self.device = device

        if not connectome.matrices:
            raise RuntimeError(
                "Neurotransmitter connectome has not been built. "
                "Call connectome.build() first."
            )

        self.nt_types = tuple(connectome.NT_TYPES)

        self.num_neurons = len(connectome.neuron_ids)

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

    def _propagate_channel(self, nt_type):
        """Propagate previous spikes through one NT channel."""

        spikes_cpu = (
            self.spikes
            .detach()
            .cpu()
            .numpy()
        )

        output = self.connectome.propagate(
            spikes_cpu,
            nt_type,
        )

        return np.asarray(
            output,
            dtype=np.float32,
        )

    def synaptic_currents(self):
        """
        Calculate each neurotransmitter channel separately.

        Returns:
            dict mapping NT type -> torch tensor
        """

        p = self.network_params

        gains = {
            "ACH": p.ach_gain,
            "GABA": p.gaba_gain,
            "GLUT": p.glut_gain,
            "DA": p.da_gain,
            "SER": p.ser_gain,
            "OCT": p.oct_gain,
        }

        currents = {}

        for nt in self.nt_types:
            raw = self._propagate_channel(nt)

            current = torch.from_numpy(raw).to(
                self.device
            )

            currents[nt] = current * gains[nt]

        return currents

    def synaptic_current(self):
        """
        Combine neurotransmitter channels into the net current.

        Explicit signs:

            ACH  +
            GLUT +
            GABA -
            DA   +
            SER  +
            OCT  +

        GABA is the only explicitly inhibitory channel in this
        first neurotransmitter-aware model.
        """

        currents = self.synaptic_currents()

        total = (
            currents["ACH"]
            + currents["GLUT"]
            - currents["GABA"]
            + currents["DA"]
            + currents["SER"]
            + currents["OCT"]
        )

        return total

    @torch.no_grad()
    def step(self, external_current=None):
        """
        Advance the network by one timestep.
        """

        current = self.synaptic_current()

        if external_current is not None:
            current = current + external_current

        self.spikes = self.neurons.step(current)

        return self.spikes

    def run(self, steps, external_current=None):
        """
        Run the network for a fixed number of timesteps.

        Returns:
            Tensor of shape (steps, num_neurons)
        """

        history = []

        for _ in range(steps):
            spikes = self.step(external_current)
            history.append(spikes)

        return torch.stack(history)
