"""
brain/synaptic_nt_network.py

Stage 4D - Full FAFB neurotransmitter-aware network with
temporally decaying synaptic states.

Pipeline:

    previous spikes
        ?
    NT-specific sparse propagation
        ?
    synaptic events
        ?
    exponentially decaying synaptic states
        ?
    membrane current
        ?
    Stage 2 LIF neurons
        ?
    new spikes

ACH / GLUT:
    excitatory current

GABA:
    inhibitory current

DA / SER / OCT:
    retained as modulatory states but do not directly contribute
    membrane current in this stage.
"""

import numpy as np
import torch

from brain.neuron import LIFNeurons, LIFParams
from brain.synaptic_state import (
    NeurotransmitterSynapticState,
    SynapticStateParams,
)


class SynapticNTNetworkParams:
    """
    Stage 4D network parameters.

    Gains convert synaptic state into the normalized current used
    by the Stage 2 LIF model.

    These are simulation parameters, not experimentally calibrated
    Drosophila conductances.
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


class FlyWireSynapticNTNetwork:
    """
    Full local FAFB network with temporally decaying
    neurotransmitter-specific synaptic states.

    The six NT channels are propagated independently through
    their corresponding sparse CSR matrices.

    DA/SER/OCT states are maintained for future modulation but
    are intentionally excluded from direct membrane current.
    """

    def __init__(
        self,
        connectome,
        neuron_params=None,
        synaptic_state_params=None,
        network_params=None,
        device="cpu",
    ):
        self.connectome = connectome
        self.device = device

        self.network_params = (
            network_params
            or SynapticNTNetworkParams()
        )

        if not connectome.matrices:
            raise RuntimeError(
                "Neurotransmitter connectome has not been built. "
                "Call connectome.build() first."
            )

        self.nt_types = tuple(
            connectome.NT_TYPES
        )

        self.num_neurons = len(
            connectome.neuron_ids
        )

        self.neurons = LIFNeurons(
            num_neurons=self.num_neurons,
            params=neuron_params or LIFParams(),
            device=device,
            dtype=torch.float32,
        )

        self.synaptic_state = (
            NeurotransmitterSynapticState(
                num_neurons=self.num_neurons,
                params=(
                    synaptic_state_params
                    or SynapticStateParams()
                ),
                device=device,
                dtype=torch.float32,
            )
        )

        self.spikes = torch.zeros(
            self.num_neurons,
            device=device,
            dtype=torch.float32,
        )

    def reset_state(self):
        """
        Reset LIF state, previous spikes, and all synaptic states.
        """

        self.neurons.reset_state()
        self.synaptic_state.reset_state()
        self.spikes.zero_()

    def _propagate_channel(self, nt_type):
        """
        Propagate previous timestep spikes through one
        neurotransmitter-specific sparse matrix.
        """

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

    def synaptic_events(self):
        """
        Calculate sparse-connectome events for all six
        neurotransmitter channels.

        Returns:
            dict:
                NT type -> tensor of incoming synaptic events
        """

        events = {}

        for nt in self.nt_types:

            raw = self._propagate_channel(nt)

            events[nt] = torch.from_numpy(
                raw
            ).to(self.device)

        return events

    def update_synaptic_state(self):
        """
        Convert previous spikes into synaptic events and update
        all six decaying synaptic states.
        """

        events = self.synaptic_events()

        return self.synaptic_state.step(
            events
        )

    def synaptic_current(self):
        """
        Calculate membrane current from synaptic states.

        Current Stage 4D membrane effects:

            ACH  +
            GLUT +
            GABA -

        DA/SER/OCT remain available as state variables but are
        not directly injected into the membrane.
        """

        states = self.synaptic_state.state

        p = self.network_params

        current = (
            states("ACH") * p.ach_gain
            + states("GLUT") * p.glut_gain
            - states("GABA") * p.gaba_gain
        )

        return current

    def modulatory_state(self):
        """
        Return the current DA/SER/OCT states.

        These are exposed for future receptor-dependent
        modulation.
        """

        return {
            "DA": self.synaptic_state.state("DA"),
            "SER": self.synaptic_state.state("SER"),
            "OCT": self.synaptic_state.state("OCT"),
        }

    @torch.no_grad()
    def step(self, external_current=None):
        """
        Advance the network by one timestep.

        Ordering:

            previous spikes
                ?
            sparse NT propagation
                ?
            synaptic state update
                ?
            synaptic current
                ?
            LIF update
                ?
            new spikes
        """

        self.update_synaptic_state()

        current = self.synaptic_current()

        if external_current is not None:
            current = current + external_current

        self.spikes = self.neurons.step(
            current
        )

        return self.spikes

    def run(
        self,
        steps,
        external_current=None,
    ):
        """
        Run the network for a fixed number of timesteps.

        Returns:
            Tensor of shape:

                (steps, num_neurons)
        """

        history = []

        for _ in range(steps):

            spikes = self.step(
                external_current
            )

            history.append(spikes)

        return torch.stack(history)
