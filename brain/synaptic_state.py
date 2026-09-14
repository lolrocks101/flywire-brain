"""
brain/synaptic_state.py

Stage 4C - Six-channel neurotransmitter synaptic state.

Channels:

    ACH   excitatory
    GLUT  excitatory
    GABA  inhibitory
    DA    modulatory
    SER   modulatory
    OCT   modulatory

Each channel maintains an independent exponentially decaying state.

For each channel:

    s[t] = s[t-1] * decay + events[t]

The state itself is deliberately separated from the eventual membrane
effect. This lets us later implement receptor-specific modulation
without pretending that DA/SER/OCT are simply excitatory currents.
"""

from dataclasses import dataclass

import torch

from brain.synapse import ExponentialSynapse


@dataclass
class SynapticStateParams:
    ach_tau: float = 5.0
    glut_tau: float = 5.0
    gaba_tau: float = 10.0

    da_tau: float = 100.0
    ser_tau: float = 100.0
    oct_tau: float = 100.0

    dt: float = 1.0


class NeurotransmitterSynapticState:
    """
    Six independent exponentially decaying synaptic states.

    The first three channels represent fast synaptic transmission:

        ACH
        GLUT
        GABA

    The last three represent slower modulatory state:

        DA
        SER
        OCT
    """

    NT_TYPES = (
        "ACH",
        "GABA",
        "GLUT",
        "DA",
        "SER",
        "OCT",
    )

    def __init__(
        self,
        num_neurons,
        params: SynapticStateParams = None,
        device="cpu",
        dtype=torch.float32,
    ):
        self.num_neurons = num_neurons
        self.params = params or SynapticStateParams()
        self.device = device
        self.dtype = dtype

        p = self.params

        self.synapses = {
            "ACH": ExponentialSynapse(
                num_neurons,
                params=self._make_params(p.ach_tau),
                device=device,
                dtype=dtype,
            ),
            "GABA": ExponentialSynapse(
                num_neurons,
                params=self._make_params(p.gaba_tau),
                device=device,
                dtype=dtype,
            ),
            "GLUT": ExponentialSynapse(
                num_neurons,
                params=self._make_params(p.glut_tau),
                device=device,
                dtype=dtype,
            ),
            "DA": ExponentialSynapse(
                num_neurons,
                params=self._make_params(p.da_tau),
                device=device,
                dtype=dtype,
            ),
            "SER": ExponentialSynapse(
                num_neurons,
                params=self._make_params(p.ser_tau),
                device=device,
                dtype=dtype,
            ),
            "OCT": ExponentialSynapse(
                num_neurons,
                params=self._make_params(p.oct_tau),
                device=device,
                dtype=dtype,
            ),
        }

    def _make_params(self, tau_syn):
        """
        Create the Stage 4B synapse parameters for one channel.
        """

        from brain.synapse import SynapseParams

        return SynapseParams(
            tau_syn=tau_syn,
            dt=self.params.dt,
        )

    def reset_state(self):
        """Reset every neurotransmitter state."""
        for synapse in self.synapses.values():
            synapse.reset_state()

    @torch.no_grad()
    def step(self, events):
        """
        Advance all six neurotransmitter states.

        Args:
            events:
                Dictionary mapping NT type to a tensor of shape
                (num_neurons,).

        Returns:
            Dictionary mapping NT type to updated state tensor.
        """

        missing = set(self.NT_TYPES) - set(events.keys())

        if missing:
            raise ValueError(
                f"Missing neurotransmitter event channels: "
                f"{sorted(missing)}"
            )

        states = {}

        for nt in self.NT_TYPES:
            states[nt] = self.synapses[nt].step(
                events[nt]
            )

        return states

    def state(self, nt_type):
        """Return the current state for one neurotransmitter."""

        if nt_type not in self.synapses:
            raise KeyError(
                f"Unknown neurotransmitter: {nt_type}"
            )

        return self.synapses[nt_type].state
