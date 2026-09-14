"""
brain/synapse.py

Stage 4B - Exponentially decaying synaptic state.

A presynaptic spike produces an instantaneous synaptic event.
That event then decays exponentially over time.

Equation:

    s[t] = s[t-1] * exp(-dt / tau_syn) + event[t]

This is a generic synaptic-state model. It does not claim that
all FlyWire synapses share identical biological kinetics.
"""

from dataclasses import dataclass

import torch


@dataclass
class SynapseParams:
    tau_syn: float = 5.0
    dt: float = 1.0


class ExponentialSynapse:
    """
    Vectorized exponentially decaying synaptic state.

    State:
        s: one synaptic state value per neuron.

    Input:
        events: synaptic events arriving at each neuron.

    Output:
        updated synaptic state.
    """

    def __init__(
        self,
        num_neurons,
        params: SynapseParams = None,
        device="cpu",
        dtype=torch.float32,
    ):
        self.num_neurons = num_neurons
        self.params = params or SynapseParams()
        self.device = device
        self.dtype = dtype

        if self.params.tau_syn <= 0:
            raise ValueError("tau_syn must be > 0")

        if self.params.dt <= 0:
            raise ValueError("dt must be > 0")

        self.decay = torch.tensor(
            torch.exp(
                torch.tensor(
                    -self.params.dt / self.params.tau_syn,
                    dtype=torch.float64,
                )
            ).item(),
            device=device,
            dtype=dtype,
        )

        self.state = torch.zeros(
            num_neurons,
            device=device,
            dtype=dtype,
        )

    def reset_state(self):
        """Reset all synaptic state to zero."""
        self.state.zero_()

    @torch.no_grad()
    def step(self, events: torch.Tensor) -> torch.Tensor:
        """
        Advance synaptic state by one timestep.

        Equation:

            state = state * decay + events

        Args:
            events:
                Tensor with shape (num_neurons,).

        Returns:
            Updated synaptic state.
        """

        if events.shape != (self.num_neurons,):
            raise ValueError(
                f"Expected events shape "
                f"({self.num_neurons},), "
                f"got {tuple(events.shape)}"
            )

        self.state.mul_(self.decay)
        self.state.add_(events)

        return self.state
