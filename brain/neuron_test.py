"""
brain/neuron.py
Stage 2 - Leaky Integrate-and-Fire (LIF) neuron model.

Vectorized across all neurons in a brain - every operation acts on whole
tensors, never loops over individual neurons in Python.

Update rule (forward-Euler integration of the standard LIF equation):

    dV/dt = ( -(V - v_rest) + R * I ) / tau_m

    V[t+dt] = V[t] + dt * dV/dt
            = V[t] + (dt / tau_m) * ( -(V[t] - v_rest) + R * I[t] )

On spike (V >= v_threshold):
    - a spike is emitted for that neuron this step
    - V is reset to v_reset
    - the neuron becomes refractory for `refractory_steps` steps, during
      which its membrane potential is held at v_reset and incoming current
      is ignored

=== ENGINEERING SIMPLIFICATIONS (documented, not silent) ===
  - Membrane resistance R is fixed at 1.0 for every neuron. FlyWire's
    connectome-only export has no measured membrane resistance, capacitance,
    or other biophysical parameter per neuron - a single global R=1 is a
    documented placeholder, not a biological claim, and is exposed as a
    config value so it can be revisited.
  - tau_m, v_threshold, v_reset, v_rest, refractory_steps are shared across
    every neuron by default (homogeneous population). Real Drosophila
    neurons vary widely here; this file accepts per-neuron tensors as an
    extension point but does not implement per-type parameterization yet -
    that is a Stage-2 follow-up, not assumed solved.
  - Point-neuron model: no dendritic compartments, no spatial structure
    within a neuron.
"""
from dataclasses import dataclass

import torch


@dataclass
class LIFParams:
    tau_m: float = 20.0             # membrane time constant (ms)
    v_rest: float = 0.0             # resting potential
    v_threshold: float = 1.0        # spike threshold
    v_reset: float = 0.0            # post-spike reset potential
    refractory_steps: int = 2       # timesteps held at v_reset after a spike
    dt: float = 1.0                 # simulation timestep (ms)
    R: float = 1.0                  # membrane resistance (see module docstring)


class LIFNeurons:
    """
    Vectorized LIF population of `num_neurons` neurons living on `device`.
    Call step(input_current) once per timestep; it returns a (num_neurons,)
    float32 spike tensor (1.0 = spiked this step, 0.0 = did not).
    """

    def __init__(self, num_neurons, params: LIFParams = None, device="cpu",
                 dtype=torch.float32):
        self.num_neurons = num_neurons
        self.params = params or LIFParams()
        self.device = device
        self.dtype = dtype

        self.v = torch.full((num_neurons,), self.params.v_rest,
                             device=device, dtype=dtype)
        self.refractory_countdown = torch.zeros(
            num_neurons, device=device, dtype=torch.long
        )
        self._alpha = self.params.dt / self.params.tau_m

    def reset_state(self):
        """Reset membrane potentials and refractory timers. This is the
        per-instance DYNAMIC state - not parameters/weights. See
        brain/state.py: same trained parameters != same instantaneous state,
        which is exactly what makes brain cloning (Stage 8) meaningful."""
        self.v.fill_(self.params.v_rest)
        self.refractory_countdown.zero_()

    @torch.no_grad()
    def step(self, input_current: torch.Tensor) -> torch.Tensor:
        """
        input_current: (num_neurons,) tensor - net input current this
        timestep (external sensory drive and/or synaptic input summed).

        Returns: (num_neurons,) tensor in self.dtype, 1.0 where that neuron
        spiked this step, 0.0 otherwise.
        """
        p = self.params
        not_refractory = self.refractory_countdown <= 0

        dv = self._alpha * (-(self.v - p.v_rest) + p.R * input_current)
        v_updated = self.v + dv
        self.v = torch.where(not_refractory, v_updated,
                              torch.full_like(self.v, p.v_reset))

        spikes = (self.v >= p.v_threshold) & not_refractory
        self.v = torch.where(spikes, torch.full_like(self.v, p.v_reset), self.v)

        self.refractory_countdown = torch.where(
            spikes,
            torch.full_like(self.refractory_countdown, p.refractory_steps),
            torch.clamp(self.refractory_countdown - 1, min=0),
        )

        return spikes.to(self.dtype)

