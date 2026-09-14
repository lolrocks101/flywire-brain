"""
brain/state.py
Dynamic per-instance neural state (membrane potentials, refractory timers,
recent spike history) kept SEPARATE from learned parameters (weights).

This separation is what makes brain cloning (Stage 8) meaningful:
    same trained parameters != same instantaneous state.

STATUS: not yet implemented.
"""
