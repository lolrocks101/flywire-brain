"""
connectome/test_synapse.py

Stage 4B validation.

Tests:

    1. Zero input remains zero.
    2. A single event appears immediately.
    3. Synaptic state decays exponentially.
    4. Repeated events accumulate correctly.
    5. Reset clears state.
"""

import math

import torch

from brain.synapse import (
    ExponentialSynapse,
    SynapseParams,
)


def main():

    print("=" * 70)
    print("STAGE 4B - SYNAPTIC DYNAMICS")
    print("=" * 70)

    params = SynapseParams(
        tau_syn=5.0,
        dt=1.0,
    )

    synapse = ExponentialSynapse(
        num_neurons=4,
        params=params,
        device="cpu",
    )

    print("\nTest 1: zero input")

    events = torch.zeros(4)

    state = synapse.step(events)

    assert torch.all(state == 0)

    print("State:", state.tolist())
    print("PASS")

    print("\nTest 2: single synaptic event")

    synapse.reset_state()

    events = torch.zeros(4)
    events[0] = 1.0

    state = synapse.step(events)

    assert math.isclose(
        state[0].item(),
        1.0,
        rel_tol=1e-6,
    )

    assert torch.count_nonzero(state).item() == 1

    print("Initial state:", state.tolist())
    print("PASS")

    print("\nTest 3: exponential decay")

    events.zero_()

    observed = []

    for _ in range(5):
        state = synapse.step(events)
        observed.append(state[0].item())

    expected = [
        math.exp(-1.0 / 5.0),
        math.exp(-2.0 / 5.0),
        math.exp(-3.0 / 5.0),
        math.exp(-4.0 / 5.0),
        math.exp(-5.0 / 5.0),
    ]

    for step, (actual, target) in enumerate(
        zip(observed, expected),
        start=1,
    ):
        print(
            f"t={step}: "
            f"observed={actual:.6f} "
            f"expected={target:.6f}"
        )

        assert math.isclose(
            actual,
            target,
            rel_tol=1e-5,
            abs_tol=1e-6,
        )

    print("PASS")

    print("\nTest 4: repeated events")

    synapse.reset_state()

    events.zero_()

    values = []

    for _ in range(3):
        events[0] = 1.0

        state = synapse.step(events)

        values.append(state[0].item())

        events[0] = 0.0

    expected_second = (
        1.0 * math.exp(-1.0 / 5.0) + 1.0
    )

    expected_third = (
        expected_second * math.exp(-1.0 / 5.0) + 1.0
    )

    print(
        f"t=1: observed={values[0]:.6f} expected=1.000000"
    )

    print(
        f"t=2: observed={values[1]:.6f} "
        f"expected={expected_second:.6f}"
    )

    print(
        f"t=3: observed={values[2]:.6f} "
        f"expected={expected_third:.6f}"
    )

    assert math.isclose(
        values[0],
        1.0,
        rel_tol=1e-5,
    )

    assert math.isclose(
        values[1],
        expected_second,
        rel_tol=1e-5,
    )

    assert math.isclose(
        values[2],
        expected_third,
        rel_tol=1e-5,
    )

    assert values[1] > values[0]
    assert values[2] > values[1]

    print("PASS")

    print("\nTest 5: reset")

    synapse.reset_state()

    assert torch.all(synapse.state == 0)

    print(
        "State after reset:",
        synapse.state.tolist(),
    )

    print("PASS")

    print()
    print("=" * 70)
    print("STAGE 4B SYNAPTIC DYNAMICS TEST: PASS")
    print("=" * 70)


if __name__ == "__main__":
    main()
