"""
connectome/test_synaptic_state.py

Stage 4C validation.

Tests:

    1. All six channels initialize to zero.
    2. A single event reaches only its selected channel.
    3. All six channels accept independent events.
    4. Fast and slow channels decay at their configured rates.
    5. Repeated events accumulate independently.
    6. Reset clears every channel.
"""

import math

import torch

from brain.synaptic_state import (
    NeurotransmitterSynapticState,
    SynapticStateParams,
)


def zero_events(num_neurons):
    return {
        nt: torch.zeros(
            num_neurons,
            dtype=torch.float32,
        )
        for nt in NeurotransmitterSynapticState.NT_TYPES
    }


def main():

    print("=" * 70)
    print("STAGE 4C - NEUROTRANSMITTER SYNAPTIC STATE")
    print("=" * 70)

    num_neurons = 8

    params = SynapticStateParams(
        ach_tau=5.0,
        glut_tau=5.0,
        gaba_tau=10.0,
        da_tau=100.0,
        ser_tau=100.0,
        oct_tau=100.0,
        dt=1.0,
    )

    state = NeurotransmitterSynapticState(
        num_neurons=num_neurons,
        params=params,
        device="cpu",
    )

    print("\nTest 1: all channels initialize to zero")

    events = zero_events(num_neurons)

    states = state.step(events)

    for nt in state.NT_TYPES:

        assert states[nt].shape == (
            num_neurons,
        )

        assert torch.count_nonzero(
            states[nt]
        ).item() == 0

        print(
            f"{nt:5s}: zero PASS"
        )

    print("PASS")

    print("\nTest 2: isolated ACH event")

    state.reset_state()

    events = zero_events(num_neurons)

    events["ACH"][0] = 1.0

    states = state.step(events)

    assert math.isclose(
        states["ACH"][0].item(),
        1.0,
        rel_tol=1e-6,
    )

    for nt in state.NT_TYPES:

        if nt != "ACH":

            assert torch.count_nonzero(
                states[nt]
            ).item() == 0

    print(
        "ACH state:",
        states["ACH"].tolist(),
    )

    print("Other channels remain zero: PASS")
    print("PASS")

    print("\nTest 3: independent six-channel events")

    state.reset_state()

    events = zero_events(num_neurons)

    for index, nt in enumerate(state.NT_TYPES):
        events[nt][index] = float(index + 1)

    states = state.step(events)

    for index, nt in enumerate(state.NT_TYPES):

        expected = float(index + 1)

        actual = states[nt][index].item()

        print(
            f"{nt:5s}: "
            f"observed={actual:.6f} "
            f"expected={expected:.6f}"
        )

        assert math.isclose(
            actual,
            expected,
            rel_tol=1e-6,
        )

    print("PASS")

    print("\nTest 4: channel-specific decay")

    state.reset_state()

    events = zero_events(num_neurons)

    events["ACH"][0] = 1.0
    events["GABA"][1] = 1.0
    events["DA"][2] = 1.0

    state.step(events)

    states = state.step(
        zero_events(num_neurons)
    )

    expected_ach = math.exp(-1.0 / 5.0)
    expected_gaba = math.exp(-1.0 / 10.0)
    expected_da = math.exp(-1.0 / 100.0)

    actual_ach = states["ACH"][0].item()
    actual_gaba = states["GABA"][1].item()
    actual_da = states["DA"][2].item()

    print(
        f"ACH: "
        f"observed={actual_ach:.6f} "
        f"expected={expected_ach:.6f}"
    )

    print(
        f"GABA: "
        f"observed={actual_gaba:.6f} "
        f"expected={expected_gaba:.6f}"
    )

    print(
        f"DA: "
        f"observed={actual_da:.6f} "
        f"expected={expected_da:.6f}"
    )

    assert math.isclose(
        actual_ach,
        expected_ach,
        rel_tol=1e-5,
    )

    assert math.isclose(
        actual_gaba,
        expected_gaba,
        rel_tol=1e-5,
    )

    assert math.isclose(
        actual_da,
        expected_da,
        rel_tol=1e-5,
    )

    assert actual_ach < actual_gaba < actual_da

    print(
        "Decay ordering "
        "(ACH < GABA < DA): PASS"
    )

    print("PASS")

    print("\nTest 5: repeated independent events")

    state.reset_state()

    events = zero_events(num_neurons)

    for _ in range(3):

        events["ACH"][0] = 1.0

        states = state.step(events)

        events["ACH"][0] = 0.0

    expected = (
        1.0
        + math.exp(-1.0 / 5.0)
        + math.exp(-2.0 / 5.0)
    )

    actual = states["ACH"][0].item()

    print(
        f"ACH accumulated state: "
        f"observed={actual:.6f} "
        f"expected={expected:.6f}"
    )

    assert math.isclose(
        actual,
        expected,
        rel_tol=1e-5,
    )

    print("PASS")

    print("\nTest 6: reset")

    state.reset_state()

    for nt in state.NT_TYPES:

        assert torch.count_nonzero(
            state.state(nt)
        ).item() == 0

        print(
            f"{nt:5s}: reset PASS"
        )

    print("PASS")

    print()
    print("=" * 70)
    print("STAGE 4C SYNAPTIC STATE TEST: PASS")
    print("=" * 70)


if __name__ == "__main__":
    main()
