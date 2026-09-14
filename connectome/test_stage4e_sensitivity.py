"""
connectome/test_stage4e_sensitivity.py

Stage 4E - Synaptic-gain sensitivity comparison.

Compares:
    Stage 3E = instantaneous neurotransmitter effect
    Stage 4D = temporally decaying synaptic state

The FAFB connectome and neuron model remain unchanged.

Only the excitatory/inhibitory synaptic gain is varied.
"""

import time

import torch

from brain.neuron import LIFParams
from brain.nt_network import FlyWireNTNetwork, NTNetworkParams
from brain.synaptic_state import SynapticStateParams
from brain.synaptic_nt_network import (
    FlyWireSynapticNTNetwork,
    SynapticNTNetworkParams,
)
from connectome.full_nt_connectome import FullFAFBNTConnectome


CONNECTION_FILE = "data/flywire_test/connections_princeton.download"
CELL_TYPE_FILE = "data/flywire_test/consolidated_cell_types.download"

STEPS = 100
SOURCE_INDEX = 0
SOURCE_CURRENT = 25.0

GAINS = (
    0.001,
    0.005,
    0.01,
    0.05,
    0.10,
)


def neuron_params():
    return LIFParams(
        tau_m=20.0,
        v_rest=0.0,
        v_threshold=1.0,
        v_reset=0.0,
        refractory_steps=2,
        dt=1.0,
        R=1.0,
    )


def external_current(num_neurons):
    current = torch.zeros(
        num_neurons,
        dtype=torch.float32,
    )
    current[SOURCE_INDEX] = SOURCE_CURRENT
    return current


def run_stage3e(connectome, gain):
    params = NTNetworkParams(
        ach_gain=gain,
        gaba_gain=gain,
        glut_gain=gain,
        da_gain=gain * 0.1,
        ser_gain=gain * 0.1,
        oct_gain=gain * 0.1,
    )

    network = FlyWireNTNetwork(
        connectome=connectome,
        neuron_params=neuron_params(),
        network_params=params,
        device="cpu",
    )

    network.reset_state()

    current = external_current(network.num_neurons)

    start = time.perf_counter()

    history = network.run(
        steps=STEPS,
        external_current=current,
    )

    elapsed = time.perf_counter() - start

    total_spikes = int(history.sum().item())

    active_neurons = int(
        torch.count_nonzero(
            history.sum(dim=0)
        ).item()
    )

    return history, total_spikes, active_neurons, elapsed


def run_stage4d(connectome, gain):
    network = FlyWireSynapticNTNetwork(
        connectome=connectome,
        neuron_params=neuron_params(),
        synaptic_state_params=SynapticStateParams(
            ach_tau=5.0,
            glut_tau=5.0,
            gaba_tau=10.0,
            da_tau=100.0,
            ser_tau=100.0,
            oct_tau=100.0,
            dt=1.0,
        ),
        network_params=SynapticNTNetworkParams(
            ach_gain=gain,
            gaba_gain=gain,
            glut_gain=gain,
            da_gain=gain * 0.1,
            ser_gain=gain * 0.1,
            oct_gain=gain * 0.1,
        ),
        device="cpu",
    )

    network.reset_state()

    current = external_current(network.num_neurons)

    start = time.perf_counter()

    history = network.run(
        steps=STEPS,
        external_current=current,
    )

    elapsed = time.perf_counter() - start

    total_spikes = int(history.sum().item())

    active_neurons = int(
        torch.count_nonzero(
            history.sum(dim=0)
        ).item()
    )

    return history, total_spikes, active_neurons, elapsed


def main():

    print("=" * 70)
    print("STAGE 4E - SYNAPTIC GAIN SENSITIVITY")
    print("=" * 70)

    print("\nLoading full FAFB connectome...")

    start = time.perf_counter()

    connectome = FullFAFBNTConnectome(
        connection_file=CONNECTION_FILE,
        cell_type_file=CELL_TYPE_FILE,
    )

    connectome.build()

    print(
        f"\nConnectome build time: "
        f"{time.perf_counter() - start:.3f} s"
    )

    assert len(connectome.neuron_ids) == 139144

    print(
        "Population:",
        f"{len(connectome.neuron_ids):,}",
    )
    print("Population check: PASS")

    results = []

    for gain in GAINS:

        print()
        print("=" * 70)
        print(f"GAIN = {gain}")
        print("=" * 70)

        h3, s3, a3, t3 = run_stage3e(
            connectome,
            gain,
        )

        h4, s4, a4, t4 = run_stage4d(
            connectome,
            gain,
        )

        identical = torch.equal(
            h3,
            h4,
        )

        different_elements = int(
            torch.count_nonzero(
                h3 != h4
            ).item()
        )

        print(
            f"Stage 3E: "
            f"spikes={s3:,}, "
            f"active={a3:,}, "
            f"time={t3:.3f}s"
        )

        print(
            f"Stage 4D: "
            f"spikes={s4:,}, "
            f"active={a4:,}, "
            f"time={t4:.3f}s"
        )

        print(
            f"Spike histories identical: "
            f"{identical}"
        )

        print(
            f"Different spike-history elements: "
            f"{different_elements:,}"
        )

        results.append(
            (
                gain,
                s3,
                a3,
                t3,
                s4,
                a4,
                t4,
                identical,
                different_elements,
            )
        )

    print()
    print("=" * 70)
    print("STAGE 4E SENSITIVITY SUMMARY")
    print("=" * 70)

    print(
        f"{'Gain':>8}"
        f"{'3E spikes':>12}"
        f"{'4D spikes':>12}"
        f"{'3E active':>12}"
        f"{'4D active':>12}"
        f"{'Different':>14}"
    )

    print("-" * 70)

    for (
        gain,
        s3,
        a3,
        t3,
        s4,
        a4,
        t4,
        identical,
        different,
    ) in results:

        print(
            f"{gain:>8.3f}"
            f"{s3:>12,}"
            f"{s4:>12,}"
            f"{a3:>12,}"
            f"{a4:>12,}"
            f"{different:>14,}"
        )

    print()

    changed = any(
        not row[7]
        for row in results
    )

    if changed:
        print(
            "RESULT: Temporal synapses produce "
            "different network dynamics at one or more gains."
        )
        print(
            "STAGE 4E SENSITIVITY TEST: PASS"
        )
    else:
        print(
            "RESULT: No difference detected across "
            "the tested gains."
        )
        print(
            "STAGE 4E SENSITIVITY TEST: INCONCLUSIVE"
        )

    print("=" * 70)


if __name__ == "__main__":
    main()
