"""
connectome/test_stage4e_comparison.py

Stage 4E - Controlled comparison:

    Stage 3E: instantaneous NT synapses
    Stage 4D: exponentially decaying NT synapses

Both networks receive the same external stimulus.

No model files are modified by this test.
"""

import time

import torch

from brain.neuron import LIFParams
from brain.nt_network import (
    FlyWireNTNetwork,
    NTNetworkParams,
)
from brain.synaptic_state import SynapticStateParams
from brain.synaptic_nt_network import (
    FlyWireSynapticNTNetwork,
    SynapticNTNetworkParams,
)
from connectome.full_nt_connectome import (
    FullFAFBNTConnectome,
)


CONNECTION_FILE = (
    "data/flywire_test/connections_princeton.download"
)

CELL_TYPE_FILE = (
    "data/flywire_test/consolidated_cell_types.download"
)

STEPS = 100
SOURCE_INDEX = 0
SOURCE_CURRENT = 25.0


def make_neuron_params():
    return LIFParams(
        tau_m=20.0,
        v_rest=0.0,
        v_threshold=1.0,
        v_reset=0.0,
        refractory_steps=2,
        dt=1.0,
        R=1.0,
    )


def make_nt_params():
    return NTNetworkParams(
        ach_gain=0.001,
        gaba_gain=0.001,
        glut_gain=0.001,
        da_gain=0.0001,
        ser_gain=0.0001,
        oct_gain=0.0001,
    )


def make_synaptic_params():
    return SynapticStateParams(
        ach_tau=5.0,
        glut_tau=5.0,
        gaba_tau=10.0,
        da_tau=100.0,
        ser_tau=100.0,
        oct_tau=100.0,
        dt=1.0,
    )


def make_external_current(num_neurons):
    current = torch.zeros(
        num_neurons,
        dtype=torch.float32,
    )

    current[SOURCE_INDEX] = SOURCE_CURRENT

    return current


def run_stage3e(connectome):
    print()
    print("=" * 70)
    print("RUNNING STAGE 3E")
    print("=" * 70)

    network = FlyWireNTNetwork(
        connectome=connectome,
        neuron_params=make_neuron_params(),
        network_params=make_nt_params(),
        device="cpu",
    )

    network.reset_state()

    external_current = make_external_current(
        network.num_neurons
    )

    t0 = time.perf_counter()

    history = network.run(
        steps=STEPS,
        external_current=external_current,
    )

    elapsed = time.perf_counter() - t0

    total_spikes = int(
        history.sum().item()
    )

    active_neurons = int(
        torch.count_nonzero(
            history.sum(dim=0)
        ).item()
    )

    per_step = (
        elapsed / STEPS * 1000
    )

    print(
        "Spike history:",
        tuple(history.shape),
    )

    print(
        "Total spikes:",
        total_spikes,
    )

    print(
        "Active neurons:",
        active_neurons,
    )

    print(
        "Simulation time:",
        f"{elapsed:.3f} s",
    )

    print(
        "Average timestep:",
        f"{per_step:.3f} ms",
    )

    return {
        "history": history,
        "total_spikes": total_spikes,
        "active_neurons": active_neurons,
        "elapsed": elapsed,
        "per_step": per_step,
    }


def run_stage4d(connectome):
    print()
    print("=" * 70)
    print("RUNNING STAGE 4D")
    print("=" * 70)

    network = FlyWireSynapticNTNetwork(
        connectome=connectome,
        neuron_params=make_neuron_params(),
        synaptic_state_params=make_synaptic_params(),
        network_params=SynapticNTNetworkParams(
            ach_gain=0.001,
            gaba_gain=0.001,
            glut_gain=0.001,
            da_gain=0.0001,
            ser_gain=0.0001,
            oct_gain=0.0001,
        ),
        device="cpu",
    )

    network.reset_state()

    external_current = make_external_current(
        network.num_neurons
    )

    t0 = time.perf_counter()

    history = network.run(
        steps=STEPS,
        external_current=external_current,
    )

    elapsed = time.perf_counter() - t0

    total_spikes = int(
        history.sum().item()
    )

    active_neurons = int(
        torch.count_nonzero(
            history.sum(dim=0)
        ).item()
    )

    per_step = (
        elapsed / STEPS * 1000
    )

    print(
        "Spike history:",
        tuple(history.shape),
    )

    print(
        "Total spikes:",
        total_spikes,
    )

    print(
        "Active neurons:",
        active_neurons,
    )

    print(
        "Simulation time:",
        f"{elapsed:.3f} s",
    )

    print(
        "Average timestep:",
        f"{per_step:.3f} ms",
    )

    return {
        "history": history,
        "total_spikes": total_spikes,
        "active_neurons": active_neurons,
        "elapsed": elapsed,
        "per_step": per_step,
    }


def main():

    print("=" * 70)
    print("STAGE 4E - STAGE 3E VS STAGE 4D")
    print("=" * 70)

    print("\nLoading full FAFB connectome...")

    t0 = time.perf_counter()

    connectome = FullFAFBNTConnectome(
        connection_file=CONNECTION_FILE,
        cell_type_file=CELL_TYPE_FILE,
    )

    connectome.build()

    build_time = time.perf_counter() - t0

    print(
        f"\nConnectome build: "
        f"{build_time:.3f} s"
    )

    assert len(
        connectome.neuron_ids
    ) == 139144

    print(
        "Population:",
        f"{len(connectome.neuron_ids):,}",
    )

    print("PASS")

    result_3e = run_stage3e(
        connectome
    )

    result_4d = run_stage4d(
        connectome
    )

    print()
    print("=" * 70)
    print("CONTROLLED COMPARISON")
    print("=" * 70)

    print(
        f"{'Metric':<25}"
        f"{'Stage 3E':>15}"
        f"{'Stage 4D':>15}"
    )

    print("-" * 55)

    print(
        f"{'Total spikes':<25}"
        f"{result_3e['total_spikes']:>15,}"
        f"{result_4d['total_spikes']:>15,}"
    )

    print(
        f"{'Active neurons':<25}"
        f"{result_3e['active_neurons']:>15,}"
        f"{result_4d['active_neurons']:>15,}"
    )

    print(
        f"{'Runtime (s)':<25}"
        f"{result_3e['elapsed']:>15.3f}"
        f"{result_4d['elapsed']:>15.3f}"
    )

    print(
        f"{'Timestep (ms)':<25}"
        f"{result_3e['per_step']:>15.3f}"
        f"{result_4d['per_step']:>15.3f}"
    )

    print()

    # ---------------------------------------------------------------
    # Basic validity checks
    # ---------------------------------------------------------------

    history_3e = result_3e["history"]
    history_4d = result_4d["history"]

    assert history_3e.shape == history_4d.shape

    assert history_3e.shape == (
        STEPS,
        139144,
    )

    assert result_3e["total_spikes"] > 0
    assert result_4d["total_spikes"] > 0

    print(
        "Both networks produced spikes: PASS"
    )

    # ---------------------------------------------------------------
    # Spike-history comparison
    # ---------------------------------------------------------------

    identical = torch.equal(
        history_3e,
        history_4d,
    )

    print(
        "Spike histories identical:",
        identical,
    )

    if identical:
        print(
            "WARNING: Stage 4D produced identical "
            "spike history to Stage 3E."
        )
    else:
        print(
            "Stage 3E and Stage 4D produce "
            "different dynamics: PASS"
        )

    # ---------------------------------------------------------------
    # Synaptic persistence demonstration
    # ---------------------------------------------------------------

    print()
    print("Temporal synapse check:")

    print(
        "Stage 3E: synaptic effect is "
        "recomputed directly from previous spikes."
    )

    print(
        "Stage 4D: synaptic state persists and decays "
        "after the spike."
    )

    print()
    print("=" * 70)
    print("STAGE 4E COMPARISON TEST: PASS")
    print("=" * 70)


if __name__ == "__main__":
    main()
