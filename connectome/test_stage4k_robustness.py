"""
connectome/test_stage4k_robustness.py

Stage 4K - Critical-transition robustness.

Baseline from Stage 4J:

    0.24550 -> no propagation
    0.24555 -> large recurrent cascade

This stage asks:

    Does the qualitative transition survive changes
    to important model parameters?

We test paired gains:

    LOW  = 0.24550
    HIGH = 0.24555

A robust transition should preserve the qualitative
difference:

    LOW  -> isolated
    HIGH -> recurrent cascade

Parameters varied:
    1. Baseline
    2. Membrane time constant
    3. Synaptic time constant
    4. Refractory period
    5. Excitatory/inhibitory balance
    6. External pulse strength

IMPORTANT:
    These are model robustness experiments.
    They are NOT biological calibration experiments.
"""

import time

import torch

from connectome.full_nt_connectome import FullFAFBNTConnectome
from brain.neuron import LIFParams
from brain.synaptic_state import SynapticStateParams
from brain.synaptic_nt_network import (
    FlyWireSynapticNTNetwork,
    SynapticNTNetworkParams,
)


CONNECTION_FILE = "data/flywire_test/connections_princeton.download"
CELL_TYPE_FILE = "data/flywire_test/consolidated_cell_types.download"

SOURCE_INDEX = 0
SIMULATION_STEPS = 200
PULSE_DURATION = 1

LOW_GAIN = 0.24550
HIGH_GAIN = 0.24555


EXPERIMENTS = (
    {
        "name": "BASELINE",
        "neuron_params": LIFParams(
            tau_m=20.0,
            v_rest=0.0,
            v_threshold=1.0,
            v_reset=0.0,
            refractory_steps=2,
            dt=1.0,
            R=1.0,
        ),
        "synaptic_params": SynapticStateParams(
            ach_tau=5.0,
            glut_tau=5.0,
            gaba_tau=10.0,
            da_tau=100.0,
            ser_tau=100.0,
            oct_tau=100.0,
            dt=1.0,
        ),
        "ach_factor": 1.0,
        "gaba_factor": 1.0,
        "glut_factor": 1.0,
        "pulse": 25.0,
    },

    {
        "name": "TAU_M_10",
        "neuron_params": LIFParams(
            tau_m=10.0,
            v_rest=0.0,
            v_threshold=1.0,
            v_reset=0.0,
            refractory_steps=2,
            dt=1.0,
            R=1.0,
        ),
        "synaptic_params": SynapticStateParams(
            ach_tau=5.0,
            glut_tau=5.0,
            gaba_tau=10.0,
            da_tau=100.0,
            ser_tau=100.0,
            oct_tau=100.0,
            dt=1.0,
        ),
        "ach_factor": 1.0,
        "gaba_factor": 1.0,
        "glut_factor": 1.0,
        "pulse": 25.0,
    },

    {
        "name": "TAU_M_30",
        "neuron_params": LIFParams(
            tau_m=30.0,
            v_rest=0.0,
            v_threshold=1.0,
            v_reset=0.0,
            refractory_steps=2,
            dt=1.0,
            R=1.0,
        ),
        "synaptic_params": SynapticStateParams(
            ach_tau=5.0,
            glut_tau=5.0,
            gaba_tau=10.0,
            da_tau=100.0,
            ser_tau=100.0,
            oct_tau=100.0,
            dt=1.0,
        ),
        "ach_factor": 1.0,
        "gaba_factor": 1.0,
        "glut_factor": 1.0,
        "pulse": 25.0,
    },

    {
        "name": "SYN_TAU_FAST",
        "neuron_params": LIFParams(
            tau_m=20.0,
            v_rest=0.0,
            v_threshold=1.0,
            v_reset=0.0,
            refractory_steps=2,
            dt=1.0,
            R=1.0,
        ),
        "synaptic_params": SynapticStateParams(
            ach_tau=2.5,
            glut_tau=2.5,
            gaba_tau=5.0,
            da_tau=100.0,
            ser_tau=100.0,
            oct_tau=100.0,
            dt=1.0,
        ),
        "ach_factor": 1.0,
        "gaba_factor": 1.0,
        "glut_factor": 1.0,
        "pulse": 25.0,
    },

    {
        "name": "SYN_TAU_SLOW",
        "neuron_params": LIFParams(
            tau_m=20.0,
            v_rest=0.0,
            v_threshold=1.0,
            v_reset=0.0,
            refractory_steps=2,
            dt=1.0,
            R=1.0,
        ),
        "synaptic_params": SynapticStateParams(
            ach_tau=10.0,
            glut_tau=10.0,
            gaba_tau=20.0,
            da_tau=100.0,
            ser_tau=100.0,
            oct_tau=100.0,
            dt=1.0,
        ),
        "ach_factor": 1.0,
        "gaba_factor": 1.0,
        "glut_factor": 1.0,
        "pulse": 25.0,
    },

    {
        "name": "REFRACTORY_1",
        "neuron_params": LIFParams(
            tau_m=20.0,
            v_rest=0.0,
            v_threshold=1.0,
            v_reset=0.0,
            refractory_steps=1,
            dt=1.0,
            R=1.0,
        ),
        "synaptic_params": SynapticStateParams(
            ach_tau=5.0,
            glut_tau=5.0,
            gaba_tau=10.0,
            da_tau=100.0,
            ser_tau=100.0,
            oct_tau=100.0,
            dt=1.0,
        ),
        "ach_factor": 1.0,
        "gaba_factor": 1.0,
        "glut_factor": 1.0,
        "pulse": 25.0,
    },

    {
        "name": "REFRACTORY_4",
        "neuron_params": LIFParams(
            tau_m=20.0,
            v_rest=0.0,
            v_threshold=1.0,
            v_reset=0.0,
            refractory_steps=4,
            dt=1.0,
            R=1.0,
        ),
        "synaptic_params": SynapticStateParams(
            ach_tau=5.0,
            glut_tau=5.0,
            gaba_tau=10.0,
            da_tau=100.0,
            ser_tau=100.0,
            oct_tau=100.0,
            dt=1.0,
        ),
        "ach_factor": 1.0,
        "gaba_factor": 1.0,
        "glut_factor": 1.0,
        "pulse": 25.0,
    },

    {
        "name": "GABA_STRONG",
        "neuron_params": LIFParams(),
        "synaptic_params": SynapticStateParams(),
        "ach_factor": 1.0,
        "gaba_factor": 1.25,
        "glut_factor": 1.0,
        "pulse": 25.0,
    },

    {
        "name": "GABA_WEAK",
        "neuron_params": LIFParams(),
        "synaptic_params": SynapticStateParams(),
        "ach_factor": 1.0,
        "gaba_factor": 0.75,
        "glut_factor": 1.0,
        "pulse": 25.0,
    },

    {
        "name": "EXCITATION_STRONG",
        "neuron_params": LIFParams(),
        "synaptic_params": SynapticStateParams(),
        "ach_factor": 1.25,
        "gaba_factor": 1.0,
        "glut_factor": 1.25,
        "pulse": 25.0,
    },

    {
        "name": "EXCITATION_WEAK",
        "neuron_params": LIFParams(),
        "synaptic_params": SynapticStateParams(),
        "ach_factor": 0.75,
        "gaba_factor": 1.0,
        "glut_factor": 0.75,
        "pulse": 25.0,
    },

    {
        "name": "PULSE_WEAK",
        "neuron_params": LIFParams(),
        "synaptic_params": SynapticStateParams(),
        "ach_factor": 1.0,
        "gaba_factor": 1.0,
        "glut_factor": 1.0,
        "pulse": 20.0,
    },

    {
        "name": "PULSE_STRONG",
        "neuron_params": LIFParams(),
        "synaptic_params": SynapticStateParams(),
        "ach_factor": 1.0,
        "gaba_factor": 1.0,
        "glut_factor": 1.0,
        "pulse": 30.0,
    },
)


def run_experiment(
    connectome,
    gain,
    neuron_params,
    synaptic_params,
    ach_factor,
    gaba_factor,
    glut_factor,
    pulse,
):

    params = SynapticNTNetworkParams(
        ach_gain=gain * ach_factor,
        gaba_gain=gain * gaba_factor,
        glut_gain=gain * glut_factor,
        da_gain=0.0001,
        ser_gain=0.0001,
        oct_gain=0.0001,
    )

    network = FlyWireSynapticNTNetwork(
        connectome=connectome,
        neuron_params=neuron_params,
        synaptic_state_params=synaptic_params,
        network_params=params,
        device="cpu",
    )

    network.reset_state()

    external_current = torch.zeros(
        network.num_neurons,
        dtype=torch.float32,
    )

    external_current[SOURCE_INDEX] = pulse

    total_spikes = 0
    source_spikes = 0

    active_neurons_mask = torch.zeros(
        network.num_neurons,
        dtype=torch.bool,
    )

    peak_active = 0
    first_downstream = None
    last_active = -1

    start = time.perf_counter()

    for step in range(SIMULATION_STEPS):

        current = (
            external_current
            if step < PULSE_DURATION
            else None
        )

        spikes = network.step(current)

        spikes_cpu = spikes.detach().cpu()

        spike_count = int(
            spikes_cpu.sum().item()
        )

        total_spikes += spike_count

        source_spikes += int(
            spikes_cpu[SOURCE_INDEX].item()
        )

        active_now = int(
            (spikes_cpu > 0).sum().item()
        )

        if active_now > peak_active:
            peak_active = active_now

        active_neurons_mask |= (
            spikes_cpu > 0
        )

        downstream_count = int(
            spikes_cpu.sum().item()
            - spikes_cpu[SOURCE_INDEX].item()
        )

        if (
            downstream_count > 0
            and first_downstream is None
        ):
            first_downstream = step

        if active_now > 0:
            last_active = step

    elapsed = (
        time.perf_counter()
        - start
    )

    downstream_spikes = (
        total_spikes - source_spikes
    )

    active_neurons = int(
        active_neurons_mask.sum().item()
    )

    return {
        "gain": gain,
        "total_spikes": total_spikes,
        "downstream_spikes": downstream_spikes,
        "active_neurons": active_neurons,
        "peak_active": peak_active,
        "first_downstream": first_downstream,
        "last_active": last_active,
        "runtime": elapsed,
    }


def classify(result):

    if result["downstream_spikes"] == 0:
        return "ISOLATED"

    if result["downstream_spikes"] > 1_000_000:
        return "CASCADE"

    return "PROPAGATION"


def main():

    print("=" * 70)
    print("STAGE 4K - CRITICAL TRANSITION ROBUSTNESS")
    print("=" * 70)
    print()

    print("Baseline critical bracket:")
    print(
        f"  {LOW_GAIN:.5f} < g_c <= "
        f"{HIGH_GAIN:.5f}"
    )

    print()
    print(
        "Each experiment tests both sides of the "
        "baseline boundary."
    )

    print()
    print(
        f"Experiments: {len(EXPERIMENTS)}"
    )

    print()
    print("Loading full FAFB connectome...")

    connectome = FullFAFBNTConnectome(
        connection_file=CONNECTION_FILE,
        cell_type_file=CELL_TYPE_FILE,
    )

    build_start = time.perf_counter()

    connectome.build()

    build_time = (
        time.perf_counter()
        - build_start
    )

    print()
    print(
        f"Connectome build: "
        f"{build_time:.3f} s"
    )

    assert (
        len(connectome.neuron_ids)
        == 139144
    )

    print(
        "Population check: PASS"
    )

    all_results = []

    for experiment in EXPERIMENTS:

        name = experiment["name"]

        print()
        print("=" * 70)
        print(name)
        print("=" * 70)

        low_result = run_experiment(
            connectome=connectome,
            gain=LOW_GAIN,
            neuron_params=experiment["neuron_params"],
            synaptic_params=experiment["synaptic_params"],
            ach_factor=experiment["ach_factor"],
            gaba_factor=experiment["gaba_factor"],
            glut_factor=experiment["glut_factor"],
            pulse=experiment["pulse"],
        )

        high_result = run_experiment(
            connectome=connectome,
            gain=HIGH_GAIN,
            neuron_params=experiment["neuron_params"],
            synaptic_params=experiment["synaptic_params"],
            ach_factor=experiment["ach_factor"],
            gaba_factor=experiment["gaba_factor"],
            glut_factor=experiment["glut_factor"],
            pulse=experiment["pulse"],
        )

        low_class = classify(low_result)
        high_class = classify(high_result)

        transition_preserved = (
            low_class == "ISOLATED"
            and high_class == "CASCADE"
        )

        print()
        print(
            f"LOW  {LOW_GAIN:.5f}: "
            f"{low_result['total_spikes']:,} spikes | "
            f"{low_result['active_neurons']:,} active | "
            f"{low_class}"
        )

        print(
            f"HIGH {HIGH_GAIN:.5f}: "
            f"{high_result['total_spikes']:,} spikes | "
            f"{high_result['active_neurons']:,} active | "
            f"{high_class}"
        )

        print(
            f"Transition preserved: "
            f"{'YES' if transition_preserved else 'NO'}"
        )

        all_results.append({
            "name": name,
            "low": low_result,
            "high": high_result,
            "preserved": transition_preserved,
        })

    print()
    print("=" * 70)
    print("STAGE 4K SUMMARY")
    print("=" * 70)

    print(
        f"{'Experiment':<22} "
        f"{'LOW':>12} "
        f"{'HIGH':>12} "
        f"{'Transition':>14}"
    )

    print("-" * 65)

    for result in all_results:

        low = result["low"]
        high = result["high"]

        print(
            f"{result['name']:<22} "
            f"{low['total_spikes']:>12,} "
            f"{high['total_spikes']:>12,} "
            f"{'PRESERVED' if result['preserved'] else 'CHANGED':>14}"
        )

    preserved_count = sum(
        1
        for result in all_results
        if result["preserved"]
    )

    total_count = len(all_results)

    print()
    print(
        f"Transitions preserved: "
        f"{preserved_count}/{total_count}"
    )

    print()
    print("=" * 70)
    print("STAGE 4K INTERPRETATION")
    print("=" * 70)

    if preserved_count == total_count:

        print(
            "The isolated-to-cascade transition survived"
        )

        print(
            "all tested parameter perturbations."
        )

        print()
        print(
            "This supports the conclusion that the"
        )

        print(
            "transition is a robust dynamical property"
        )

        print(
            "of this model configuration."
        )

    elif preserved_count > 0:

        print(
            "The transition survived some but not all"
        )

        print(
            "parameter perturbations."
        )

        print()
        print(
            "Therefore the transition is robust in some"
        )

        print(
            "regimes but sensitive to specific modeling"
        )

        print(
            "assumptions."
        )

    else:

        print(
            "The transition did not survive the tested"
        )

        print(
            "parameter perturbations."
        )

        print()
        print(
            "The observed threshold is therefore highly"
        )

        print(
            "dependent on the baseline model parameters."
        )

    print()
    print("NOTE:")
    print(
        "This experiment does not establish biological"
    )

    print(
        "criticality. It tests robustness of a numerical"
    )

    print(
        "transition in the current simulator."
    )

    print()
    print("=" * 70)
    print("STAGE 4K TEST COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()