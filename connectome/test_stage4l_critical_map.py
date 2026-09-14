"""
connectome/test_stage4l_critical_map.py

Stage 4L - Automated critical-gain mapping.

Instead of assuming one universal critical gain, estimate the
transition point separately for several model parameter regimes.

Classification:
    ISOLATED    = 0 downstream spikes
    PROPAGATION = downstream activity, but < 1,000,000 spikes
    CASCADE     = >= 1,000,000 downstream spikes

Search strategy:
    Coarse scan first, then binary refinement around the first
    isolated -> active transition.

IMPORTANT:
    The resulting critical gains describe this simulator/model.
    They are NOT biological measurements.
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
PULSE = 25.0

# Gain scan.
COARSE_GAINS = [
    0.05,
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
]

# Refine the bracket to this width.
TARGET_WIDTH = 0.005

CASCADE_THRESHOLD = 1_000_000


EXPERIMENTS = (
    {
        "name": "BASELINE",
        "neuron_params": LIFParams(),
        "synaptic_params": SynapticStateParams(),
        "ach_factor": 1.0,
        "gaba_factor": 1.0,
        "glut_factor": 1.0,
        "pulse": 25.0,
    },

    {
        "name": "TAU_M_10",
        "neuron_params": LIFParams(
            tau_m=10.0,
        ),
        "synaptic_params": SynapticStateParams(),
        "ach_factor": 1.0,
        "gaba_factor": 1.0,
        "glut_factor": 1.0,
        "pulse": 25.0,
    },

    {
        "name": "TAU_M_30",
        "neuron_params": LIFParams(
            tau_m=30.0,
        ),
        "synaptic_params": SynapticStateParams(),
        "ach_factor": 1.0,
        "gaba_factor": 1.0,
        "glut_factor": 1.0,
        "pulse": 25.0,
    },

    {
        "name": "SYN_TAU_FAST",
        "neuron_params": LIFParams(),
        "synaptic_params": SynapticStateParams(
            ach_tau=2.5,
            glut_tau=2.5,
            gaba_tau=5.0,
        ),
        "ach_factor": 1.0,
        "gaba_factor": 1.0,
        "glut_factor": 1.0,
        "pulse": 25.0,
    },

    {
        "name": "SYN_TAU_SLOW",
        "neuron_params": LIFParams(),
        "synaptic_params": SynapticStateParams(
            ach_tau=10.0,
            glut_tau=10.0,
            gaba_tau=20.0,
        ),
        "ach_factor": 1.0,
        "gaba_factor": 1.0,
        "glut_factor": 1.0,
        "pulse": 25.0,
    },

    {
        "name": "REFRACTORY_1",
        "neuron_params": LIFParams(
            refractory_steps=1,
        ),
        "synaptic_params": SynapticStateParams(),
        "ach_factor": 1.0,
        "gaba_factor": 1.0,
        "glut_factor": 1.0,
        "pulse": 25.0,
    },

    {
        "name": "REFRACTORY_4",
        "neuron_params": LIFParams(
            refractory_steps=4,
        ),
        "synaptic_params": SynapticStateParams(),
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
)


def classify(total_spikes, source_spikes):
    downstream = total_spikes - source_spikes

    if downstream == 0:
        return "ISOLATED"

    if downstream >= CASCADE_THRESHOLD:
        return "CASCADE"

    return "PROPAGATION"


def run_network(
    connectome,
    gain,
    neuron_params,
    synaptic_params,
    ach_factor,
    gaba_factor,
    glut_factor,
    pulse,
):
    network_params = SynapticNTNetworkParams(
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
        network_params=network_params,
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
    active_mask = torch.zeros(
        network.num_neurons,
        dtype=torch.bool,
    )

    first_downstream = None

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

        source_count = int(
            spikes_cpu[SOURCE_INDEX].item()
        )

        downstream_count = (
            spike_count - source_count
        )

        total_spikes += spike_count
        source_spikes += source_count

        active_mask |= spikes_cpu > 0

        if (
            downstream_count > 0
            and first_downstream is None
        ):
            first_downstream = step

    return {
        "gain": gain,
        "total_spikes": total_spikes,
        "source_spikes": source_spikes,
        "downstream_spikes": (
            total_spikes - source_spikes
        ),
        "active_neurons": int(
            active_mask.sum().item()
        ),
        "first_downstream": first_downstream,
        "class": classify(
            total_spikes,
            source_spikes,
        ),
    }


def run_regime(connectome, experiment):

    print()
    print("=" * 70)
    print(experiment["name"])
    print("=" * 70)

    results = []

    # ----------------------------------------------------------
    # Coarse scan
    # ----------------------------------------------------------

    print()
    print("Coarse scan:")

    for gain in COARSE_GAINS:

        start = time.perf_counter()

        result = run_network(
            connectome=connectome,
            gain=gain,
            neuron_params=experiment["neuron_params"],
            synaptic_params=experiment["synaptic_params"],
            ach_factor=experiment["ach_factor"],
            gaba_factor=experiment["gaba_factor"],
            glut_factor=experiment["glut_factor"],
            pulse=experiment["pulse"],
        )

        elapsed = (
            time.perf_counter() - start
        )

        results.append(result)

        print(
            f"  {gain:.3f} -> "
            f"{result['total_spikes']:>10,} spikes | "
            f"{result['active_neurons']:>6,} active | "
            f"{result['class']:<11} | "
            f"{elapsed:.2f}s"
        )

    # ----------------------------------------------------------
    # Find first transition from isolated to active.
    # ----------------------------------------------------------

    active_result = None
    active_index = None

    for i, result in enumerate(results):

        if result["downstream_spikes"] > 0:
            active_result = result
            active_index = i
            break

    if active_result is None:

        print()
        print(
            "No downstream propagation found up to "
            f"{COARSE_GAINS[-1]:.3f}."
        )

        return {
            "name": experiment["name"],
            "critical_low": None,
            "critical_high": None,
            "width": None,
            "status": "NO_TRANSITION",
            "results": results,
        }

    if active_index == 0:

        print()
        print(
            "Propagation already exists at the minimum "
            f"tested gain {COARSE_GAINS[0]:.3f}."
        )

        return {
            "name": experiment["name"],
            "critical_low": None,
            "critical_high": COARSE_GAINS[0],
            "width": None,
            "status": "BELOW_SCAN_RANGE",
            "results": results,
        }

    low = COARSE_GAINS[active_index - 1]
    high = COARSE_GAINS[active_index]

    print()
    print(
        "Initial active bracket:"
        f" {low:.3f} < g_c <= {high:.3f}"
    )

    # ----------------------------------------------------------
    # Binary refinement.
    # ----------------------------------------------------------

    iteration = 0

    while (
        high - low > TARGET_WIDTH
    ):

        iteration += 1

        mid = (
            low + high
        ) / 2.0

        result = run_network(
            connectome=connectome,
            gain=mid,
            neuron_params=experiment["neuron_params"],
            synaptic_params=experiment["synaptic_params"],
            ach_factor=experiment["ach_factor"],
            gaba_factor=experiment["gaba_factor"],
            glut_factor=experiment["glut_factor"],
            pulse=experiment["pulse"],
        )

        print(
            f"  refine {iteration:02d}: "
            f"{mid:.6f} -> "
            f"{result['total_spikes']:,} spikes | "
            f"{result['class']}"
        )

        if result["downstream_spikes"] > 0:
            high = mid
        else:
            low = mid

    print()
    print(
        f"Final bracket: "
        f"{low:.6f} < g_c <= {high:.6f}"
    )

    print(
        f"Bracket width: "
        f"{high - low:.6f}"
    )

    return {
        "name": experiment["name"],
        "critical_low": low,
        "critical_high": high,
        "width": high - low,
        "status": "FOUND",
        "results": results,
    }


def main():

    print("=" * 70)
    print("STAGE 4L - AUTOMATED CRITICAL-GAIN MAP")
    print("=" * 70)

    print()
    print(
        "Full FAFB population: 139,144 neurons"
    )

    print(
        "Simulation: 200 ms"
    )

    print(
        "Pulse: 25.0 for 1 ms"
    )

    print(
        "Coarse gain range: "
        "0.05 -> 0.50"
    )

    print(
        f"Refinement target: "
        f"{TARGET_WIDTH:.3f}"
    )

    print()
    print("Loading full FAFB connectome...")

    connectome = FullFAFBNTConnectome(
        connection_file=CONNECTION_FILE,
        cell_type_file=CELL_TYPE_FILE,
    )

    start = time.perf_counter()

    connectome.build()

    print()
    print(
        f"Connectome build time: "
        f"{time.perf_counter() - start:.2f}s"
    )

    assert (
        len(connectome.neuron_ids)
        == 139144
    )

    print(
        "Population check: PASS"
    )

    summary = []

    for experiment in EXPERIMENTS:

        result = run_regime(
            connectome,
            experiment,
        )

        summary.append(result)

    # ----------------------------------------------------------
    # Final map
    # ----------------------------------------------------------

    print()
    print("=" * 70)
    print("STAGE 4L CRITICAL-GAIN MAP")
    print("=" * 70)

    print()
    print(
        f"{'Regime':<24}"
        f"{'LOW':>12}"
        f"{'HIGH':>12}"
        f"{'WIDTH':>12}"
        f"{'STATUS':>18}"
    )

    print("-" * 80)

    for result in summary:

        if result["status"] == "FOUND":

            print(
                f"{result['name']:<24}"
                f"{result['critical_low']:>12.6f}"
                f"{result['critical_high']:>12.6f}"
                f"{result['width']:>12.6f}"
                f"{result['status']:>18}"
            )

        elif result["status"] == "BELOW_SCAN_RANGE":

            print(
                f"{result['name']:<24}"
                f"{'--':>12}"
                f"{COARSE_GAINS[0]:>12.6f}"
                f"{'--':>12}"
                f"{result['status']:>18}"
            )

        else:

            print(
                f"{result['name']:<24}"
                f"{'--':>12}"
                f"{'--':>12}"
                f"{'--':>12}"
                f"{result['status']:>18}"
            )

    print()
    print("=" * 70)
    print("STAGE 4L INTERPRETATION")
    print("=" * 70)

    found = [
        x for x in summary
        if x["status"] == "FOUND"
    ]

    if found:

        gains = [
            x["critical_high"]
            for x in found
        ]

        print()
        print(
            f"Critical transitions mapped: "
            f"{len(found)}/{len(summary)}"
        )

        print(
            f"Lowest mapped upper bound: "
            f"{min(gains):.6f}"
        )

        print(
            f"Highest mapped upper bound: "
            f"{max(gains):.6f}"
        )

        print()
        print(
            "The critical gain is therefore a property "
            "of the combined network parameters,"
        )

        print(
            "not a universal constant of the FlyWire "
            "connectome."
        )

    print()
    print(
        "IMPORTANT: Critical gains characterize this "
        "numerical model only."
    )

    print()
    print("=" * 70)
    print("STAGE 4L TEST COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()