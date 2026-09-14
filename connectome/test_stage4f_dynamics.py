"""
connectome/test_stage4f_dynamics.py

Stage 4F - FAFB network dynamics characterization.

A single source neuron receives one brief external stimulus.
After that, external input is removed completely.

Measures:
    - source spike
    - first downstream activity
    - peak active population
    - total spikes
    - final active population
    - propagation/persistence
    - synaptic current
    - runtime

No existing Stage 2-4E files are modified.
"""

import time

import torch

from brain.neuron import LIFParams
from brain.synaptic_state import SynapticStateParams
from brain.synaptic_nt_network import (
    FlyWireSynapticNTNetwork,
    SynapticNTNetworkParams,
)
from connectome.full_nt_connectome import FullFAFBNTConnectome


CONNECTION_FILE = "data/flywire_test/connections_princeton.download"
CELL_TYPE_FILE = "data/flywire_test/consolidated_cell_types.download"

STEPS = 200
SOURCE_INDEX = 0
SOURCE_CURRENT = 25.0

GAINS = (
    0.001,
    0.01,
    0.05,
    0.10,
    0.50,
    1.00,
)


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


def make_network(connectome, gain):
    return FlyWireSynapticNTNetwork(
        connectome=connectome,
        neuron_params=make_neuron_params(),
        synaptic_state_params=make_synaptic_params(),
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


def run_single_pulse(connectome, gain):

    network = make_network(
        connectome,
        gain,
    )

    network.reset_state()

    pulse = torch.zeros(
        network.num_neurons,
        dtype=torch.float32,
    )

    pulse[SOURCE_INDEX] = SOURCE_CURRENT

    zero_current = torch.zeros_like(pulse)

    history = []
    synaptic_history = []

    start = time.perf_counter()

    for step in range(STEPS):

        if step == 0:
            external = pulse
        else:
            external = zero_current

        spikes = network.step(
            external_current=external
        )

        history.append(
            spikes.detach().clone()
        )

        synaptic_history.append(
            network.synaptic_current()
            .detach()
            .clone()
        )

    elapsed = time.perf_counter() - start

    history = torch.stack(history)

    synaptic_history = torch.stack(
        synaptic_history
    )

    active_per_step = (
        history > 0
    ).sum(dim=1)

    total_spikes_per_step = history.sum(
        dim=1
    )

    total_spikes = int(
        history.sum().item()
    )

    active_neurons = int(
        torch.count_nonzero(
            history.sum(dim=0)
        ).item()
    )

    peak_active = int(
        active_per_step.max().item()
    )

    peak_step = int(
        torch.argmax(active_per_step).item()
    )

    final_active = int(
        active_per_step[-1].item()
    )

    downstream_mask = (
        history[:, 1:].sum(dim=1) > 0
    )

    downstream_steps = torch.nonzero(
        downstream_mask,
        as_tuple=False,
    )

    if downstream_steps.numel() > 0:
        first_downstream_step = int(
            downstream_steps[0].item()
        )
    else:
        first_downstream_step = None

    active_steps = torch.nonzero(
        active_per_step > 0,
        as_tuple=False,
    )

    if active_steps.numel() > 0:
        last_active_step = int(
            active_steps[-1].item()
        )
    else:
        last_active_step = None

    peak_current = float(
        synaptic_history.max().item()
    )

    source_spikes = int(
        history[:, SOURCE_INDEX].sum().item()
    )

    downstream_spikes = (
        total_spikes - source_spikes
    )

    return {
        "history": history,
        "synaptic_history": synaptic_history,
        "total_spikes": total_spikes,
        "active_neurons": active_neurons,
        "peak_active": peak_active,
        "peak_step": peak_step,
        "final_active": final_active,
        "first_downstream_step": first_downstream_step,
        "last_active_step": last_active_step,
        "peak_current": peak_current,
        "source_spikes": source_spikes,
        "downstream_spikes": downstream_spikes,
        "elapsed": elapsed,
        "active_per_step": active_per_step,
        "total_spikes_per_step": total_spikes_per_step,
    }


def print_step_activity(history):

    active = (
        history > 0
    ).sum(dim=1)

    total = history.sum(dim=1)

    print()
    print("Activity timeline:")

    for step in range(
        min(20, STEPS)
    ):
        print(
            f"  t={step:3d} ms | "
            f"active={int(active[step]):7,d} | "
            f"spikes={int(total[step]):7,d}"
        )

    if STEPS > 20:
        print("  ...")

        for step in range(
            20,
            STEPS,
            10,
        ):
            if active[step] > 0:
                print(
                    f"  t={step:3d} ms | "
                    f"active={int(active[step]):7,d} | "
                    f"spikes={int(total[step]):7,d}"
                )


def main():

    print("=" * 70)
    print("STAGE 4F - FAFB NETWORK DYNAMICS")
    print("=" * 70)

    print()
    print("Stimulus:")
    print(
        f"  Source neuron index: {SOURCE_INDEX}"
    )
    print(
        f"  Pulse current:       {SOURCE_CURRENT}"
    )
    print(
        "  Pulse duration:      1 ms"
    )
    print(
        f"  Simulation:           {STEPS} ms"
    )
    print(
        "  External input after pulse: ZERO"
    )

    print()
    print("Loading full FAFB connectome...")

    start = time.perf_counter()

    connectome = FullFAFBNTConnectome(
        connection_file=CONNECTION_FILE,
        cell_type_file=CELL_TYPE_FILE,
    )

    connectome.build()

    build_time = (
        time.perf_counter() - start
    )

    print()
    print(
        f"Connectome build: {build_time:.3f} s"
    )

    assert (
        len(connectome.neuron_ids)
        == 139144
    )

    print(
        "Population: "
        f"{len(connectome.neuron_ids):,}"
    )

    print("Population check: PASS")

    results = {}

    for gain in GAINS:

        print()
        print("=" * 70)
        print(
            f"SINGLE-PULSE TEST - GAIN {gain}"
        )
        print("=" * 70)

        result = run_single_pulse(
            connectome,
            gain,
        )

        results[gain] = result

        print(
            f"Total spikes:             "
            f"{result['total_spikes']:,}"
        )

        print(
            f"Source spikes:            "
            f"{result['source_spikes']:,}"
        )

        print(
            f"Downstream spikes:        "
            f"{result['downstream_spikes']:,}"
        )

        print(
            f"Active neurons:           "
            f"{result['active_neurons']:,}"
        )

        print(
            f"Peak active neurons:      "
            f"{result['peak_active']:,}"
        )

        print(
            f"Peak activity timestep:   "
            f"{result['peak_step']} ms"
        )

        print(
            f"Final active neurons:     "
            f"{result['final_active']:,}"
        )

        if result["first_downstream_step"] is None:
            print(
                "First downstream spike:   NONE"
            )
        else:
            print(
                "First downstream spike:   "
                f"{result['first_downstream_step']} ms"
            )

        if result["last_active_step"] is None:
            print(
                "Last active timestep:     NONE"
            )
        else:
            print(
                "Last active timestep:     "
                f"{result['last_active_step']} ms"
            )

        print(
            f"Peak synaptic current:    "
            f"{result['peak_current']:.6f}"
        )

        print(
            f"Runtime:                  "
            f"{result['elapsed']:.3f} s"
        )

        print(
            f"Average timestep:         "
            f"{result['elapsed'] / STEPS * 1000:.3f} ms"
        )

        print_step_activity(
            result["history"]
        )

    print()
    print("=" * 70)
    print("STAGE 4F SUMMARY")
    print("=" * 70)

    print(
        f"{'Gain':>8}"
        f"{'Total':>12}"
        f"{'Downstream':>14}"
        f"{'Active':>12}"
        f"{'Peak active':>14}"
        f"{'First down':>14}"
        f"{'Last active':>14}"
    )

    print("-" * 94)

    for gain in GAINS:

        r = results[gain]

        first = (
            str(r["first_downstream_step"])
            if r["first_downstream_step"] is not None
            else "NONE"
        )

        last = (
            str(r["last_active_step"])
            if r["last_active_step"] is not None
            else "NONE"
        )

        print(
            f"{gain:>8.3f}"
            f"{r['total_spikes']:>12,}"
            f"{r['downstream_spikes']:>14,}"
            f"{r['active_neurons']:>12,}"
            f"{r['peak_active']:>14,}"
            f"{first:>14}"
            f"{last:>14}"
        )

    print()
    print("=" * 70)
    print("STAGE 4F VALIDATION")
    print("=" * 70)

    for gain, result in results.items():
        assert result["source_spikes"] >= 1

    print(
        "Source neuron responds to pulse: PASS"
    )

    low = results[0.001]

    assert low["total_spikes"] < 1000

    print(
        "Conservative gain remains bounded: PASS"
    )

    propagation_gains = [
        gain
        for gain, result in results.items()
        if result["downstream_spikes"] > 0
    ]

    if propagation_gains:
        print(
            "Downstream propagation observed at gain(s): "
            + ", ".join(
                f"{g:.3f}"
                for g in propagation_gains
            )
        )
        print(
            "Single-pulse propagation: PASS"
        )
    else:
        print(
            "No downstream propagation observed "
            "within tested gain range."
        )
        print(
            "Single-pulse propagation: NOT OBSERVED"
        )

    for result in results.values():
        assert (
            result["history"].shape
            == (STEPS, 139144)
        )

    print(
        "Full 139,144-neuron history recorded: PASS"
    )

    print()
    print("=" * 70)
    print("STAGE 4F DYNAMICS TEST COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
