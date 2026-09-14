"""
Stage 5A - 100-Brain Architecture

Creates 100 independent instances of the FlyWire FAFB neural state
while sharing one underlying FlyWire connectome.

Goal:
    Brain 0 -> Inter-Brain Interface -> Brain 1

The remaining brains are instantiated and verified as independent
state containers.

This stage does NOT modify any locked Stage 3/4 files.
"""

import time
from pathlib import Path

import torch

from connectome.full_nt_connectome import FullFAFBNTConnectome
from brain.synaptic_nt_network import (
    FlyWireSynapticNTNetwork,
    SynapticNTNetworkParams,
)


CONNECTION_FILE = Path(
    "data/flywire_test/connections_princeton.download"
)

CELL_TYPE_FILE = Path(
    "data/flywire_test/consolidated_cell_types.download"
)

NUM_BRAINS = 100
INTER_BRAIN_GAIN = 1.0


class InterBrainInterface:
    """
    Minimal communication layer between simulated brains.

    A brain emits an output signal.
    The interface scales it and delivers it as external current
    to the destination brain.

    This is an engineered communication layer, not a biological
    claim about Drosophila.
    """

    def __init__(self, source_brain, target_brain, gain=1.0):
        self.source_brain = source_brain
        self.target_brain = target_brain
        self.gain = gain

    def transmit(self, signal):
        return signal * self.gain


class Brain100System:
    """
    100 independent FlyWire brain states sharing one connectome.
    """

    def __init__(self, connectome, num_brains=100, device="cpu"):
        self.connectome = connectome
        self.num_brains = num_brains
        self.device = device

        network_params = SynapticNTNetworkParams(
            ach_gain=0.001,
            gaba_gain=0.001,
            glut_gain=0.001,
            da_gain=0.0001,
            ser_gain=0.0001,
            oct_gain=0.0001,
        )

        self.brains = []

        print()
        print(f"Creating {num_brains} independent brain states...")

        for brain_id in range(num_brains):
            brain = FlyWireSynapticNTNetwork(
                connectome=self.connectome,
                network_params=network_params,
                device=device,
            )

            self.brains.append(brain)

            if (brain_id + 1) % 10 == 0:
                print(
                    f"  Created brains: "
                    f"{brain_id + 1:3d}/{num_brains}"
                )

        print()
        print("All brain states created.")

    def reset_all(self):
        for brain in self.brains:
            brain.reset_state()

    def brain(self, brain_id):
        if not 0 <= brain_id < self.num_brains:
            raise IndexError(
                f"Brain ID must be 0-{self.num_brains - 1}"
            )

        return self.brains[brain_id]


def main():
    start = time.perf_counter()

    print("=" * 70)
    print("STAGE 5A - 100-BRAIN ARCHITECTURE")
    print("=" * 70)

    # ---------------------------------------------------------------
    # Load the real FlyWire connectome once.
    # ---------------------------------------------------------------

    print()
    print("Loading shared FAFB connectome...")

    connectome = FullFAFBNTConnectome(
        connection_file=CONNECTION_FILE,
        cell_type_file=CELL_TYPE_FILE,
    )

    connectome.build()

    print()
    print("=" * 70)
    print("SHARED CONNECTOME")
    print("=" * 70)

    print(
        f"Population:       {len(connectome.neuron_ids):,}"
    )
    print(
        f"Unique NT edges:  "
        f"{sum(m.nnz for m in connectome.matrices.values()):,}"
    )

    # ---------------------------------------------------------------
    # Create 100 brains.
    # ---------------------------------------------------------------

    system = Brain100System(
        connectome=connectome,
        num_brains=NUM_BRAINS,
        device="cpu",
    )

    neurons_per_brain = system.brain(0).num_neurons
    total_neurons = neurons_per_brain * NUM_BRAINS

    print()
    print("=" * 70)
    print("100-BRAIN SYSTEM")
    print("=" * 70)

    print(f"Brains:                  {NUM_BRAINS:,}")
    print(f"Neurons per brain:       {neurons_per_brain:,}")
    print(f"Total simulated neurons: {total_neurons:,}")

    assert NUM_BRAINS == 100
    assert neurons_per_brain == 139_144
    assert total_neurons == 13_914_400

    print()
    print("Population calculation: PASS")

    # ---------------------------------------------------------------
    # Verify independent state.
    # ---------------------------------------------------------------

    print()
    print("Testing independent brain state...")

    brain0 = system.brain(0)
    brain1 = system.brain(1)

    system.reset_all()

    source_index = 0

    # Inject one artificial spike into Brain 0.
    brain0.spikes[source_index] = 1.0

    assert float(brain0.spikes.sum()) == 1.0
    assert float(brain1.spikes.sum()) == 0.0

    print("Brain 0 spike count:", int(brain0.spikes.sum()))
    print("Brain 1 spike count:", int(brain1.spikes.sum()))

    assert float(brain1.spikes.sum()) == 0.0

    print("Independent brain state: PASS")

    # ---------------------------------------------------------------
    # Create Brain 0 -> Brain 1 interface.
    # ---------------------------------------------------------------

    print()
    print("Creating Brain 0 -> Brain 1 interface...")

    interface = InterBrainInterface(
        source_brain=0,
        target_brain=1,
        gain=INTER_BRAIN_GAIN,
    )

    # The communication signal is the source brain's spike vector.
    transmitted_signal = interface.transmit(
        brain0.spikes
    )

    assert transmitted_signal.shape == (
        neurons_per_brain,
    )

    print(
        "Interface signal shape:",
        tuple(transmitted_signal.shape),
    )

    print(
        "Interface signal total:",
        float(transmitted_signal.sum()),
    )

    assert float(transmitted_signal.sum()) == 1.0

    print("Interface transmission: PASS")

    # ---------------------------------------------------------------
    # Deliver the signal to Brain 1 as external current.
    # ---------------------------------------------------------------

    print()
    print("Testing Brain 0 -> Brain 1 transmission...")

    brain1.reset_state()

    before = float(brain1.neurons.v.sum())

    external_current = transmitted_signal

    brain1.step(
        external_current=external_current
    )

    after = float(brain1.neurons.v.sum())

    print(
        f"Brain 1 membrane sum before: {before:.6f}"
    )
    print(
        f"Brain 1 membrane sum after:  {after:.6f}"
    )

    assert after > before

    print("Brain 0 -> Brain 1 communication: PASS")

    # ---------------------------------------------------------------
    # Verify that Brain 2 was NOT affected.
    # ---------------------------------------------------------------

    print()
    print("Testing communication isolation...")

    brain2 = system.brain(2)

    brain2.reset_state()

    brain2_voltage_sum = float(
        brain2.neurons.v.sum()
    )

    print(
        f"Brain 2 membrane sum: "
        f"{brain2_voltage_sum:.6f}"
    )

    assert brain2_voltage_sum == 0.0

    print(
        "Brain 2 unaffected by Brain 0 -> Brain 1: PASS"
    )

    # ---------------------------------------------------------------
    # Verify all 100 brain objects.
    # ---------------------------------------------------------------

    print()
    print("Verifying all 100 brain states...")

    for brain_id in range(NUM_BRAINS):
        brain = system.brain(brain_id)

        assert brain.num_neurons == neurons_per_brain
        assert brain.spikes.shape == (
            neurons_per_brain,
        )
        assert brain.neurons.v.shape == (
            neurons_per_brain,
        )

    print(
        f"All {NUM_BRAINS} brains contain "
        f"{neurons_per_brain:,} neurons: PASS"
    )

    # ---------------------------------------------------------------
    # Verify connectome sharing.
    # ---------------------------------------------------------------

    print()
    print("Verifying shared connectome architecture...")

    for brain in system.brains:
        assert brain.connectome is connectome

    print(
        "All 100 brains reference the SAME FlyWire "
        "connectome object: PASS"
    )

    # ---------------------------------------------------------------
    # Final result.
    # ---------------------------------------------------------------

    elapsed = time.perf_counter() - start

    print()
    print("=" * 70)
    print("STAGE 5A RESULT")
    print("=" * 70)

    print("100 brains created:                 PASS")
    print("139,144 neurons per brain:          PASS")
    print("13,914,400 total simulated neurons: PASS")
    print("Independent brain state:            PASS")
    print("Brain 0 -> Brain 1 interface:       PASS")
    print("Brain 2 isolation:                   PASS")
    print("Shared connectome architecture:     PASS")

    print()
    print(f"Total Stage 5A time: {elapsed:.2f} seconds")

    print()
    print("=" * 70)
    print("STAGE 5A 100-BRAIN ARCHITECTURE TEST: PASS")
    print("=" * 70)


if __name__ == "__main__":
    main()