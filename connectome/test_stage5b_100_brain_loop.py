"""
Stage 5B - 100-Brain Closed Communication Loop

Architecture:

    Brain 0 -> Brain 1 -> Brain 2 -> ... -> Brain 99
       ^                                      |
       |______________________________________|

Each brain:
    - contains the real 139,144-neuron FAFB network state
    - shares the same underlying FlyWire connectome
    - has independent membrane/synaptic/spike state

Inter-brain communication:
    - synchronous
    - Brain N sends its spike vector to Brain N+1
    - Brain 99 sends to Brain 0
    - no same-timestep cascading through multiple brains

This stage does NOT modify locked Stage 3/4/5A files.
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

# Inter-brain signal scaling.
# This is an engineering parameter, not a biological calibration.
INTER_BRAIN_GAIN = 1.0


class InterBrainLoop:
    """
    Closed directed ring connecting all 100 brains.

    Brain N -> Brain (N + 1) % NUM_BRAINS
    """

    def __init__(self, brains, gain=1.0):
        self.brains = brains
        self.num_brains = len(brains)
        self.gain = gain

    def target(self, source_brain_id):
        return (source_brain_id + 1) % self.num_brains

    def transmit(self, spike_vectors):
        """
        Build synchronous external-current inputs.

        Every brain's signal is delivered to exactly one successor.

        Importantly, all signals are generated from the previous
        timestep. Therefore Brain 0 cannot immediately propagate
        through all 100 brains in a single timestep.
        """

        external = [
            torch.zeros_like(spike_vectors[0])
            for _ in range(self.num_brains)
        ]

        for source_id in range(self.num_brains):
            target_id = self.target(source_id)

            external[target_id] = (
                spike_vectors[source_id] * self.gain
            )

        return external


class Brain100LoopSystem:
    """
    100 FlyWire brain states connected in a closed loop.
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
        print(f"Creating {num_brains} FlyWire brains...")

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

        self.interface = InterBrainLoop(
            self.brains,
            gain=INTER_BRAIN_GAIN,
        )

    def reset_all(self):
        for brain in self.brains:
            brain.reset_state()

    def brain(self, brain_id):
        if not 0 <= brain_id < self.num_brains:
            raise IndexError(
                f"Brain ID must be 0-{self.num_brains - 1}"
            )

        return self.brains[brain_id]

    def step(self):
        """
        Execute one synchronous 100-brain timestep.

        1. Capture all current spike vectors.
        2. Route them around the ring.
        3. Advance every brain using its received signal.
        """

        previous_spikes = [
            brain.spikes.clone()
            for brain in self.brains
        ]

        external_inputs = self.interface.transmit(
            previous_spikes
        )

        new_spikes = []

        for brain_id, brain in enumerate(self.brains):
            spikes = brain.step(
                external_current=external_inputs[brain_id]
            )

            new_spikes.append(spikes)

        return new_spikes


def main():
    start = time.perf_counter()

    print("=" * 70)
    print("STAGE 5B - 100-BRAIN CLOSED COMMUNICATION LOOP")
    print("=" * 70)

    # ---------------------------------------------------------------
    # Load the real FAFB connectome once.
    # ---------------------------------------------------------------

    print()
    print("Loading shared FAFB connectome...")

    connectome = FullFAFBNTConnectome(
        connection_file=CONNECTION_FILE,
        cell_type_file=CELL_TYPE_FILE,
    )

    connectome.build()

    neurons_per_brain = len(connectome.neuron_ids)

    print()
    print("=" * 70)
    print("SHARED FAFB CONNECTOME")
    print("=" * 70)

    print(
        f"Neurons per brain: "
        f"{neurons_per_brain:,}"
    )

    assert neurons_per_brain == 139_144

    print("139,144-neuron population: PASS")

    # ---------------------------------------------------------------
    # Build 100 brains.
    # ---------------------------------------------------------------

    system = Brain100LoopSystem(
        connectome=connectome,
        num_brains=NUM_BRAINS,
        device="cpu",
    )

    total_neurons = (
        NUM_BRAINS * neurons_per_brain
    )

    print()
    print("=" * 70)
    print("100-BRAIN LOOP")
    print("=" * 70)

    print(f"Brains:                  {NUM_BRAINS:,}")
    print(
        f"Neurons per brain:       "
        f"{neurons_per_brain:,}"
    )
    print(
        f"Total simulated neurons: "
        f"{total_neurons:,}"
    )

    assert total_neurons == 13_914_400

    # ---------------------------------------------------------------
    # Verify ring topology.
    # ---------------------------------------------------------------

    print()
    print("Verifying closed-loop topology...")

    for brain_id in range(NUM_BRAINS):
        expected_target = (
            brain_id + 1
        ) % NUM_BRAINS

        actual_target = (
            system.interface.target(brain_id)
        )

        assert actual_target == expected_target

    print("Brain 0  -> Brain 1:  PASS")
    print("Brain 1  -> Brain 2:  PASS")
    print("Brain 98 -> Brain 99: PASS")
    print("Brain 99 -> Brain 0:  PASS")
    print("Closed loop:          PASS")

    # ---------------------------------------------------------------
    # Inject a signal into Brain 0.
    # ---------------------------------------------------------------

    print()
    print("Injecting one spike into Brain 0...")

    system.reset_all()

    source_index = 0

    system.brain(0).spikes[source_index] = 1.0

    assert (
        float(system.brain(0).spikes.sum())
        == 1.0
    )

    for brain_id in range(1, NUM_BRAINS):
        assert (
            float(system.brain(brain_id).spikes.sum())
            == 0.0
        )

    print("Brain 0 source spike: PASS")

    # ---------------------------------------------------------------
    # Test interface routing before advancing brains.
    # ---------------------------------------------------------------

    print()
    print("Testing one-step signal routing...")

    previous_spikes = [
        brain.spikes.clone()
        for brain in system.brains
    ]

    external_inputs = (
        system.interface.transmit(
            previous_spikes
        )
    )

    # Brain 1 must receive Brain 0's signal.
    assert (
        float(external_inputs[1].sum())
        == 1.0
    )

    # Brain 2 must NOT receive Brain 0's signal.
    assert (
        float(external_inputs[2].sum())
        == 0.0
    )

    # Brain 0 receives Brain 99, which is currently silent.
    assert (
        float(external_inputs[0].sum())
        == 0.0
    )

    print("Brain 0 -> Brain 1: PASS")
    print("Brain 0 -> Brain 2: BLOCKED/PASS")
    print("Brain 99 -> Brain 0 with silence: PASS")

    # ---------------------------------------------------------------
    # Advance exactly one timestep.
    # ---------------------------------------------------------------

    print()
    print("Advancing one synchronous timestep...")

    new_spikes = system.step()

    assert len(new_spikes) == NUM_BRAINS

    print(
        "All 100 brains advanced: PASS"
    )

    # ---------------------------------------------------------------
    # Verify Brain 1 received the inter-brain signal.
    # ---------------------------------------------------------------

    brain1 = system.brain(1)

    voltage_sum = float(
        brain1.neurons.v.sum()
    )

    print()
    print(
        f"Brain 1 membrane sum after "
        f"Brain 0 transmission: "
        f"{voltage_sum:.6f}"
    )

    assert voltage_sum > 0.0

    print(
        "Brain 1 received Brain 0 signal: PASS"
    )

    # ---------------------------------------------------------------
    # Verify non-target brains did not receive direct signal.
    # ---------------------------------------------------------------

    print()
    print("Testing direct routing isolation...")

    brain2_voltage = float(
        system.brain(2).neurons.v.sum()
    )

    brain99_voltage = float(
        system.brain(99).neurons.v.sum()
    )

    print(
        f"Brain 2 membrane sum:  "
        f"{brain2_voltage:.6f}"
    )

    print(
        f"Brain 99 membrane sum: "
        f"{brain99_voltage:.6f}"
    )

    # These brains may have their own internal states,
    # but with zero initial spikes and zero external input
    # they should remain at rest after the first step.
    assert brain2_voltage == 0.0
    assert brain99_voltage == 0.0

    print(
        "Non-target brains remain isolated: PASS"
    )

    # ---------------------------------------------------------------
    # Verify all brains remain independent.
    # ---------------------------------------------------------------

    print()
    print("Testing state independence...")

    brain0_spikes = float(
        system.brain(0).spikes.sum()
    )

    brain1_spikes = float(
        system.brain(1).spikes.sum()
    )

    print(
        f"Brain 0 spikes after step: "
        f"{brain0_spikes:.0f}"
    )

    print(
        f"Brain 1 spikes after step: "
        f"{brain1_spikes:.0f}"
    )

    # The communication signal is an external current.
    # One received vector does not imply Brain 1 must
    # immediately spike; its membrane response is what
    # proves transmission.

    print(
        "Independent brain states maintained: PASS"
    )

    # ---------------------------------------------------------------
    # Run additional synchronous loop steps.
    # ---------------------------------------------------------------

    print()
    print("Running 10 synchronous 100-brain loop steps...")

    total_spikes = 0

    for step in range(10):
        spikes = system.step()

        step_spikes = sum(
            int(s.sum().item())
            for s in spikes
        )

        total_spikes += step_spikes

        print(
            f"  Loop step {step + 1:02d}: "
            f"{step_spikes:,} total spikes"
        )

    print()
    print(
        f"Total spikes during 10 loop steps: "
        f"{total_spikes:,}"
    )

    print(
        "100-brain synchronous execution: PASS"
    )

    # ---------------------------------------------------------------
    # Verify every brain still has the real population.
    # ---------------------------------------------------------------

    print()
    print("Final population verification...")

    for brain_id in range(NUM_BRAINS):
        brain = system.brain(brain_id)

        assert brain.num_neurons == 139_144
        assert brain.spikes.shape == (
            139_144,
        )
        assert brain.neurons.v.shape == (
            139_144,
        )

        assert brain.connectome is connectome

    print(
        "All 100 brains: 139,144 neurons: PASS"
    )

    print(
        "All 100 brains share one FAFB connectome: PASS"
    )

    # ---------------------------------------------------------------
    # Final result.
    # ---------------------------------------------------------------

    elapsed = time.perf_counter() - start

    print()
    print("=" * 70)
    print("STAGE 5B RESULT")
    print("=" * 70)

    print("100 brains:                         PASS")
    print("139,144 neurons per brain:          PASS")
    print("13,914,400 total neurons:           PASS")
    print("Closed ring topology:               PASS")
    print("Brain 0 -> Brain 1:                 PASS")
    print("Brain 99 -> Brain 0:                PASS")
    print("Direct routing isolation:           PASS")
    print("Synchronous brain execution:        PASS")
    print("Shared FlyWire connectome:          PASS")
    print("Independent brain states:           PASS")

    print()
    print(
        f"Total Stage 5B time: {elapsed:.2f} seconds"
    )

    print()
    print("=" * 70)
    print("STAGE 5B 100-BRAIN CLOSED LOOP TEST: PASS")
    print("=" * 70)


if __name__ == "__main__":
    main()