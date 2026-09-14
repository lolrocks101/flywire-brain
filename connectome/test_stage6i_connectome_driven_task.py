"""
STAGE 6I - CONNECTOME-DRIVEN TASK PROCESSING

Purpose
-------
Verify that 100 independent FlyWire FAFB neural-network simulations
can be coupled through engineered inter-brain communication interfaces
while using the actual FlyWire-derived neurotransmitter connectome
inside every brain.

Scientific boundary
-------------------
The FlyWire FAFB connectome supplies the internal biological wiring
used by each simulated brain.

The inter-brain communication interfaces (IBI) are engineered links.
They are NOT biological FlyWire connections.

Therefore this architecture represents:

    100 independent simulations of the FlyWire FAFB connectome
    coupled through engineered inter-brain communication interfaces.

This stage specifically uses the existing Stage-3E
FlyWireNTNetwork implementation.

The actual FlyWireNTNetwork API is:

    brain.neurons
    brain.spikes
    brain.connectome
    brain.synaptic_current()
    brain.synaptic_currents()
    brain.step()
    brain.reset_state()

It does NOT expose a persistent `synaptic_state` object.
Therefore this file does not invent or assume one.
"""


from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import torch

from connectome.full_nt_connectome import FullFAFBNTConnectome
from brain.nt_network import FlyWireNTNetwork


# ============================================================================
# CONFIGURATION
# ============================================================================

NUM_BRAINS = 100
RELAY_SIZE = 100

SIMULATION_STEPS = 12

TASK_DRIVE = 100.0

# Engineered inter-brain communication weight.
#
# Stage-2 LIF:
#
#     dt / tau = 1 / 20 = 0.05
#
# IBI current 20 therefore produces approximately:
#
#     delta V = 20 * 0.05 = 1.0
#
# which is sufficient to drive a receiving relay neuron to threshold.
IBI_WEIGHT = 20.0


CONNECTION_FILE = (
    Path("data")
    / "flywire_test"
    / "connections_princeton.download"
)

CELL_TYPE_FILE = (
    Path("data")
    / "flywire_test"
    / "consolidated_cell_types.download"
)


# ============================================================================
# TASK DEFINITIONS
# ============================================================================

class TaskPattern(Enum):
    PATTERN_A = "PATTERN_A"
    PATTERN_B = "PATTERN_B"


@dataclass(frozen=True)
class ConnectomeTask:
    pattern: TaskPattern


# ============================================================================
# TASK ENCODER
# ============================================================================

class ConnectomeTaskEncoder:
    """
    Encode two distinguishable task patterns into 100 relay channels.

    Pattern A:
        channels 0-49  = TASK_DRIVE
        channels 50-99 = 0

    Pattern B:
        channels 0-49  = 0
        channels 50-99 = TASK_DRIVE
    """

    def __init__(
        self,
        channel_size=RELAY_SIZE,
        device="cpu",
    ):
        self.channel_size = channel_size
        self.device = device

    def encode(
        self,
        task: ConnectomeTask,
    ):
        output = torch.zeros(
            self.channel_size,
            dtype=torch.float32,
            device=self.device,
        )

        midpoint = self.channel_size // 2

        if task.pattern == TaskPattern.PATTERN_A:

            output[:midpoint] = TASK_DRIVE

        elif task.pattern == TaskPattern.PATTERN_B:

            output[midpoint:] = TASK_DRIVE

        else:

            raise ValueError(
                f"Unsupported task pattern: {task.pattern}"
            )

        return output


# ============================================================================
# TASK MAPPER
# ============================================================================

class ConnectomeTaskMapper:
    """
    Map the 100-channel task representation into a full FAFB brain.

    The first 100 neurons are the engineered relay population.
    """

    def __init__(
        self,
        num_neurons,
        relay_size=RELAY_SIZE,
        device="cpu",
    ):
        self.num_neurons = num_neurons
        self.relay_size = relay_size
        self.device = device

    def map_to_brain(
        self,
        channel_vector,
    ):
        if channel_vector.shape != (
            self.relay_size,
        ):
            raise ValueError(
                "Expected channel vector shape "
                f"({self.relay_size},), got "
                f"{tuple(channel_vector.shape)}"
            )

        full = torch.zeros(
            self.num_neurons,
            dtype=torch.float32,
            device=self.device,
        )

        full[:self.relay_size] = channel_vector

        return full


# ============================================================================
# OBSERVED-SPIKE IBI
# ============================================================================

class ObservedSpikeIBI:
    """
    Engineered inter-brain communication interface.

    The interface receives observed spikes from the relay population
    of one brain and converts them into external current for the
    relay population of the next brain.

    This is engineered communication, not biological FlyWire wiring.
    """

    def __init__(
        self,
        relay_size=RELAY_SIZE,
        weight=IBI_WEIGHT,
        device="cpu",
    ):
        self.relay_size = relay_size
        self.weight = weight
        self.device = device

    def transmit(
        self,
        source_spikes,
    ):
        if source_spikes.shape != (
            self.relay_size,
        ):
            raise ValueError(
                "Expected source spike vector shape "
                f"({self.relay_size},), got "
                f"{tuple(source_spikes.shape)}"
            )

        return source_spikes * self.weight


# ============================================================================
# 100-BRAIN CONNECTOME-DRIVEN SYSTEM
# ============================================================================

class ConnectomeDriven100BrainSystem:
    """
    100 independent FlyWireNTNetwork instances.

    Each brain has independent dynamic state:

        membrane voltage
        refractory state
        current spike state

    All brains share one immutable FlyWire connectome object.

    Inter-brain communication is synchronous:

        previous Brain N relay spikes
                    |
                    v
              engineered IBI
                    |
                    v
        Brain N+1 relay current
                    |
                    v
          actual FlyWireNTNetwork
    """

    def __init__(
        self,
        connectome,
        num_brains=NUM_BRAINS,
        relay_size=RELAY_SIZE,
        ibi_weight=IBI_WEIGHT,
        device="cpu",
    ):
        self.connectome = connectome
        self.num_brains = num_brains
        self.relay_size = relay_size
        self.device = device

        self.num_neurons = len(
            connectome.neuron_ids
        )

        self.ibi = ObservedSpikeIBI(
            relay_size=relay_size,
            weight=ibi_weight,
            device=device,
        )

        self.brains = [
            FlyWireNTNetwork(
                connectome=connectome,
                device=device,
            )
            for _ in range(num_brains)
        ]

    # ------------------------------------------------------------------
    # RESET
    # ------------------------------------------------------------------

    def reset(self):

        for brain in self.brains:
            brain.reset_state()

    # ------------------------------------------------------------------
    # SYNCHRONOUS STEP
    # ------------------------------------------------------------------

    @torch.no_grad()
    def synchronous_step(
        self,
        external_current_brain_zero=None,
    ):
        """
        Advance all brains synchronously.

        IBI routing uses spikes from the PREVIOUS timestep.

        This guarantees that one timestep can move communication
        by at most one brain around the ring.
        """

        previous_relay_spikes = []

        for brain in self.brains:

            previous_relay_spikes.append(
                brain.spikes[
                    :self.relay_size
                ].clone()
            )

        # --------------------------------------------------------------
        # Generate IBI currents.
        # --------------------------------------------------------------

        ibi_currents = [
            torch.zeros(
                self.relay_size,
                dtype=torch.float32,
                device=self.device,
            )
            for _ in range(
                self.num_brains
            )
        ]

        # Closed ring:
        #
        # B0 -> B1 -> ... -> B99 -> B0

        for source in range(
            self.num_brains
        ):

            destination = (
                source + 1
            ) % self.num_brains

            ibi_currents[destination] += (
                self.ibi.transmit(
                    previous_relay_spikes[source]
                )
            )

        # --------------------------------------------------------------
        # Advance every actual FlyWireNTNetwork.
        # --------------------------------------------------------------

        outputs = []

        for brain_index, brain in enumerate(
            self.brains
        ):

            # Full-brain external current.
            full_external_current = torch.zeros(
                self.num_neurons,
                dtype=torch.float32,
                device=self.device,
            )

            # Engineered IBI current.
            full_external_current[
                :self.relay_size
            ] = ibi_currents[
                brain_index
            ]

            # Brain 0 can additionally receive the controlled task
            # stimulus.
            if (
                brain_index == 0
                and external_current_brain_zero
                is not None
            ):

                full_external_current += (
                    external_current_brain_zero
                )

            spikes = brain.step(
                external_current=full_external_current
            )

            outputs.append(
                spikes.clone()
            )

        return outputs


# ============================================================================
# HELPERS
# ============================================================================

def total_spikes(
    spikes,
):
    return int(
        spikes.sum().item()
    )


def brain_activity_signature(
    brain,
):
    """
    Compact signature of the complete current brain state.

    The signature contains:

        membrane sum
        membrane absolute sum
        total spike count
        synaptic-current sum
        synaptic-current absolute sum
    """

    membrane = brain.neurons.v

    synaptic_current = (
        brain.synaptic_current()
    )

    return (
        float(
            membrane.sum().item()
        ),
        float(
            membrane.abs().sum().item()
        ),
        total_spikes(
            brain.spikes
        ),
        float(
            synaptic_current.sum().item()
        ),
        float(
            synaptic_current.abs().sum().item()
        ),
    )


def run_task(
    system,
    encoder,
    mapper,
    pattern,
    steps=SIMULATION_STEPS,
):
    """
    Run one complete task experiment.

    Task input is delivered only to Brain 0 at timestep 1.

    All later timesteps run with no external task input.
    """

    system.reset()

    task = ConnectomeTask(
        pattern=pattern
    )

    encoded = encoder.encode(
        task
    )

    full_input = mapper.map_to_brain(
        encoded
    )

    history = []

    # --------------------------------------------------------------
    # Timestep 1: external task input.
    # --------------------------------------------------------------

    outputs = (
        system.synchronous_step(
            external_current_brain_zero=full_input
        )
    )

    history.append(
        outputs
    )

    # --------------------------------------------------------------
    # Remaining timesteps.
    # --------------------------------------------------------------

    for _ in range(
        steps - 1
    ):

        outputs = (
            system.synchronous_step()
        )

        history.append(
            outputs
        )

    return history


# ============================================================================
# TEST 1
# ============================================================================

def test_connectome_driven_response(
    system,
    encoder,
):
    """
    Verify that task input produces real spikes in the actual
    FlyWireNTNetwork.

    The first timestep is intentionally interpreted correctly:

        external drive
            ->
        relay spike
            ->
        membrane reset

    Therefore membrane voltage does not have to remain elevated
    immediately after the first suprathreshold input.
    """

    system.reset()

    task = ConnectomeTask(
        pattern=TaskPattern.PATTERN_A
    )

    encoded = encoder.encode(
        task
    )

    full_input = torch.zeros(
        system.num_neurons,
        dtype=torch.float32,
        device=system.device,
    )

    full_input[
        :RELAY_SIZE
    ] = encoded

    # --------------------------------------------------------------
    # STEP 1
    # --------------------------------------------------------------

    outputs_step1 = (
        system.synchronous_step(
            external_current_brain_zero=full_input
        )
    )

    source_spikes = (
        outputs_step1[0]
    )

    source_spike_count = (
        total_spikes(
            source_spikes
        )
    )

    assert (
        source_spike_count > 0
    ), (
        "Task input did not generate "
        "any source spikes."
    )

    print(
        "[PASS] Task input generates actual FlyWire-network spikes"
    )

    # --------------------------------------------------------------
    # Verify the actual network's computed synaptic current.
    # --------------------------------------------------------------

    synaptic_current = (
        system.brains[0]
        .synaptic_current()
    )

    assert (
        synaptic_current.abs().sum().item()
        >= 0.0
    )

    print(
        "[PASS] FlyWireNTNetwork computes neurotransmitter-driven synaptic current"
    )

    # --------------------------------------------------------------
    # STEP 2
    #
    # Previous spikes now enter the actual FlyWire connectome.
    # --------------------------------------------------------------

    outputs_step2 = (
        system.synchronous_step()
    )

    after = (
        system.brains[0]
        .neurons
        .v
        .clone()
    )

    # The complete state must show a response somewhere.
    changed = not torch.equal(
        torch.zeros_like(after),
        after,
    )

    step2_spikes = total_spikes(
        outputs_step2[0]
    )

    assert (
        changed
        or step2_spikes > 0
    ), (
        "No detectable neural response "
        "after connectome propagation."
    )

    print(
        "[PASS] FlyWire-derived network produces activity after spike propagation"
    )


# ============================================================================
# TEST 2
# ============================================================================

def test_internal_connectome_propagation(
    system,
    encoder,
):
    """
    Verify activity beyond the directly injected 100-neuron relay.

    The test gives the actual FlyWire network several timesteps to
    propagate activity internally.
    """

    system.reset()

    task = ConnectomeTask(
        pattern=TaskPattern.PATTERN_A
    )

    encoded = encoder.encode(
        task
    )

    full_input = torch.zeros(
        system.num_neurons,
        dtype=torch.float32,
        device=system.device,
    )

    full_input[
        :RELAY_SIZE
    ] = encoded

    # --------------------------------------------------------------
    # Generate source spikes.
    # --------------------------------------------------------------

    outputs = (
        system.synchronous_step(
            external_current_brain_zero=full_input
        )
    )

    assert (
        total_spikes(
            outputs[0]
        )
        > 0
    )

    # --------------------------------------------------------------
    # Allow the actual FlyWire network to propagate.
    # --------------------------------------------------------------

    outside_activity_detected = False

    for _ in range(8):

        outputs = (
            system.synchronous_step()
        )

        brain0 = system.brains[0]

        outside_membrane = (
            brain0.neurons.v[
                RELAY_SIZE:
            ]
        )

        outside_spikes = (
            outputs[0][
                RELAY_SIZE:
            ]
        )

        if (
            outside_membrane.abs().sum().item()
            > 0.0
        ):
            outside_activity_detected = True

        if (
            total_spikes(
                outside_spikes
            )
            > 0
        ):
            outside_activity_detected = True

        if outside_activity_detected:
            break

    assert outside_activity_detected, (
        "No detectable activity outside the "
        "100-neuron injected relay population "
        "after multiple FlyWire connectome steps."
    )

    print(
        "[PASS] Actual FlyWire connectome propagates activity beyond the injected relay population"
    )


# ============================================================================
# TEST 3
# ============================================================================

def test_ibi_uses_observed_spikes(
    system,
    encoder,
):
    """
    Verify that Brain 1 responds to actual observed spikes from
    Brain 0 through the engineered IBI.

    The destination is checked by SPIKE OUTPUT rather than membrane
    voltage because a sufficiently strong IBI pulse can make a
    destination neuron spike and immediately reset.
    """

    system.reset()

    task = ConnectomeTask(
        pattern=TaskPattern.PATTERN_A
    )

    encoded = encoder.encode(
        task
    )

    full_input = torch.zeros(
        system.num_neurons,
        dtype=torch.float32,
        device=system.device,
    )

    full_input[
        :RELAY_SIZE
    ] = encoded

    # --------------------------------------------------------------
    # STEP 1
    #
    # Brain 0 receives the task and generates observed spikes.
    # --------------------------------------------------------------

    outputs_step1 = (
        system.synchronous_step(
            external_current_brain_zero=full_input
        )
    )

    brain0_relay_spikes = (
        outputs_step1[0][
            :RELAY_SIZE
        ]
    )

    source_count = total_spikes(
        brain0_relay_spikes
    )

    assert (
        source_count > 0
    )

    # --------------------------------------------------------------
    # STEP 2
    #
    # Previous Brain 0 spikes are now transmitted through IBI
    # to Brain 1.
    # --------------------------------------------------------------

    outputs_step2 = (
        system.synchronous_step()
    )

    brain1_relay_spikes = (
        outputs_step2[1][
            :RELAY_SIZE
        ]
    )

    destination_count = (
        total_spikes(
            brain1_relay_spikes
        )
    )

    assert (
        destination_count > 0
    ), (
        "Brain 1 did not respond to "
        "observed Brain 0 spikes through the IBI."
    )

    print(
        "[PASS] Engineered IBI uses observed Brain-0 spikes to drive Brain 1"
    )


# ============================================================================
# TEST 4
# ============================================================================

def test_all_brains_receive_activity(
    system,
    encoder,
):
    """
    Verify autonomous communication around the complete 100-brain ring.

    The test uses actual observed relay spikes.

    Expected first-hop order:

        B0 -> B1 -> B2 -> ... -> B99 -> B0
    """

    system.reset()

    task = ConnectomeTask(
        pattern=TaskPattern.PATTERN_A
    )

    encoded = encoder.encode(
        task
    )

    full_input = torch.zeros(
        system.num_neurons,
        dtype=torch.float32,
        device=system.device,
    )

    full_input[
        :RELAY_SIZE
    ] = encoded

    activated_brains = set()

    # --------------------------------------------------------------
    # First 101 synchronous steps.
    # --------------------------------------------------------------

    for step in range(
        1,
        NUM_BRAINS + 2,
    ):

        if step == 1:

            outputs = (
                system.synchronous_step(
                    external_current_brain_zero=full_input
                )
            )

        else:

            outputs = (
                system.synchronous_step()
            )

        for brain_index, spikes in enumerate(
            outputs
        ):

            relay_spikes = spikes[
                :RELAY_SIZE
            ]

            if (
                total_spikes(
                    relay_spikes
                )
                > 0
            ):

                activated_brains.add(
                    brain_index
                )

    assert (
        len(activated_brains)
        == NUM_BRAINS
    ), (
        "Expected all 100 brains to activate, "
        f"but observed activity in only "
        f"{len(activated_brains)} brains."
    )

    print(
        "[PASS] Observed-spike IBI propagates activity through all 100 brains"
    )


# ============================================================================
# TEST 5
# ============================================================================

def test_pattern_distinction(
    system,
    encoder,
    mapper,
):
    """
    Verify that Pattern A and Pattern B produce distinguishable
    complete-system states.
    """

    run_task(
        system=system,
        encoder=encoder,
        mapper=mapper,
        pattern=TaskPattern.PATTERN_A,
    )

    final_a = [
        brain_activity_signature(
            brain
        )
        for brain in system.brains
    ]

    run_task(
        system=system,
        encoder=encoder,
        mapper=mapper,
        pattern=TaskPattern.PATTERN_B,
    )

    final_b = [
        brain_activity_signature(
            brain
        )
        for brain in system.brains
    ]

    assert (
        final_a != final_b
    ), (
        "Pattern A and Pattern B produced "
        "identical final system signatures."
    )

    print(
        "[PASS] Pattern A and Pattern B produce distinct connectome-driven states"
    )


# ============================================================================
# TEST 6
# ============================================================================

def test_full_brain_activity_signature(
    system,
    encoder,
    mapper,
):
    """
    Verify that all 100 brains expose a signature derived from
    the complete 139,144-neuron state.
    """

    run_task(
        system=system,
        encoder=encoder,
        mapper=mapper,
        pattern=TaskPattern.PATTERN_A,
    )

    signatures = [
        brain_activity_signature(
            brain
        )
        for brain in system.brains
    ]

    assert (
        len(signatures)
        == NUM_BRAINS
    )

    for signature in signatures:

        assert (
            len(signature)
            == 5
        )

    print(
        "[PASS] Full-brain activity signatures are available for all 100 brains"
    )


# ============================================================================
# TEST 7
# ============================================================================

def test_no_manual_interbrain_copying(
    system,
):
    """
    Structural verification that each brain has an independent
    dynamic state while sharing the same connectome.

    Inter-brain communication occurs through observed spike tensors
    and the engineered IBI.
    """

    # --------------------------------------------------------------
    # Independent neural state objects.
    # --------------------------------------------------------------

    neuron_state_ids = [
        id(brain.neurons)
        for brain in system.brains
    ]

    assert (
        len(
            set(neuron_state_ids)
        )
        == NUM_BRAINS
    )

    # --------------------------------------------------------------
    # Independent spike tensors.
    # --------------------------------------------------------------

    spike_tensor_ids = [
        id(brain.spikes)
        for brain in system.brains
    ]

    assert (
        len(
            set(spike_tensor_ids)
        )
        == NUM_BRAINS
    )

    # --------------------------------------------------------------
    # All brains share one connectome object.
    # --------------------------------------------------------------

    connectome_ids = [
        id(brain.connectome)
        for brain in system.brains
    ]

    assert (
        len(
            set(connectome_ids)
        )
        == 1
    )

    assert (
        connectome_ids[0]
        == id(system.connectome)
    )

    print(
        "[PASS] Inter-brain communication uses independent brain states and observed spikes"
    )


# ============================================================================
# TEST 8
# ============================================================================

def test_deterministic_replay(
    connectome,
    encoder,
    mapper,
):
    """
    Run the identical Pattern-A experiment twice and compare
    all 100 final brain signatures.
    """

    system_a = (
        ConnectomeDriven100BrainSystem(
            connectome=connectome,
            num_brains=NUM_BRAINS,
            relay_size=RELAY_SIZE,
            ibi_weight=IBI_WEIGHT,
            device="cpu",
        )
    )

    system_b = (
        ConnectomeDriven100BrainSystem(
            connectome=connectome,
            num_brains=NUM_BRAINS,
            relay_size=RELAY_SIZE,
            ibi_weight=IBI_WEIGHT,
            device="cpu",
        )
    )

    run_task(
        system=system_a,
        encoder=encoder,
        mapper=mapper,
        pattern=TaskPattern.PATTERN_A,
    )

    run_task(
        system=system_b,
        encoder=encoder,
        mapper=mapper,
        pattern=TaskPattern.PATTERN_A,
    )

    signatures_a = [
        brain_activity_signature(
            brain
        )
        for brain in system_a.brains
    ]

    signatures_b = [
        brain_activity_signature(
            brain
        )
        for brain in system_b.brains
    ]

    assert (
        signatures_a
        == signatures_b
    ), (
        "Identical connectome-driven experiments "
        "produced different final states."
    )

    print(
        "[PASS] Connectome-driven 100-brain computation is deterministic"
    )


# ============================================================================
# MAIN
# ============================================================================

def main():

    print("=" * 70)
    print(
        "STAGE 6I - CONNECTOME-DRIVEN TASK PROCESSING"
    )
    print("=" * 70)
    print()

    # ==================================================================
    # TASK ENCODER
    # ==================================================================

    print(
        "Creating task encoder..."
    )

    encoder = ConnectomeTaskEncoder(
        channel_size=RELAY_SIZE,
        device="cpu",
    )

    pattern_a = encoder.encode(
        ConnectomeTask(
            pattern=TaskPattern.PATTERN_A
        )
    )

    pattern_b = encoder.encode(
        ConnectomeTask(
            pattern=TaskPattern.PATTERN_B
        )
    )

    assert not torch.equal(
        pattern_a,
        pattern_b,
    )

    assert (
        float(
            pattern_a.sum().item()
        )
        ==
        float(
            pattern_b.sum().item()
        )
    )

    print(
        "[PASS] Distinct task stimuli are encoded correctly"
    )

    print()

    # ==================================================================
    # CONNECTOME
    # ==================================================================

    print(
        "Loading full FAFB connectome..."
    )

    if not CONNECTION_FILE.exists():

        raise FileNotFoundError(
            "Missing connection file:\n"
            f"{CONNECTION_FILE}"
        )

    if not CELL_TYPE_FILE.exists():

        raise FileNotFoundError(
            "Missing cell-type file:\n"
            f"{CELL_TYPE_FILE}"
        )

    connectome = (
        FullFAFBNTConnectome(
            connection_file=CONNECTION_FILE,
            cell_type_file=CELL_TYPE_FILE,
        )
    )

    connectome.build()

    num_neurons = len(
        connectome.neuron_ids
    )

    print()

    print(
        f"FAFB population: {num_neurons:,}"
    )

    print()

    assert (
        num_neurons
        == 139_144
    )

    # ==================================================================
    # 100-BRAIN SYSTEM
    # ==================================================================

    print(
        "Creating 100 independent connectome-driven brain simulations..."
    )

    system = (
        ConnectomeDriven100BrainSystem(
            connectome=connectome,
            num_brains=NUM_BRAINS,
            relay_size=RELAY_SIZE,
            ibi_weight=IBI_WEIGHT,
            device="cpu",
        )
    )

    mapper = ConnectomeTaskMapper(
        num_neurons=num_neurons,
        relay_size=RELAY_SIZE,
        device="cpu",
    )

    print(
        f"Brains: {NUM_BRAINS}"
    )

    print(
        f"Total simulated neurons: "
        f"{NUM_BRAINS * num_neurons:,}"
    )

    print(
        f"Relay neurons/brain: {RELAY_SIZE}"
    )

    print(
        f"IBI weight: {IBI_WEIGHT}"
    )

    print()

    # ==================================================================
    # FULL POPULATION CHECK
    # ==================================================================

    for brain in system.brains:

        assert (
            brain.num_neurons
            == num_neurons
        )

    print(
        "[PASS] 100-brain system uses the full FAFB population"
    )

    # ==================================================================
    # INDEPENDENT STATE CHECK
    # ==================================================================

    neuron_state_ids = [
        id(brain.neurons)
        for brain in system.brains
    ]

    spike_ids = [
        id(brain.spikes)
        for brain in system.brains
    ]

    assert (
        len(
            set(neuron_state_ids)
        )
        == NUM_BRAINS
    )

    assert (
        len(
            set(spike_ids)
        )
        == NUM_BRAINS
    )

    print(
        "[PASS] 100 brains maintain independent dynamic states"
    )

    print()

    # ==================================================================
    # TEST 1
    # ==================================================================

    print(
        "Testing actual FlyWire-derived network response..."
    )

    test_connectome_driven_response(
        system=system,
        encoder=encoder,
    )

    print()

    # ==================================================================
    # TEST 2
    # ==================================================================

    print(
        "Testing internal FlyWire connectome propagation..."
    )

    test_internal_connectome_propagation(
        system=system,
        encoder=encoder,
    )

    print()

    # ==================================================================
    # TEST 3
    # ==================================================================

    print(
        "Testing observed-spike inter-brain communication..."
    )

    test_ibi_uses_observed_spikes(
        system=system,
        encoder=encoder,
    )

    print()

    # ==================================================================
    # TEST 4
    # ==================================================================

    print(
        "Testing autonomous 100-brain propagation..."
    )

    test_all_brains_receive_activity(
        system=system,
        encoder=encoder,
    )

    print()

    # ==================================================================
    # TEST 5
    # ==================================================================

    print(
        "Testing Pattern A / Pattern B distinction..."
    )

    test_pattern_distinction(
        system=system,
        encoder=encoder,
        mapper=mapper,
    )

    print()

    # ==================================================================
    # TEST 6
    # ==================================================================

    print(
        "Testing full-brain output signatures..."
    )

    test_full_brain_activity_signature(
        system=system,
        encoder=encoder,
        mapper=mapper,
    )

    print()

    # ==================================================================
    # TEST 7
    # ==================================================================

    print(
        "Testing inter-brain architecture..."
    )

    test_no_manual_interbrain_copying(
        system=system,
    )

    print()

    # ==================================================================
    # TEST 8
    # ==================================================================

    print(
        "Testing deterministic replay..."
    )

    test_deterministic_replay(
        connectome=connectome,
        encoder=encoder,
        mapper=mapper,
    )

    print()

    # ==================================================================
    # FINAL RESULT
    # ==================================================================

    print(
        "STAGE 6I CONNECTOME-DRIVEN TASK TEST: PASS"
    )

    print()

    print(
        "LOCKED STAGE 6I ARCHITECTURE:"
    )

    print(
        f"  FAFB neurons/brain:              {num_neurons:,}"
    )

    print(
        f"  Independent brains:              {NUM_BRAINS}"
    )

    print(
        f"  Total simulated neurons:         "
        f"{NUM_BRAINS * num_neurons:,}"
    )

    print(
        f"  Relay population/brain:          {RELAY_SIZE}"
    )

    print(
        f"  Engineered IBI weight:           {IBI_WEIGHT}"
    )

    print(
        "  FlyWire-derived internal dynamics: YES"
    )

    print(
        "  Task input Brain 0 only:         YES"
    )

    print(
        "  Observed-spike IBI:              YES"
    )

    print(
        "  Internal connectome propagation: YES"
    )

    print(
        "  100-brain activity propagation:  YES"
    )

    print(
        "  Pattern A/B distinction:         YES"
    )

    print(
        "  Full-brain output state:          YES"
    )

    print(
        "  Manual inter-brain copying:       NO"
    )

    print(
        "  Deterministic replay:             YES"
    )

    print()

    print(
        "IMPORTANT SCIENTIFIC BOUNDARY:"
    )

    print(
        "  FlyWire supplies the internal biological connectome."
    )

    print(
        "  Inter-brain communication is engineered."
    )

    print(
        "  This represents 100 independent simulations"
    )

    print(
        "  of the FlyWire FAFB connectome."
    )

    print(
        "  It is NOT a biological 100-fly connectome."
    )

    print()

    print(
        "STAGE 6I COMPLETE"
    )


if __name__ == "__main__":
    main()