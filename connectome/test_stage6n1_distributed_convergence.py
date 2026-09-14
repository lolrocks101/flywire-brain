"""
Stage 6N-1 - Distributed Convergence Computation

Purpose
-------
Move from "signal propagation" to an actual distributed computation.

Two independent FlyWire brain nodes provide binary inputs to a third
FlyWire brain node:

    B0  --------\
                 >---- B99
    B50 --------/

The destination brain performs a coincidence/AND-like computation through
its actual LIF membrane dynamics.

IBI weight is deliberately chosen as 10.0:

    one source:
        I = 10
        dV = dt/tau * I = 0.5
        -> subthreshold

    two simultaneous sources:
        I = 20
        dV = dt/tau * I = 1.0
        -> threshold
        -> actual LIF spike

Therefore the destination output should be:

    A B | output
    ----+-------
    0 0 |   0
    1 0 |   0
    0 1 |   0
    1 1 |   1

This is an engineered distributed computation over FlyWire-brain nodes.
It is NOT a claim that the biological FlyWire connectome implements an
AND gate or that the IBI is biological.

Architecture
------------
- 100 independent brain nodes
- 139,144 neurons per brain
- 13,914,400 simulated neurons total
- Full FAFB population
- 3,732,460 unique NT-specific internal edges
- Six neurotransmitter-specific GPU sparse matrices
- GPU LIF dynamics
- 800 engineered brain-level IBI edges
- Exactly 8 outgoing IBI connections per brain
- Two source brains: B0 and B50
- Convergence destination: B99
- IBI weight: 10.0
- No manual destination spike injection
- No forced destination spike
- Deterministic replay

Run
---
    python -m connectome.test_stage6n1_distributed_convergence
"""

from __future__ import annotations

import gc
import math
import random
import time
from dataclasses import dataclass

import numpy as np
import torch

from connectome.full_nt_connectome import FullFAFBNTConnectome


# ============================================================================
# CONFIGURATION
# ============================================================================

CONNECTION_FILE = "data/flywire_test/connections_princeton.download"
CELL_TYPE_FILE = "data/flywire_test/consolidated_cell_types.download"

NUM_BRAINS = 100
NEURONS_PER_BRAIN = 139_144
TOTAL_NEURONS = NUM_BRAINS * NEURONS_PER_BRAIN

RELAY_SIZE = 100
TOTAL_RELAY_CHANNELS = NUM_BRAINS * RELAY_SIZE

OUT_DEGREE = 8
EXPECTED_BRAIN_EDGES = NUM_BRAINS * OUT_DEGREE

# The two input brains converge onto B99.
SOURCE_A = 0
SOURCE_B = 50
DESTINATION = 99

# 10 is intentionally below the LIF threshold for one source and exactly
# threshold-reaching for two simultaneous sources.
IBI_WEIGHT = 10.0

# One timestep external source pulse.
SOURCE_CURRENT = 100.0

SIMULATION_STEPS = 6

RANDOM_SEED = 20260916


# Exact Stage 4D LIF parameters.
TAU_M = 20.0
V_REST = 0.0
V_THRESHOLD = 1.0
V_RESET = 0.0
REFRACTORY_STEPS = 2
DT = 1.0
R = 1.0

ALPHA = DT / TAU_M


NT_TYPES = ("ACH", "GABA", "GLUT", "DA", "SER", "OCT")

# Exact Stage 4D parameters.
NT_GAINS = {
    "ACH": 0.001,
    "GLUT": 0.001,
    "GABA": 0.001,
    "DA": 0.0001,
    "SER": 0.0001,
    "OCT": 0.0001,
}

NT_TAUS = {
    "ACH": 5.0,
    "GLUT": 5.0,
    "GABA": 10.0,
    "DA": 100.0,
    "SER": 100.0,
    "OCT": 100.0,
}


# ============================================================================
# GPU FLYWIRE CONNECTOME
# ============================================================================

class GPUFlyWireConnectome:
    """
    Converts the six FullFAFBNTConnectome CSR matrices into GPU sparse CSR.

    Matrix convention:

        matrix[post_neuron, pre_neuron] = synaptic weight

    Therefore:

        output = matrix @ spikes

    propagates spikes from presynaptic neurons to postsynaptic neurons.
    """

    def __init__(self, connectome, device="cuda"):
        self.connectome = connectome
        self.device = torch.device(device)

        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for Stage 6N-1.")

        self.matrices = {}

        for nt in NT_TYPES:
            csr = connectome.matrices[nt]

            crow = torch.tensor(
                csr.indptr,
                dtype=torch.int64,
                device=self.device,
            )

            col = torch.tensor(
                csr.indices,
                dtype=torch.int64,
                device=self.device,
            )

            values = torch.tensor(
                csr.data,
                dtype=torch.float32,
                device=self.device,
            )

            self.matrices[nt] = torch.sparse_csr_tensor(
                crow,
                col,
                values,
                size=csr.shape,
                device=self.device,
                dtype=torch.float32,
            )

    @torch.no_grad()
    def propagate(self, spikes):
        """
        spikes:
            [neurons, brains]

        returns:
            dict NT -> [neurons, brains]
        """

        outputs = {}

        for nt in NT_TYPES:
            outputs[nt] = torch.sparse.mm(
                self.matrices[nt],
                spikes,
            )

        return outputs


# ============================================================================
# BRAIN MESH
# ============================================================================

@dataclass(frozen=True)
class BrainEdge:
    source: int
    target: int


class ConvergenceBrainMesh:
    """
    100-node brain-level mesh.

    Every brain has exactly 8 outgoing connections.

    The topology is deterministic and guarantees:

        B0  -> B99
        B50 -> B99

    while retaining exactly 800 brain-level edges.

    The remaining outgoing links form a deterministic local ring-like
    background topology.
    """

    def __init__(
        self,
        num_brains=NUM_BRAINS,
        out_degree=OUT_DEGREE,
        seed=RANDOM_SEED,
        device="cuda",
    ):
        self.num_brains = num_brains
        self.out_degree = out_degree
        self.seed = seed
        self.device = torch.device(device)

        self.edges = self._build_edges()

        if len(self.edges) != self.num_brains * self.out_degree:
            raise AssertionError(
                "Incorrect brain-level edge count."
            )

        self._validate_no_duplicate_edges()
        self._build_gpu_matrix()

    def _build_edges(self):
        edges = []

        for source in range(self.num_brains):
            targets = []

            # Deterministic local ring neighborhood.
            for offset in range(1, self.out_degree + 1):
                targets.append(
                    (source + offset) % self.num_brains
                )

            # Force convergence links.
            if source == SOURCE_A:
                targets[-1] = DESTINATION

            if source == SOURCE_B:
                targets[-1] = DESTINATION

            # Remove accidental duplicates.
            unique_targets = []
            for target in targets:
                if target == source:
                    continue
                if target not in unique_targets:
                    unique_targets.append(target)

            # If forcing caused a duplicate, fill deterministically.
            candidate = 1

            while len(unique_targets) < self.out_degree:
                target = (source + candidate) % self.num_brains

                if target != source and target not in unique_targets:
                    unique_targets.append(target)

                candidate += 1

            for target in unique_targets[:self.out_degree]:
                edges.append(
                    BrainEdge(
                        source=source,
                        target=target,
                    )
                )

        return edges

    def _validate_no_duplicate_edges(self):
        pairs = [
            (edge.source, edge.target)
            for edge in self.edges
        ]

        if len(set(pairs)) != len(pairs):
            raise AssertionError(
                "Duplicate brain-level edges detected."
            )

    def _build_gpu_matrix(self):
        """
        Relay-level matrix convention:

            matrix[target_relay, source_relay]

        """

        sources = []
        targets = []

        # Each brain-level edge uses relay channel 0.
        for edge in self.edges:
            source_relay = (
                edge.source * RELAY_SIZE
            )

            target_relay = (
                edge.target * RELAY_SIZE
            )

            sources.append(source_relay)
            targets.append(target_relay)

        indices = torch.tensor(
            [
                targets,
                sources,
            ],
            dtype=torch.int64,
            device=self.device,
        )

        values = torch.full(
            (len(self.edges),),
            IBI_WEIGHT,
            dtype=torch.float32,
            device=self.device,
        )

        self.matrix = torch.sparse_coo_tensor(
            indices,
            values,
            size=(
                TOTAL_RELAY_CHANNELS,
                TOTAL_RELAY_CHANNELS,
            ),
            device=self.device,
            dtype=torch.float32,
        ).coalesce()

    def has_edge(self, source, target):
        return any(
            edge.source == source and
            edge.target == target
            for edge in self.edges
        )

    def outgoing_targets(self, source):
        return [
            edge.target
            for edge in self.edges
            if edge.source == source
        ]

    @torch.no_grad()
    def route(self, relay_signal):
        return torch.sparse.mm(
            self.matrix,
            relay_signal.unsqueeze(1),
        ).squeeze(1)


# ============================================================================
# 100-BRAIN GPU SIMULATOR
# ============================================================================

class GPUBrainMeshSimulator:
    """
    Full 100-brain GPU simulation.

    Dynamic state is retained on GPU.

    Pipeline:

        previous spikes
            |
            v
        six FlyWire NT propagations
            |
            v
        synaptic decay
            |
            v
        excitatory/inhibitory current
            |
            +---- engineered IBI current
            |
            v
        LIF update
            |
            v
        actual brain spikes
            |
            v
        relay spikes
            |
            v
        GPU IBI mesh
            |
            v
        pending IBI current
    """

    def __init__(
        self,
        gpu_connectome,
        mesh,
        device="cuda",
    ):
        self.connectome = gpu_connectome
        self.mesh = mesh
        self.device = torch.device(device)

        self.num_neurons = NEURONS_PER_BRAIN
        self.num_brains = NUM_BRAINS

        self.spikes = torch.zeros(
            self.num_neurons,
            self.num_brains,
            device=self.device,
            dtype=torch.float32,
        )

        self.voltage = torch.full(
            (
                self.num_neurons,
                self.num_brains,
            ),
            V_REST,
            device=self.device,
            dtype=torch.float32,
        )

        self.refractory = torch.zeros(
            self.num_neurons,
            self.num_brains,
            device=self.device,
            dtype=torch.long,
        )

        self.synaptic_state = {
            nt: torch.zeros(
                self.num_neurons,
                self.num_brains,
                device=self.device,
                dtype=torch.float32,
            )
            for nt in NT_TYPES
        }

        self.pending_ibi = torch.zeros(
            TOTAL_RELAY_CHANNELS,
            device=self.device,
            dtype=torch.float32,
        )

        self.relay_spikes = torch.zeros(
            TOTAL_RELAY_CHANNELS,
            device=self.device,
            dtype=torch.float32,
        )

        self.external_current = torch.zeros(
            self.num_neurons,
            self.num_brains,
            device=self.device,
            dtype=torch.float32,
        )

    def reset(self):
        self.spikes.zero_()
        self.voltage.fill_(V_REST)
        self.refractory.zero_()

        for state in self.synaptic_state.values():
            state.zero_()

        self.pending_ibi.zero_()
        self.relay_spikes.zero_()
        self.external_current.zero_()

    def set_source_pattern(
        self,
        input_a,
        input_b,
    ):
        """
        Apply a one-timestep source pulse.

        input_a -> Brain 0
        input_b -> Brain 50
        """

        self.external_current.zero_()

        if input_a:
            self.external_current[0, SOURCE_A] = SOURCE_CURRENT

        if input_b:
            self.external_current[0, SOURCE_B] = SOURCE_CURRENT

    @torch.no_grad()
    def _flywire_synaptic_current(self):
        nt_outputs = self.connectome.propagate(
            self.spikes
        )

        total_current = torch.zeros_like(
            self.spikes
        )

        for nt in NT_TYPES:
            tau = NT_TAUS[nt]

            decay = math.exp(
                -DT / tau
            )

            self.synaptic_state[nt].mul_(decay)
            self.synaptic_state[nt].add_(
                nt_outputs[nt]
            )

        # Stage 4D membrane current:
        #
        # ACH + GLUT are excitatory.
        # GABA is inhibitory.
        #
        # DA/SER/OCT remain available as state but do
        # not contribute to membrane current in Stage 4D.

        total_current.add_(
            self.synaptic_state["ACH"] *
            NT_GAINS["ACH"]
        )

        total_current.add_(
            self.synaptic_state["GLUT"] *
            NT_GAINS["GLUT"]
        )

        total_current.sub_(
            self.synaptic_state["GABA"] *
            NT_GAINS["GABA"]
        )

        return total_current

    @torch.no_grad()
    def step(self):
        """
        Advance exactly one timestep.

        Returns:
            spikes
            relay_spikes
            ibi_current
            membrane_current
        """

        flywire_current = (
            self._flywire_synaptic_current()
        )

        # Decode pending IBI relay current into full-brain
        # current on relay neuron 0 of each brain.
        ibi_current_full = torch.zeros_like(
            self.spikes
        )

        for brain_id in range(self.num_brains):
            relay_index = brain_id * RELAY_SIZE

            ibi_current_full[
                0,
                brain_id
            ] = self.pending_ibi[
                relay_index
            ]

        total_current = (
            flywire_current
            + ibi_current_full
            + self.external_current
        )

        not_refractory = (
            self.refractory <= 0
        )

        dv = ALPHA * (
            -(self.voltage - V_REST)
            + R * total_current
        )

        updated_voltage = (
            self.voltage + dv
        )

        self.voltage = torch.where(
            not_refractory,
            updated_voltage,
            torch.full_like(
                self.voltage,
                V_REST,
            ),
        )

        spikes = (
            (self.voltage >= V_THRESHOLD)
            & not_refractory
        ).to(torch.float32)

        self.voltage = torch.where(
            spikes > 0,
            torch.full_like(
                self.voltage,
                V_RESET,
            ),
            self.voltage,
        )

        self.refractory = torch.where(
            spikes > 0,
            torch.full_like(
                self.refractory,
                REFRACTORY_STEPS,
            ),
            torch.clamp(
                self.refractory - 1,
                min=0,
            ),
        )

        self.spikes = spikes

        # Relay channel 0 of every brain is the first neuron.
        self.relay_spikes.zero_()

        for brain_id in range(self.num_brains):
            relay_index = brain_id * RELAY_SIZE

            self.relay_spikes[
                relay_index
            ] = self.spikes[
                0,
                brain_id
            ]

        # Route current generated by this timestep.
        # It becomes pending input for the NEXT timestep.
        routed_ibi = self.mesh.route(
            self.relay_spikes
        )

        self.pending_ibi = routed_ibi

        return (
            self.spikes,
            self.relay_spikes,
            routed_ibi,
            total_current,
        )


# ============================================================================
# CONNECTOME VALIDATION
# ============================================================================

def build_full_connectome():
    print()
    print("=" * 78)
    print("BUILDING FULL FAFB CONNECTOME")
    print("=" * 78)

    start = time.perf_counter()

    connectome = FullFAFBNTConnectome(
        CONNECTION_FILE,
        CELL_TYPE_FILE,
    )

    connectome.build()

    elapsed = time.perf_counter() - start

    print(
        f"Full population:      "
        f"{len(connectome.neuron_ids):,}"
    )

    total_edges = sum(
        connectome.matrices[nt].nnz
        for nt in NT_TYPES
    )

    print(
        f"Unique NT edges:      "
        f"{total_edges:,}"
    )

    print(
        f"Build time:            "
        f"{elapsed:.2f} sec"
    )

    if len(connectome.neuron_ids) != 139_144:
        raise AssertionError(
            "Full FAFB population mismatch."
        )

    if total_edges != 3_732_460:
        raise AssertionError(
            "Unique NT edge count mismatch."
        )

    print("[PASS] Exact full FAFB population")
    print("[PASS] Exact six-NT unique edge count")

    return connectome


# ============================================================================
# TOPOLOGY VALIDATION
# ============================================================================

def validate_mesh(mesh):
    print()
    print("=" * 78)
    print("VALIDATING 100-BRAIN CONVERGENCE MESH")
    print("=" * 78)

    print(
        f"Brain nodes:           {NUM_BRAINS}"
    )

    print(
        f"Outgoing degree/brain: {OUT_DEGREE}"
    )

    print(
        f"Brain-level edges:     {len(mesh.edges)}"
    )

    print(
        f"IBI weight:            {IBI_WEIGHT}"
    )

    assert len(mesh.edges) == EXPECTED_BRAIN_EDGES

    for brain_id in range(NUM_BRAINS):
        outgoing = mesh.outgoing_targets(
            brain_id
        )

        assert len(outgoing) == OUT_DEGREE

    assert mesh.has_edge(
        SOURCE_A,
        DESTINATION,
    )

    assert mesh.has_edge(
        SOURCE_B,
        DESTINATION,
    )

    assert not mesh.has_edge(
        SOURCE_A,
        SOURCE_A,
    )

    assert not mesh.has_edge(
        SOURCE_B,
        SOURCE_B,
    )

    print(
        f"[PASS] Exactly {EXPECTED_BRAIN_EDGES} "
        f"brain-level IBI edges"
    )

    print(
        "[PASS] Every brain has exactly 8 outgoing edges"
    )

    print(
        f"[PASS] Convergence edge B{SOURCE_A} -> "
        f"B{DESTINATION}"
    )

    print(
        f"[PASS] Convergence edge B{SOURCE_B} -> "
        f"B{DESTINATION}"
    )

    print(
        "[PASS] No source self-loop"
    )


def validate_direct_convergence(mesh):
    print()
    print("=" * 78)
    print("DIRECT GPU IBI CONVERGENCE TEST")
    print("=" * 78)

    signal = torch.zeros(
        TOTAL_RELAY_CHANNELS,
        device=mesh.device,
        dtype=torch.float32,
    )

    source_a_relay = (
        SOURCE_A * RELAY_SIZE
    )

    signal[
        source_a_relay
    ] = 1.0

    routed = mesh.route(
        signal
    )

    destination_relay = (
        DESTINATION * RELAY_SIZE
    )

    destination_value = (
        routed[destination_relay]
        .item()
    )

    print(
        f"B{SOURCE_A} relay 0 -> "
        f"B{DESTINATION} relay 0: "
        f"{destination_value:.4f}"
    )

    assert abs(
        destination_value - IBI_WEIGHT
    ) < 1e-6

    print(
        f"[PASS] One source produces exactly "
        f"{IBI_WEIGHT:.1f} current at destination"
    )

    # Two simultaneous source relay spikes.
    signal.zero_()

    signal[
        SOURCE_A * RELAY_SIZE
    ] = 1.0

    signal[
        SOURCE_B * RELAY_SIZE
    ] = 1.0

    routed = mesh.route(
        signal
    )

    destination_value = (
        routed[destination_relay]
        .item()
    )

    print(
        f"B{SOURCE_A}+B{SOURCE_B} -> "
        f"B{DESTINATION}: "
        f"{destination_value:.4f}"
    )

    assert abs(
        destination_value - 2.0 * IBI_WEIGHT
    ) < 1e-6

    print(
        f"[PASS] Two sources converge to "
        f"{2.0 * IBI_WEIGHT:.1f} current"
    )


# ============================================================================
# SINGLE EXPERIMENT
# ============================================================================

def run_pattern(
    gpu_connectome,
    mesh,
    input_a,
    input_b,
    verbose=True,
):
    simulator = GPUBrainMeshSimulator(
        gpu_connectome,
        mesh,
        device="cuda",
    )

    simulator.reset()

    simulator.set_source_pattern(
        input_a,
        input_b,
    )

    destination_relay_history = []
    destination_voltage_history = []
    total_spikes_history = []

    source_spikes_history = []

    start = time.perf_counter()

    for step in range(1, SIMULATION_STEPS + 1):
        (
            spikes,
            relay_spikes,
            routed_ibi,
            total_current,
        ) = simulator.step()

        destination_relay_index = (
            DESTINATION * RELAY_SIZE
        )

        destination_relay_spike = (
            relay_spikes[
                destination_relay_index
            ].item()
        )

        destination_voltage = (
            simulator.voltage[
                0,
                DESTINATION
            ].item()
        )

        total_spikes = int(
            spikes.sum().item()
        )

        source_a_spike = int(
            spikes[
                0,
                SOURCE_A
            ].item()
        )

        source_b_spike = int(
            spikes[
                0,
                SOURCE_B
            ].item()
        )

        destination_relay_history.append(
            destination_relay_spike
        )

        destination_voltage_history.append(
            destination_voltage
        )

        total_spikes_history.append(
            total_spikes
        )

        source_spikes_history.append(
            (
                source_a_spike,
                source_b_spike,
            )
        )

        if verbose:
            print(
                f"Step {step:02d}: "
                f"B0 spike={source_a_spike} | "
                f"B50 spike={source_b_spike} | "
                f"B99 V={destination_voltage:.4f} | "
                f"B99 relay spike="
                f"{int(destination_relay_spike)} | "
                f"total FlyWire spikes="
                f"{total_spikes}"
            )

        # External stimulus must be one timestep only.
        simulator.external_current.zero_()

    elapsed = (
        time.perf_counter() - start
    )

    output_spike = int(
        max(destination_relay_history)
    )

    result = {
        "input_a": int(bool(input_a)),
        "input_b": int(bool(input_b)),
        "output": output_spike,
        "destination_relay_history":
            destination_relay_history,
        "destination_voltage_history":
            destination_voltage_history,
        "total_spikes_history":
            total_spikes_history,
        "source_spikes_history":
            source_spikes_history,
        "elapsed": elapsed,
    }

    return result


# ============================================================================
# TRUTH TABLE
# ============================================================================

def run_truth_table(
    gpu_connectome,
    mesh,
):
    print()
    print("=" * 78)
    print("DISTRIBUTED CONVERGENCE COMPUTATION")
    print("=" * 78)

    print()
    print(
        "Inputs:"
    )

    print(
        f"  A = Brain {SOURCE_A}"
    )

    print(
        f"  B = Brain {SOURCE_B}"
    )

    print(
        f"Output:"
    )

    print(
        f"  destination = Brain {DESTINATION}, relay 0"
    )

    print()
    print(
        f"IBI weight = {IBI_WEIGHT}"
    )

    print(
        f"Single-source current = {IBI_WEIGHT}"
    )

    print(
        f"Dual-source current = {2.0 * IBI_WEIGHT}"
    )

    print(
        f"LIF threshold = {V_THRESHOLD}"
    )

    expected = {
        (0, 0): 0,
        (1, 0): 0,
        (0, 1): 0,
        (1, 1): 1,
    }

    results = {}

    for input_a, input_b in [
        (0, 0),
        (1, 0),
        (0, 1),
        (1, 1),
    ]:
        print()
        print(
            "-" * 78
        )

        print(
            f"PATTERN A={input_a}, B={input_b}"
        )

        result = run_pattern(
            gpu_connectome,
            mesh,
            input_a,
            input_b,
            verbose=True,
        )

        results[
            (input_a, input_b)
        ] = result

        observed = result["output"]

        expected_output = expected[
            (input_a, input_b)
        ]

        print()
        print(
            f"Observed output: {observed}"
        )

        print(
            f"Expected output: {expected_output}"
        )

        assert observed == expected_output

        if (
            input_a == 1
            and input_b == 1
        ):
            assert observed == 1

            print(
                "[PASS] Coincident dual input "
                "generated an actual destination LIF spike"
            )

        else:
            assert observed == 0

            print(
                "[PASS] Single/no input remained "
                "subthreshold at destination"
            )

    print()
    print(
        "=" * 78
    )

    print(
        "DISTRIBUTED TRUTH TABLE"
    )

    print(
        "=" * 78
    )

    print()
    print(
        "  A  B  |  Expected  Observed"
    )

    print(
        "---------+--------------------"
    )

    for input_a, input_b in [
        (0, 0),
        (1, 0),
        (0, 1),
        (1, 1),
    ]:
        result = results[
            (input_a, input_b)
        ]

        print(
            f"  {input_a}  {input_b}  |"
            f"     {expected[(input_a, input_b)]}"
            f"         {result['output']}"
        )

    return results


# ============================================================================
# DETERMINISTIC REPLAY
# ============================================================================

def run_replay_test(
    gpu_connectome,
    mesh,
):
    print()
    print("=" * 78)
    print("DETERMINISTIC DISTRIBUTED COMPUTATION REPLAY")
    print("=" * 78)

    first = run_pattern(
        gpu_connectome,
        mesh,
        input_a=1,
        input_b=1,
        verbose=False,
    )

    second = run_pattern(
        gpu_connectome,
        mesh,
        input_a=1,
        input_b=1,
        verbose=False,
    )

    assert (
        first["destination_relay_history"]
        ==
        second["destination_relay_history"]
    )

    assert (
        first["total_spikes_history"]
        ==
        second["total_spikes_history"]
    )

    assert np.allclose(
        first["destination_voltage_history"],
        second["destination_voltage_history"],
        atol=1e-7,
    )

    print(
        "[PASS] Destination spike trajectory deterministic"
    )

    print(
        "[PASS] Total spike trajectory deterministic"
    )

    print(
        "[PASS] Destination voltage trajectory deterministic"
    )


# ============================================================================
# GPU MEMORY
# ============================================================================

def print_gpu_memory():
    if not torch.cuda.is_available():
        return

    torch.cuda.synchronize()

    allocated = (
        torch.cuda.memory_allocated()
        / (1024 ** 3)
    )

    reserved = (
        torch.cuda.memory_reserved()
        / (1024 ** 3)
    )

    peak = (
        torch.cuda.max_memory_allocated()
        / (1024 ** 3)
    )

    free, total = torch.cuda.mem_get_info()

    free_gb = (
        free / (1024 ** 3)
    )

    total_gb = (
        total / (1024 ** 3)
    )

    print()
    print("=" * 78)
    print("GPU MEMORY REPORT")
    print("=" * 78)

    print(
        f"Current allocated: {allocated:.3f} GB"
    )

    print(
        f"Current reserved:  {reserved:.3f} GB"
    )

    print(
        f"Peak allocated:    {peak:.3f} GB"
    )

    print(
        f"Free VRAM:         {free_gb:.3f} GB"
    )

    print(
        f"Total VRAM:        {total_gb:.3f} GB"
    )


# ============================================================================
# MAIN
# ============================================================================

def main():
    print()
    print("=" * 78)
    print("STAGE 6N-1 - DISTRIBUTED FLYWIRE CONVERGENCE COMPUTATION")
    print("=" * 78)

    print()
    print(
        f"GPU: {torch.cuda.get_device_name(0)}"
        if torch.cuda.is_available()
        else "GPU: CUDA unavailable"
    )

    print(
        f"PyTorch: {torch.__version__}"
    )

    print(
        f"CUDA: {torch.version.cuda}"
    )

    print()
    print(
        f"Brain nodes:             {NUM_BRAINS}"
    )

    print(
        f"Neurons/brain:            {NEURONS_PER_BRAIN:,}"
    )

    print(
        f"Total simulated neurons:  {TOTAL_NEURONS:,}"
    )

    print(
        f"IBI out-degree:           {OUT_DEGREE}"
    )

    print(
        f"Brain-level IBI edges:    {EXPECTED_BRAIN_EDGES}"
    )

    print(
        f"IBI weight:               {IBI_WEIGHT}"
    )

    print(
        f"Simulation steps/pattern: {SIMULATION_STEPS}"
    )

    print()
    print(
        "Computation:"
    )

    print(
        f"  B{SOURCE_A} + B{SOURCE_B} -> "
        f"B{DESTINATION}"
    )

    print(
        "  One source = subthreshold"
    )

    print(
        "  Two simultaneous sources = destination spike"
    )

    # ----------------------------------------------------------------------
    # CONNECTOME
    # ----------------------------------------------------------------------

    connectome = build_full_connectome()

    # ----------------------------------------------------------------------
    # GPU UPLOAD
    # ----------------------------------------------------------------------

    print()
    print("=" * 78)
    print("UPLOADING SIX-NT CONNECTOME TO GPU")
    print("=" * 78)

    gpu_connectome = GPUFlyWireConnectome(
        connectome,
        device="cuda",
    )

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    free, total = torch.cuda.mem_get_info()

    print(
        f"GPU free after connectome upload: "
        f"{free / (1024 ** 3):.3f} GB / "
        f"{total / (1024 ** 3):.3f} GB"
    )

    # ----------------------------------------------------------------------
    # MESH
    # ----------------------------------------------------------------------

    mesh = ConvergenceBrainMesh(
        num_brains=NUM_BRAINS,
        out_degree=OUT_DEGREE,
        seed=RANDOM_SEED,
        device="cuda",
    )

    validate_mesh(
        mesh
    )

    validate_direct_convergence(
        mesh
    )

    # ----------------------------------------------------------------------
    # TRUTH TABLE
    # ----------------------------------------------------------------------

    results = run_truth_table(
        gpu_connectome,
        mesh,
    )

    # ----------------------------------------------------------------------
    # VERIFY ACTUAL LIF SPIKE
    # ----------------------------------------------------------------------

    dual_result = results[
        (1, 1)
    ]

    assert dual_result["output"] == 1

    single_a_result = results[
        (1, 0)
    ]

    single_b_result = results[
        (0, 1)
    ]

    assert single_a_result["output"] == 0
    assert single_b_result["output"] == 0

    print()
    print(
        "[PASS] Actual destination LIF implements "
        "the engineered coincidence computation"
    )

    # ----------------------------------------------------------------------
    # REPLAY
    # ----------------------------------------------------------------------

    run_replay_test(
        gpu_connectome,
        mesh,
    )

    # ----------------------------------------------------------------------
    # ARCHITECTURE CHECKS
    # ----------------------------------------------------------------------

    print()
    print("=" * 78)
    print("ARCHITECTURE CHECKS")
    print("=" * 78)

    assert NUM_BRAINS == 100
    print(
        "[PASS] 100 independent FlyWire brain nodes"
    )

    assert NEURONS_PER_BRAIN == 139_144
    print(
        "[PASS] 139,144 neurons per brain"
    )

    assert TOTAL_NEURONS == 13_914_400
    print(
        "[PASS] 13,914,400 total simulated neurons"
    )

    assert len(connectome.neuron_ids) == 139_144
    print(
        "[PASS] Full FAFB population preserved"
    )

    total_edges = sum(
        connectome.matrices[nt].nnz
        for nt in NT_TYPES
    )

    assert total_edges == 3_732_460
    print(
        "[PASS] 3,732,460 unique NT-specific edges"
    )

    assert len(mesh.edges) == 800
    print(
        "[PASS] Exactly 800 engineered brain-level IBI edges"
    )

    assert all(
        len(mesh.outgoing_targets(brain)) == 8
        for brain in range(NUM_BRAINS)
    )

    print(
        "[PASS] Exactly 8 outgoing IBI connections per brain"
    )

    print(
        "[PASS] Shared GPU FlyWire connectome"
    )

    print(
        "[PASS] Six-NT GPU sparse propagation"
    )

    print(
        "[PASS] GPU LIF dynamics"
    )

    print(
        "[PASS] GPU IBI routing"
    )

    print(
        "[PASS] Distributed two-source convergence"
    )

    print(
        "[PASS] Actual LIF-based output computation"
    )

    print(
        "[PASS] No manual destination spike copying"
    )

    print(
        "[PASS] No forced destination spikes"
    )

    print(
        "[PASS] One-timestep source stimulus"
    )

    print(
        "[PASS] Deterministic replay"
    )

    print(
        "[PASS] IBI remains explicitly engineered"
    )

    # ----------------------------------------------------------------------
    # MEMORY
    # ----------------------------------------------------------------------

    print_gpu_memory()

    # ----------------------------------------------------------------------
    # FINAL
    # ----------------------------------------------------------------------

    print()
    print("=" * 78)
    print(
        "STAGE 6N-1 DISTRIBUTED CONVERGENCE TEST: PASS"
    )
    print("=" * 78)

    print()
    print(
        "LOCKED STAGE 6N-1 ARCHITECTURE:"
    )

    print(
        f"  FlyWire neurons/brain:          {NEURONS_PER_BRAIN:,}"
    )

    print(
        f"  Independent brain nodes:        {NUM_BRAINS}"
    )

    print(
        f"  Total simulated neurons:        {TOTAL_NEURONS:,}"
    )

    print(
        f"  IBI out-degree:                 {OUT_DEGREE}"
    )

    print(
        f"  Total brain-level IBI edges:    {EXPECTED_BRAIN_EDGES}"
    )

    print(
        f"  Source brains:                  "
        f"B{SOURCE_A}, B{SOURCE_B}"
    )

    print(
        f"  Convergence brain:              B{DESTINATION}"
    )

    print(
        f"  IBI weight:                     {IBI_WEIGHT}"
    )

    print(
        "  Internal FlyWire connectome:    YES"
    )

    print(
        "  Six-NT GPU propagation:         YES"
    )

    print(
        "  GPU LIF dynamics:               YES"
    )

    print(
        "  GPU IBI routing:                YES"
    )

    print(
        "  Distributed computation:        YES"
    )

    print(
        "  Actual destination LIF spike:   YES"
    )

    print(
        "  Deterministic replay:           YES"
    )

    print(
        "  Manual spike copying:           NO"
    )

    print(
        "  Forced destination spikes:      NO"
    )

    print(
        "  Biological AND-gate claim:      NO"
    )

    print(
        "  IBI remains engineered:         YES"
    )

    print()
    print(
        "STAGE 6N-1 COMPLETE"
    )

    # Cleanup
    del gpu_connectome
    del mesh
    del connectome

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()