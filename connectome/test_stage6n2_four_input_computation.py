"""
Stage 6N-2 - Four-Input Distributed Computation

Purpose
-------
Extend Stage 6N-1 from a two-source coincidence computation to a
four-source distributed threshold computation.

Four independent FlyWire brain nodes provide binary inputs:

    B0   --------\
    B25  ---------\
    B50  ----------> B99
    B75  ---------/

The destination brain performs an engineered four-input threshold
computation through its actual LIF membrane dynamics.

IBI weight is deliberately chosen as 5.0.

For N simultaneously active source brains:

    N = 0 -> I =  0 -> V = 0.00 -> no spike
    N = 1 -> I =  5 -> V = 0.25 -> no spike
    N = 2 -> I = 10 -> V = 0.50 -> no spike
    N = 3 -> I = 15 -> V = 0.75 -> no spike
    N = 4 -> I = 20 -> V = 1.00 -> actual LIF spike

Therefore:

    output = 1 only when all four inputs are active.

All 16 binary combinations are tested.

This is an engineered distributed computation. It is NOT a claim
that the biological FlyWire connectome implements a four-input
logical gate.

Architecture
------------
- 100 independent FlyWire brain nodes
- 139,144 neurons per brain
- 13,914,400 simulated neurons total
- Full FAFB population
- 3,732,460 unique NT-specific internal edges
- Six neurotransmitter-specific GPU sparse matrices
- GPU LIF dynamics
- 800 engineered brain-level IBI edges
- Exactly 8 outgoing IBI connections per brain
- Four source brains: B0, B25, B50, B75
- Destination brain: B99
- IBI weight: 5.0
- One-timestep source stimulus
- All 16 input combinations
- No manual destination spike injection
- No forced destination spike
- Deterministic replay

Run
---
    python -m connectome.test_stage6n2_four_input_computation
"""

from __future__ import annotations

import gc
import math
import time
from dataclasses import dataclass
from itertools import product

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

SOURCE_BRAINS = (
    0,
    25,
    50,
    75,
)

DESTINATION = 99

# Four sources must sum to 20.0.
# One source = 5.0, below threshold.
# Four sources = 20.0, exactly threshold-reaching.
IBI_WEIGHT = 5.0

SOURCE_CURRENT = 100.0

SIMULATION_STEPS = 4

# Exact Stage 4D LIF parameters.
TAU_M = 20.0
V_REST = 0.0
V_THRESHOLD = 1.0
V_RESET = 0.0
REFRACTORY_STEPS = 2
DT = 1.0
R = 1.0

ALPHA = DT / TAU_M

NT_TYPES = (
    "ACH",
    "GABA",
    "GLUT",
    "DA",
    "SER",
    "OCT",
)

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
    GPU representation of the six NT-specific FAFB connectome matrices.

    Matrix convention:

        matrix[post_neuron, pre_neuron] = synaptic weight

    Therefore:

        output = matrix @ spikes
    """

    def __init__(self, connectome, device="cuda"):
        self.connectome = connectome
        self.device = torch.device(device)

        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is required for Stage 6N-2."
            )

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
        outputs = {}

        for nt in NT_TYPES:
            outputs[nt] = torch.sparse.mm(
                self.matrices[nt],
                spikes,
            )

        return outputs


# ============================================================================
# BRAIN-LEVEL IBI EDGE
# ============================================================================

@dataclass(frozen=True)
class BrainEdge:
    source: int
    target: int


# ============================================================================
# FOUR-INPUT BRAIN MESH
# ============================================================================

class FourInputBrainMesh:
    """
    Deterministic 100-brain mesh.

    Every brain has exactly 8 outgoing brain-level connections.

    Four designated source brains:

        B0
        B25
        B50
        B75

    each have an engineered convergence edge to:

        B99

    The remaining edges form deterministic local connections.

    Relay channel 0 is used for the computation.
    """

    def __init__(
        self,
        num_brains=NUM_BRAINS,
        out_degree=OUT_DEGREE,
        device="cuda",
    ):
        self.num_brains = num_brains
        self.out_degree = out_degree
        self.device = torch.device(device)

        self.edges = self._build_edges()

        if len(self.edges) != (
            self.num_brains * self.out_degree
        ):
            raise AssertionError(
                "Incorrect brain-level edge count."
            )

        self._validate_edges()
        self._build_gpu_matrix()

    def _build_edges(self):
        edges = []

        for source in range(self.num_brains):

            # Start with deterministic local forward neighbors.
            targets = []

            for offset in range(
                1,
                self.out_degree + 1,
            ):
                target = (
                    source + offset
                ) % self.num_brains

                if target != source:
                    targets.append(target)

            # Force every designated input brain to B99.
            if source in SOURCE_BRAINS:
                targets[-1] = DESTINATION

            # Remove duplicates while preserving order.
            unique_targets = []

            for target in targets:
                if target == source:
                    continue

                if target not in unique_targets:
                    unique_targets.append(target)

            # Fill any missing slots deterministically.
            candidate = 1

            while len(unique_targets) < self.out_degree:
                target = (
                    source + candidate
                ) % self.num_brains

                if (
                    target != source
                    and target not in unique_targets
                ):
                    unique_targets.append(target)

                candidate += 1

            for target in unique_targets[
                :self.out_degree
            ]:
                edges.append(
                    BrainEdge(
                        source=source,
                        target=target,
                    )
                )

        return edges

    def _validate_edges(self):
        pairs = [
            (
                edge.source,
                edge.target,
            )
            for edge in self.edges
        ]

        if len(set(pairs)) != len(pairs):
            raise AssertionError(
                "Duplicate brain-level edges detected."
            )

        for source in SOURCE_BRAINS:
            if not self.has_edge(
                source,
                DESTINATION,
            ):
                raise AssertionError(
                    f"Missing convergence edge "
                    f"B{source} -> B{DESTINATION}"
                )

        for source in range(
            self.num_brains
        ):
            if source == DESTINATION:
                continue

            if self.has_edge(
                source,
                source,
            ):
                raise AssertionError(
                    f"Self-loop detected at B{source}"
                )

    def _build_gpu_matrix(self):
        """
        Relay-level sparse matrix.

        Convention:

            matrix[target_relay, source_relay]
        """

        sources = []
        targets = []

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

    def has_edge(
        self,
        source,
        target,
    ):
        return any(
            edge.source == source
            and edge.target == target
            for edge in self.edges
        )

    def outgoing_targets(
        self,
        source,
    ):
        return [
            edge.target
            for edge in self.edges
            if edge.source == source
        ]

    @torch.no_grad()
    def route(
        self,
        relay_signal,
    ):
        return torch.sparse.mm(
            self.matrix,
            relay_signal.unsqueeze(1),
        ).squeeze(1)


# ============================================================================
# GPU 100-BRAIN SIMULATOR
# ============================================================================

class GPUBrainMeshSimulator:
    """
    Full 100-brain GPU simulation.

    Pipeline:

        previous FlyWire spikes
                |
                v
        six NT sparse propagation
                |
                v
        synaptic decay
                |
                v
        ACH + GLUT - GABA
                |
                +---- pending engineered IBI
                |
                +---- external source stimulus
                |
                v
        LIF dynamics
                |
                v
        actual brain spikes
                |
                v
        relay spikes
                |
                v
        GPU IBI routing
                |
                v
        pending IBI for next timestep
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

        self.spikes = torch.zeros(
            NEURONS_PER_BRAIN,
            NUM_BRAINS,
            device=self.device,
            dtype=torch.float32,
        )

        self.voltage = torch.full(
            (
                NEURONS_PER_BRAIN,
                NUM_BRAINS,
            ),
            V_REST,
            device=self.device,
            dtype=torch.float32,
        )

        self.refractory = torch.zeros(
            NEURONS_PER_BRAIN,
            NUM_BRAINS,
            device=self.device,
            dtype=torch.long,
        )

        self.synaptic_state = {
            nt: torch.zeros(
                NEURONS_PER_BRAIN,
                NUM_BRAINS,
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
            NEURONS_PER_BRAIN,
            NUM_BRAINS,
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

    def set_input_pattern(
        self,
        pattern,
    ):
        """
        pattern is a four-element tuple:

            (A, B, C, D)

        mapped to:

            A -> B0
            B -> B25
            C -> B50
            D -> B75
        """

        if len(pattern) != 4:
            raise ValueError(
                "Pattern must contain exactly four bits."
            )

        self.external_current.zero_()

        for bit, brain_id in zip(
            pattern,
            SOURCE_BRAINS,
        ):
            if bit:
                self.external_current[
                    0,
                    brain_id,
                ] = SOURCE_CURRENT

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

            self.synaptic_state[nt].mul_(
                decay
            )

            self.synaptic_state[nt].add_(
                nt_outputs[nt]
            )

        total_current.add_(
            self.synaptic_state["ACH"]
            * NT_GAINS["ACH"]
        )

        total_current.add_(
            self.synaptic_state["GLUT"]
            * NT_GAINS["GLUT"]
        )

        total_current.sub_(
            self.synaptic_state["GABA"]
            * NT_GAINS["GABA"]
        )

        return total_current

    @torch.no_grad()
    def step(self):
        flywire_current = (
            self._flywire_synaptic_current()
        )

        # Decode relay 0 from every brain.
        ibi_current_full = torch.zeros_like(
            self.spikes
        )

        for brain_id in range(
            NUM_BRAINS
        ):
            relay_index = (
                brain_id * RELAY_SIZE
            )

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
            (
                self.voltage
                >= V_THRESHOLD
            )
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

        # Relay channel 0 = neuron 0 of each brain.
        self.relay_spikes.zero_()

        for brain_id in range(
            NUM_BRAINS
        ):
            relay_index = (
                brain_id * RELAY_SIZE
            )

            self.relay_spikes[
                relay_index
            ] = self.spikes[
                0,
                brain_id
            ]

        # Route current generated this timestep.
        # It becomes input at the next timestep.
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
# CONNECTOME
# ============================================================================

def build_full_connectome():
    print()
    print("=" * 78)
    print("BUILDING FULL FAFB NT CONNECTOME")
    print("=" * 78)

    start = time.perf_counter()

    connectome = FullFAFBNTConnectome(
        CONNECTION_FILE,
        CELL_TYPE_FILE,
    )

    connectome.build()

    elapsed = (
        time.perf_counter()
        - start
    )

    total_edges = sum(
        connectome.matrices[nt].nnz
        for nt in NT_TYPES
    )

    print(
        f"Full population:      "
        f"{len(connectome.neuron_ids):,}"
    )

    print(
        f"Unique NT edges:      "
        f"{total_edges:,}"
    )

    print(
        f"Build time:           "
        f"{elapsed:.2f} sec"
    )

    assert (
        len(connectome.neuron_ids)
        == 139_144
    )

    assert (
        total_edges
        == 3_732_460
    )

    print(
        "[PASS] Exact full FAFB population"
    )

    print(
        "[PASS] Exact six-NT unique edge count"
    )

    return connectome


# ============================================================================
# MESH VALIDATION
# ============================================================================

def validate_mesh(mesh):
    print()
    print("=" * 78)
    print("VALIDATING FOUR-INPUT CONVERGENCE MESH")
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

    print(
        "Source brains:         "
        + ", ".join(
            f"B{x}"
            for x in SOURCE_BRAINS
        )
    )

    print(
        f"Destination brain:     B{DESTINATION}"
    )

    assert len(mesh.edges) == 800

    for brain_id in range(
        NUM_BRAINS
    ):
        assert (
            len(
                mesh.outgoing_targets(
                    brain_id
                )
            )
            == OUT_DEGREE
        )

    for source in SOURCE_BRAINS:
        assert mesh.has_edge(
            source,
            DESTINATION,
        )

    print(
        "[PASS] Exactly 800 brain-level IBI edges"
    )

    print(
        "[PASS] Every brain has exactly "
        "8 outgoing IBI connections"
    )

    for source in SOURCE_BRAINS:
        print(
            f"[PASS] Convergence edge "
            f"B{source} -> B{DESTINATION}"
        )


# ============================================================================
# DIRECT GPU CONVERGENCE TEST
# ============================================================================

def validate_direct_convergence(mesh):
    print()
    print("=" * 78)
    print("DIRECT GPU FOUR-SOURCE CONVERGENCE TEST")
    print("=" * 78)

    destination_relay = (
        DESTINATION * RELAY_SIZE
    )

    # Test each source independently.
    for source in SOURCE_BRAINS:
        signal = torch.zeros(
            TOTAL_RELAY_CHANNELS,
            device=mesh.device,
            dtype=torch.float32,
        )

        signal[
            source * RELAY_SIZE
        ] = 1.0

        routed = mesh.route(
            signal
        )

        value = (
            routed[
                destination_relay
            ].item()
        )

        print(
            f"B{source} -> "
            f"B{DESTINATION}: "
            f"{value:.4f}"
        )

        assert abs(
            value - IBI_WEIGHT
        ) < 1e-6

    print(
        "[PASS] Each individual source contributes "
        f"exactly {IBI_WEIGHT:.1f}"
    )

    # Test all four simultaneously.
    signal = torch.zeros(
        TOTAL_RELAY_CHANNELS,
        device=mesh.device,
        dtype=torch.float32,
    )

    for source in SOURCE_BRAINS:
        signal[
            source * RELAY_SIZE
        ] = 1.0

    routed = mesh.route(
        signal
    )

    value = (
        routed[
            destination_relay
        ].item()
    )

    expected = (
        len(SOURCE_BRAINS)
        * IBI_WEIGHT
    )

    print(
        f"Four-source convergence: "
        f"{value:.4f}"
    )

    assert abs(
        value - expected
    ) < 1e-6

    print(
        f"[PASS] Four sources converge to "
        f"{expected:.1f} current"
    )


# ============================================================================
# SINGLE PATTERN
# ============================================================================

def run_pattern(
    gpu_connectome,
    mesh,
    pattern,
    verbose=True,
):
    simulator = GPUBrainMeshSimulator(
        gpu_connectome,
        mesh,
        device="cuda",
    )

    simulator.reset()

    simulator.set_input_pattern(
        pattern
    )

    destination_relay_history = []
    destination_voltage_history = []
    total_spikes_history = []
    source_spike_history = []

    start = time.perf_counter()

    for step in range(
        1,
        SIMULATION_STEPS + 1,
    ):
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

        source_spikes = tuple(
            int(
                spikes[
                    0,
                    brain_id
                ].item()
            )
            for brain_id in SOURCE_BRAINS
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

        source_spike_history.append(
            source_spikes
        )

        if verbose:
            print(
                f"Step {step:02d}: "
                f"sources={source_spikes} | "
                f"B99 V={destination_voltage:.4f} | "
                f"B99 relay spike="
                f"{int(destination_relay_spike)} | "
                f"total FlyWire spikes="
                f"{total_spikes}"
            )

        # Source stimulus exists for one timestep only.
        simulator.external_current.zero_()

    elapsed = (
        time.perf_counter()
        - start
    )

    output = int(
        max(destination_relay_history)
    )

    return {
        "pattern": tuple(pattern),
        "output": output,
        "destination_relay_history":
            destination_relay_history,
        "destination_voltage_history":
            destination_voltage_history,
        "total_spikes_history":
            total_spikes_history,
        "source_spike_history":
            source_spike_history,
        "elapsed": elapsed,
    }


# ============================================================================
# TRUTH TABLE
# ============================================================================

def expected_output(pattern):
    """
    Four-input unanimity function.

    Output = 1 iff all four bits are active.
    """

    return int(
        all(
            bool(bit)
            for bit in pattern
        )
    )


def run_truth_table(
    gpu_connectome,
    mesh,
):
    print()
    print("=" * 78)
    print("16-PATTERN DISTRIBUTED FOUR-INPUT COMPUTATION")
    print("=" * 78)

    print()
    print(
        "Input mapping:"
    )

    for label, brain in zip(
        ("A", "B", "C", "D"),
        SOURCE_BRAINS,
    ):
        print(
            f"  {label} -> Brain {brain}"
        )

    print(
        f"Output -> Brain {DESTINATION}"
    )

    print()
    print(
        "Expected function:"
    )

    print(
        "  output = 1 only when A=B=C=D=1"
    )

    print()
    print(
        f"IBI weight: {IBI_WEIGHT}"
    )

    print(
        f"LIF threshold: {V_THRESHOLD}"
    )

    print(
        "Four simultaneous sources: "
        f"{4 * IBI_WEIGHT:.1f} current"
    )

    patterns = list(
        product(
            (0, 1),
            repeat=4,
        )
    )

    results = {}

    for index, pattern in enumerate(
        patterns,
        start=1,
    ):
        print()
        print(
            "-" * 78
        )

        print(
            f"PATTERN {index:02d}/16: "
            f"A B C D = "
            f"{pattern}"
        )

        result = run_pattern(
            gpu_connectome,
            mesh,
            pattern,
            verbose=True,
        )

        results[pattern] = result

        observed = result["output"]
        expected = expected_output(
            pattern
        )

        print()
        print(
            f"Observed output: {observed}"
        )

        print(
            f"Expected output: {expected}"
        )

        assert observed == expected

        if expected == 1:
            print(
                "[PASS] All four distributed inputs "
                "generated the destination LIF spike"
            )
        else:
            print(
                "[PASS] Fewer than four inputs "
                "remained subthreshold"
            )

    print()
    print("=" * 78)
    print("DISTRIBUTED FOUR-INPUT TRUTH TABLE")
    print("=" * 78)

    print()
    print(
        " A  B  C  D | Expected | Observed"
    )

    print(
        "------------+----------+---------"
    )

    for pattern in patterns:
        result = results[
            pattern
        ]

        print(
            f" {pattern[0]}  "
            f"{pattern[1]}  "
            f"{pattern[2]}  "
            f"{pattern[3]} |"
            f"    {expected_output(pattern)}     |"
            f"    {result['output']}"
        )

    return results


# ============================================================================
# THRESHOLD VALIDATION
# ============================================================================

def validate_threshold_behavior(
    results,
):
    print()
    print("=" * 78)
    print("THRESHOLD BEHAVIOR VALIDATION")
    print("=" * 78)

    by_active_count = {}

    for pattern, result in results.items():
        count = sum(pattern)

        by_active_count.setdefault(
            count,
            [],
        ).append(
            result["output"]
        )

    for count in range(5):
        outputs = by_active_count[count]

        unique_outputs = sorted(
            set(outputs)
        )

        expected = (
            1
            if count == 4
            else 0
        )

        print(
            f"Active inputs={count}: "
            f"patterns={len(outputs)} | "
            f"outputs={unique_outputs}"
        )

        assert unique_outputs == [
            expected
        ]

    print(
        "[PASS] 0/1/2/3 active inputs are "
        "always subthreshold"
    )

    print(
        "[PASS] 4/4 active inputs always "
        "produce the destination spike"
    )


# ============================================================================
# DETERMINISTIC REPLAY
# ============================================================================

def run_replay_test(
    gpu_connectome,
    mesh,
):
    print()
    print("=" * 78)
    print("DETERMINISTIC FOUR-INPUT REPLAY")
    print("=" * 78)

    pattern = (
        1,
        1,
        1,
        1,
    )

    first = run_pattern(
        gpu_connectome,
        mesh,
        pattern,
        verbose=False,
    )

    second = run_pattern(
        gpu_connectome,
        mesh,
        pattern,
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

    assert (
        first["source_spike_history"]
        ==
        second["source_spike_history"]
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
        "[PASS] Source spike trajectory deterministic"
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

    free, total = (
        torch.cuda.mem_get_info()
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
        f"Free VRAM:         "
        f"{free / (1024 ** 3):.3f} GB"
    )

    print(
        f"Total VRAM:        "
        f"{total / (1024 ** 3):.3f} GB"
    )


# ============================================================================
# MAIN
# ============================================================================

def main():
    print()
    print("=" * 78)
    print("STAGE 6N-2 - FOUR-INPUT DISTRIBUTED FLYWIRE COMPUTATION")
    print("=" * 78)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required for Stage 6N-2."
        )

    print()
    print(
        f"GPU: {torch.cuda.get_device_name(0)}"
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
        f"Neurons/brain:            "
        f"{NEURONS_PER_BRAIN:,}"
    )

    print(
        f"Total simulated neurons:  "
        f"{TOTAL_NEURONS:,}"
    )

    print(
        f"IBI out-degree:           "
        f"{OUT_DEGREE}"
    )

    print(
        f"Brain-level IBI edges:    "
        f"{EXPECTED_BRAIN_EDGES}"
    )

    print(
        f"Source brains:            "
        + ", ".join(
            f"B{x}"
            for x in SOURCE_BRAINS
        )
    )

    print(
        f"Destination brain:        "
        f"B{DESTINATION}"
    )

    print(
        f"IBI weight:               "
        f"{IBI_WEIGHT}"
    )

    print(
        f"Simulation steps/pattern: "
        f"{SIMULATION_STEPS}"
    )

    print()
    print(
        "Computation:"
    )

    print(
        "  B0 + B25 + B50 + B75 -> B99"
    )

    print(
        "  Output spikes only when "
        "all four inputs are active"
    )

    # ----------------------------------------------------------------------
    # CONNECTOME
    # ----------------------------------------------------------------------

    connectome = build_full_connectome()

    # ----------------------------------------------------------------------
    # GPU CONNECTOME
    # ----------------------------------------------------------------------

    print()
    print("=" * 78)
    print("UPLOADING SIX-NT CONNECTOME TO GPU")
    print("=" * 78)

    gpu_connectome = GPUFlyWireConnectome(
        connectome,
        device="cuda",
    )

    torch.cuda.synchronize()

    free, total = (
        torch.cuda.mem_get_info()
    )

    print(
        f"GPU free after connectome upload: "
        f"{free / (1024 ** 3):.3f} GB / "
        f"{total / (1024 ** 3):.3f} GB"
    )

    # ----------------------------------------------------------------------
    # MESH
    # ----------------------------------------------------------------------

    mesh = FourInputBrainMesh(
        num_brains=NUM_BRAINS,
        out_degree=OUT_DEGREE,
        device="cuda",
    )

    validate_mesh(
        mesh
    )

    validate_direct_convergence(
        mesh
    )

    # ----------------------------------------------------------------------
    # ALL 16 INPUT COMBINATIONS
    # ----------------------------------------------------------------------

    results = run_truth_table(
        gpu_connectome,
        mesh,
    )

    # ----------------------------------------------------------------------
    # THRESHOLD CHECK
    # ----------------------------------------------------------------------

    validate_threshold_behavior(
        results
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

    assert (
        NEURONS_PER_BRAIN
        == 139_144
    )

    print(
        "[PASS] 139,144 neurons per brain"
    )

    assert (
        TOTAL_NEURONS
        == 13_914_400
    )

    print(
        "[PASS] 13,914,400 total simulated neurons"
    )

    assert (
        len(connectome.neuron_ids)
        == 139_144
    )

    print(
        "[PASS] Full FAFB population preserved"
    )

    total_edges = sum(
        connectome.matrices[nt].nnz
        for nt in NT_TYPES
    )

    assert (
        total_edges
        == 3_732_460
    )

    print(
        "[PASS] 3,732,460 unique NT-specific edges"
    )

    assert len(mesh.edges) == 800

    print(
        "[PASS] Exactly 800 engineered "
        "brain-level IBI edges"
    )

    for brain_id in range(
        NUM_BRAINS
    ):
        assert (
            len(
                mesh.outgoing_targets(
                    brain_id
                )
            )
            == 8
        )

    print(
        "[PASS] Exactly 8 outgoing IBI connections per brain"
    )

    for source in SOURCE_BRAINS:
        assert mesh.has_edge(
            source,
            DESTINATION,
        )

    print(
        "[PASS] Four designated sources converge on B99"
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
        "[PASS] Four-input distributed computation"
    )

    print(
        "[PASS] All 16 binary input combinations tested"
    )

    print(
        "[PASS] Actual destination LIF performs computation"
    )

    print(
        "[PASS] Threshold behavior validated"
    )

    print(
        "[PASS] No manual destination spike copying"
    )

    print(
        "[PASS] No forced destination spikes"
    )

    print(
        "[PASS] One-timestep source stimuli"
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
        "STAGE 6N-2 FOUR-INPUT DISTRIBUTED COMPUTATION: PASS"
    )
    print("=" * 78)

    print()
    print(
        "LOCKED STAGE 6N-2 ARCHITECTURE:"
    )

    print(
        f"  FlyWire neurons/brain:          "
        f"{NEURONS_PER_BRAIN:,}"
    )

    print(
        f"  Independent brain nodes:        "
        f"{NUM_BRAINS}"
    )

    print(
        f"  Total simulated neurons:        "
        f"{TOTAL_NEURONS:,}"
    )

    print(
        f"  IBI out-degree:                 "
        f"{OUT_DEGREE}"
    )

    print(
        f"  Total brain-level IBI edges:    "
        f"{EXPECTED_BRAIN_EDGES}"
    )

    print(
        "  Source brains:                  "
        "B0 / B25 / B50 / B75"
    )

    print(
        f"  Destination brain:              "
        f"B{DESTINATION}"
    )

    print(
        f"  IBI weight:                     "
        f"{IBI_WEIGHT}"
    )

    print(
        "  Input combinations tested:      16"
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
        "  Biological logic-gate claim:    NO"
    )

    print(
        "  IBI remains engineered:         YES"
    )

    print()
    print(
        "STAGE 6N-2 COMPLETE"
    )

    # Cleanup
    del gpu_connectome
    del mesh
    del connectome

    gc.collect()

    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()