"""
STAGE 6N-6
DISTRIBUTED BOOLEAN CIRCUIT SCALING

Scale an engineered NAND circuit across:

    2 -> 4 -> 8 -> 16 -> 32 -> 64 NAND gates

Architecture
------------
Each node is a COMPLETE simulated FlyWire FAFB brain.

One logical NAND gate uses ONE brain node and several relay channels:

    channel 0 = NAND output
    channel 1 = delayed input A
    channel 2 = delayed input B
    channel 3 = coincidence detector
    channel 4 = bias-delay neuron

Inputs are hosted in separate full-brain input-bank nodes.

The circuit therefore scales without dedicating multiple full brains
to every auxiliary Boolean operation.

Scientific boundary
-------------------
This is an engineered distributed computational architecture.

It uses:
    - real FlyWire FAFB internal connectivity
    - real NT-specific GPU sparse propagation
    - GPU LIF dynamics
    - engineered channel-level IBI
    - engineered Boolean timing

It does NOT claim that the biological fly connectome contains NAND
circuits or that the biological brain performs this computation.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch

from connectome.full_nt_connectome import FullFAFBNTConnectome


# ============================================================================
# CONFIGURATION
# ============================================================================

NUM_BRAINS = 100
NEURONS_PER_BRAIN = 139_144
TOTAL_NEURONS = NUM_BRAINS * NEURONS_PER_BRAIN

RELAY_CHANNELS_PER_BRAIN = 100

# Maximum number of functional outgoing IBI edges from one brain.
# Input banks use at most 4 active input channels.
# Each input channel has at most 2 outgoing edges.
MAX_FUNCTIONAL_OUT_PER_BRAIN = 8

SOURCE_CURRENT = 100.0

# NAND timing:
#
# t1: input sources spike
# t2: delay/coincidence/bias neurons spike
# t3: NAND output computation
#
# Maximum circuit depth for 64 NAND gates is small, but we allow
# sufficient headroom.
SIM_STEPS = 25

RANDOM_SEED = 20260915

CIRCUIT_SIZES = [
    2,
    4,
    8,
    16,
    32,
    64,
]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================================
# EXACT STAGE 4D PARAMETERS
# ============================================================================

ACH_GAIN = 0.001
GLUT_GAIN = 0.001
GABA_GAIN = 0.001

TAU_M = 20.0
THRESHOLD = 1.0
RESET = 0.0
REFRACTORY = 2
DT = 1.0
R = 1.0

NT_TYPES = (
    "ACH",
    "GABA",
    "GLUT",
    "DA",
    "SER",
    "OCT",
)

NT_TAUS = {
    "ACH": 5.0,
    "GABA": 10.0,
    "GLUT": 5.0,
    "DA": 100.0,
    "SER": 100.0,
    "OCT": 100.0,
}


# ============================================================================
# CHANNEL ADDRESSING
# ============================================================================

def channel_id(
    brain: int,
    local_channel: int,
) -> int:

    if not 0 <= brain < NUM_BRAINS:
        raise ValueError(
            f"Invalid brain: {brain}"
        )

    if not 0 <= local_channel < RELAY_CHANNELS_PER_BRAIN:
        raise ValueError(
            f"Invalid local channel: {local_channel}"
        )

    return (
        brain * RELAY_CHANNELS_PER_BRAIN
        + local_channel
    )


def channel_brain(
    channel: int,
) -> int:

    return (
        channel
        // RELAY_CHANNELS_PER_BRAIN
    )


def channel_local(
    channel: int,
) -> int:

    return (
        channel
        % RELAY_CHANNELS_PER_BRAIN
    )


# ============================================================================
# DATA STRUCTURES
# ============================================================================

@dataclass
class NANDGate:

    gate_id: int

    brain: int

    input_a: int
    input_b: int

    delay_a: int
    delay_b: int

    coincidence: int
    bias_delay: int

    bias_source: int

    output: int

    depth: int


@dataclass
class ScalingCircuit:

    size: int

    gates: List[NANDGate]

    input_channels: List[int]

    output_channel: int

    output_brain: int

    depth: int

    used_brains: List[int]

    functional_edges: List[
        Tuple[int, int, float]
    ]


# ============================================================================
# GPU CONNECTOME
# ============================================================================

class GPUConnectome:

    def __init__(
        self,
        connectome,
    ):

        if DEVICE != "cuda":
            raise RuntimeError(
                "Stage 6N-6 requires CUDA."
            )

        self.connectome = connectome

        self.matrices: Dict[
            str,
            torch.Tensor,
        ] = {}

        for nt in NT_TYPES:

            csr = connectome.matrices[nt]

            crow = torch.as_tensor(
                csr.indptr,
                dtype=torch.int64,
                device=DEVICE,
            )

            col = torch.as_tensor(
                csr.indices,
                dtype=torch.int64,
                device=DEVICE,
            )

            values = torch.as_tensor(
                csr.data,
                dtype=torch.float32,
                device=DEVICE,
            )

            # Sparse CSR tensors must NOT use .coalesce().
            self.matrices[nt] = (
                torch.sparse_csr_tensor(
                    crow,
                    col,
                    values,
                    size=csr.shape,
                    device=DEVICE,
                )
            )

        torch.cuda.synchronize()

    @torch.no_grad()
    def propagate(
        self,
        spikes: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:

        outputs = {}

        for nt in NT_TYPES:

            outputs[nt] = torch.sparse.mm(
                self.matrices[nt],
                spikes,
            )

        return outputs


# ============================================================================
# GPU FLYWIRE BRAINS
# ============================================================================

class GPUFlyWireBrains:

    def __init__(
        self,
        gpu_connectome: GPUConnectome,
    ):

        self.connectome = gpu_connectome

        self.v = torch.zeros(
            (
                NEURONS_PER_BRAIN,
                NUM_BRAINS,
            ),
            dtype=torch.float32,
            device=DEVICE,
        )

        self.refractory = torch.zeros(
            (
                NEURONS_PER_BRAIN,
                NUM_BRAINS,
            ),
            dtype=torch.int32,
            device=DEVICE,
        )

        self.spikes = torch.zeros(
            (
                NEURONS_PER_BRAIN,
                NUM_BRAINS,
            ),
            dtype=torch.float32,
            device=DEVICE,
        )

        self.synaptic = {
            nt: torch.zeros(
                (
                    NEURONS_PER_BRAIN,
                    NUM_BRAINS,
                ),
                dtype=torch.float32,
                device=DEVICE,
            )
            for nt in NT_TYPES
        }

    def reset(self):

        self.v.zero_()
        self.refractory.zero_()
        self.spikes.zero_()

        for state in self.synaptic.values():
            state.zero_()

    @torch.no_grad()
    def step(
        self,
        external_current: torch.Tensor,
        ibi_current: torch.Tensor,
    ):

        propagated = (
            self.connectome.propagate(
                self.spikes
            )
        )

        for nt in NT_TYPES:

            decay = math.exp(
                -DT / NT_TAUS[nt]
            )

            self.synaptic[nt].mul_(
                decay
            )

            self.synaptic[nt].add_(
                propagated[nt]
            )

        current = (
            ACH_GAIN
            * self.synaptic["ACH"]
            +
            GLUT_GAIN
            * self.synaptic["GLUT"]
            -
            GABA_GAIN
            * self.synaptic["GABA"]
        )

        current = (
            current
            + external_current
            + ibi_current
        )

        was_refractory = (
            self.refractory > 0
        )

        self.refractory.sub_(
            was_refractory.to(
                torch.int32
            )
        )

        dv = (
            DT / TAU_M
        ) * (
            -self.v
            + R * current
        )

        self.v.add_(dv)

        self.v.masked_fill_(
            was_refractory,
            RESET,
        )

        new_spikes = (
            self.v >= THRESHOLD
        )

        self.v.masked_fill_(
            new_spikes,
            RESET,
        )

        self.refractory.masked_fill_(
            new_spikes,
            REFRACTORY,
        )

        self.spikes = (
            new_spikes.to(
                torch.float32
            )
        )

        return self.spikes


# ============================================================================
# CHANNEL-LEVEL GPU IBI
# ============================================================================

class GPUIBIChannelMesh:

    def __init__(
        self,
        edges: List[
            Tuple[int, int, float]
        ],
    ):

        rows = []
        cols = []
        values = []

        for source, target, weight in edges:

            rows.append(target)
            cols.append(source)
            values.append(weight)

        indices = torch.tensor(
            [
                rows,
                cols,
            ],
            dtype=torch.int64,
            device=DEVICE,
        )

        values_tensor = torch.tensor(
            values,
            dtype=torch.float32,
            device=DEVICE,
        )

        self.matrix = (
            torch.sparse_coo_tensor(
                indices,
                values_tensor,
                size=(
                    NUM_BRAINS
                    * RELAY_CHANNELS_PER_BRAIN,
                    NUM_BRAINS
                    * RELAY_CHANNELS_PER_BRAIN,
                ),
                device=DEVICE,
            )
            .coalesce()
        )

    @torch.no_grad()
    def route(
        self,
        relay_spikes: torch.Tensor,
    ):

        return torch.sparse.mm(
            self.matrix,
            relay_spikes.reshape(
                -1,
                1,
            ),
        ).reshape(-1)


# ============================================================================
# INPUT-BANK ALLOCATION
# ============================================================================

def allocate_input_channels(
    num_inputs: int,
    used_gate_brains: List[int],
) -> List[int]:

    """
    Allocate at most FOUR input channels per input brain.

    Each input channel has two functional outgoing edges:

        input -> delay
        input -> coincidence

    Therefore:

        4 channels × 2 edges = 8 edges/brain

    which preserves the engineered per-brain functional fanout bound.
    """

    free_brains = [
        b
        for b in range(NUM_BRAINS)
        if b not in used_gate_brains
    ]

    channels = []

    capacity = 4

    required_brains = math.ceil(
        num_inputs / capacity
    )

    if required_brains > len(free_brains):

        raise RuntimeError(
            "Not enough brain nodes for input banks."
        )

    for i in range(num_inputs):

        bank_index = (
            i // capacity
        )

        local_slot = (
            i % capacity
        )

        brain = free_brains[
            bank_index
        ]

        local_channel = local_slot

        channels.append(
            channel_id(
                brain,
                local_channel,
            )
        )

    return channels


# ============================================================================
# BIAS SOURCE ALLOCATION
# ============================================================================

def allocate_bias_sources(
    num_gates: int,
    gate_brains: List[int],
    input_channels: List[int],
) -> List[int]:

    """
    Bias sources are hosted in free brains.

    One bias source channel can drive at most eight gates.

    Each bias source therefore has <= 8 outgoing IBI edges.
    """

    occupied_brains = set(
        gate_brains
    )

    occupied_brains.update(
        channel_brain(c)
        for c in input_channels
    )

    free_brains = [
        b
        for b in range(NUM_BRAINS)
        if b not in occupied_brains
    ]

    required = math.ceil(
        num_gates / 8
    )

    if required > len(free_brains):

        raise RuntimeError(
            "Not enough free brain nodes for bias sources."
        )

    sources = []

    for i in range(required):

        brain = free_brains[i]

        local_channel = (
            50 + i
        )

        sources.append(
            channel_id(
                brain,
                local_channel,
            )
        )

    return sources


# ============================================================================
# BUILD NAND TREE
# ============================================================================

def build_scaling_circuit(
    size: int,
) -> ScalingCircuit:

    if size not in CIRCUIT_SIZES:

        raise ValueError(
            f"Unsupported circuit size: {size}"
        )

    # --------------------------------------------------------------
    # One complete FlyWire brain per NAND gate.
    # --------------------------------------------------------------

    gate_brains = list(
        range(size)
    )

    # --------------------------------------------------------------
    # size NAND gates require size+1 leaves.
    # --------------------------------------------------------------

    num_inputs = (
        size + 1
    )

    # --------------------------------------------------------------
    # Input banks.
    # --------------------------------------------------------------

    input_channels = (
        allocate_input_channels(
            num_inputs,
            gate_brains,
        )
    )

    # --------------------------------------------------------------
    # Bias source brains.
    # --------------------------------------------------------------

    bias_sources = (
        allocate_bias_sources(
            size,
            gate_brains,
            input_channels,
        )
    )

    # --------------------------------------------------------------
    # Build tree level-by-level.
    # --------------------------------------------------------------

    current = input_channels[:]

    gates = []

    gate_index = 0
    depth = 0

    while len(current) > 1:

        depth += 1

        next_level = []

        i = 0

        while i + 1 < len(current):

            input_a = current[i]
            input_b = current[i + 1]

            brain = gate_brains[
                gate_index
            ]

            output = channel_id(
                brain,
                0,
            )

            delay_a = channel_id(
                brain,
                1,
            )

            delay_b = channel_id(
                brain,
                2,
            )

            coincidence = channel_id(
                brain,
                3,
            )

            bias_delay = channel_id(
                brain,
                4,
            )

            bias_source = (
                bias_sources[
                    gate_index // 8
                ]
            )

            gate = NANDGate(
                gate_id=gate_index,
                brain=brain,
                input_a=input_a,
                input_b=input_b,
                delay_a=delay_a,
                delay_b=delay_b,
                coincidence=coincidence,
                bias_delay=bias_delay,
                bias_source=bias_source,
                output=output,
                depth=depth,
            )

            gates.append(
                gate
            )

            next_level.append(
                output
            )

            gate_index += 1
            i += 2

        # Odd carry.
        if i < len(current):

            next_level.append(
                current[i]
            )

        current = next_level

    output_channel = current[0]

    output_brain = channel_brain(
        output_channel
    )

    used_brains = sorted(
        set(
            gate_brains
            +
            [
                channel_brain(c)
                for c in input_channels
            ]
            +
            [
                channel_brain(
                    c
                )
                for c in bias_sources
            ]
        )
    )

    functional_edges = (
        build_functional_edges(
            gates
        )
    )

    return ScalingCircuit(
        size=size,
        gates=gates,
        input_channels=input_channels,
        output_channel=output_channel,
        output_brain=output_brain,
        depth=depth,
        used_brains=used_brains,
        functional_edges=functional_edges,
    )


# ============================================================================
# FUNCTIONAL IBI
# ============================================================================

def build_functional_edges(
    gates: List[NANDGate],
) -> List[
    Tuple[int, int, float]
]:

    edges = []

    for gate in gates:

        # ----------------------------------------------------------
        # Input -> delay neurons.
        # ----------------------------------------------------------

        edges.append(
            (
                gate.input_a,
                gate.delay_a,
                +20.0,
            )
        )

        edges.append(
            (
                gate.input_b,
                gate.delay_b,
                +20.0,
            )
        )

        # ----------------------------------------------------------
        # Input -> coincidence detector.
        # ----------------------------------------------------------

        edges.append(
            (
                gate.input_a,
                gate.coincidence,
                +10.0,
            )
        )

        edges.append(
            (
                gate.input_b,
                gate.coincidence,
                +10.0,
            )
        )

        # ----------------------------------------------------------
        # Delayed input -> output.
        # ----------------------------------------------------------

        edges.append(
            (
                gate.delay_a,
                gate.output,
                +20.0,
            )
        )

        edges.append(
            (
                gate.delay_b,
                gate.output,
                +20.0,
            )
        )

        # ----------------------------------------------------------
        # Bias source -> bias delay.
        # ----------------------------------------------------------

        edges.append(
            (
                gate.bias_source,
                gate.bias_delay,
                +20.0,
            )
        )

        # ----------------------------------------------------------
        # Bias delay -> output.
        # ----------------------------------------------------------

        edges.append(
            (
                gate.bias_delay,
                gate.output,
                +20.0,
            )
        )

        # ----------------------------------------------------------
        # Coincidence -> output inhibition.
        # ----------------------------------------------------------

        edges.append(
            (
                gate.coincidence,
                gate.output,
                -60.0,
            )
        )

    return edges


# ============================================================================
# VALIDATE FUNCTIONAL FANOUT
# ============================================================================

def validate_functional_fanout(
    edges: List[
        Tuple[int, int, float]
    ],
):

    counts = {
        brain: 0
        for brain in range(NUM_BRAINS)
    }

    for source, _, _ in edges:

        brain = channel_brain(
            source
        )

        counts[brain] += 1

    violations = {
        brain: count
        for brain, count
        in counts.items()
        if count
        > MAX_FUNCTIONAL_OUT_PER_BRAIN
    }

    if violations:

        raise RuntimeError(
            "Functional IBI fanout exceeded "
            f"{MAX_FUNCTIONAL_OUT_PER_BRAIN}: "
            f"{violations}"
        )

    return counts


# ============================================================================
# RUN ONE CIRCUIT
# ============================================================================

def run_circuit(
    circuit: ScalingCircuit,
    gpu_connectome: GPUConnectome,
    input_pattern: Tuple[int, ...],
):

    validate_functional_fanout(
        circuit.functional_edges
    )

    mesh = GPUIBIChannelMesh(
        circuit.functional_edges
    )

    brains = GPUFlyWireBrains(
        gpu_connectome
    )

    brains.reset()

    external = torch.zeros(
        (
            NEURONS_PER_BRAIN,
            NUM_BRAINS,
        ),
        dtype=torch.float32,
        device=DEVICE,
    )

    # --------------------------------------------------------------
    # Input spikes at t1.
    # --------------------------------------------------------------

    for value, channel in zip(
        input_pattern,
        circuit.input_channels,
    ):

        if value:

            brain = channel_brain(
                channel
            )

            local = channel_local(
                channel
            )

            external[
                local,
                brain
            ] = SOURCE_CURRENT

    # --------------------------------------------------------------
    # Bias source spikes at t1.
    #
    # Every gate receives its bias through a dedicated delay path.
    # --------------------------------------------------------------

    bias_sources = sorted(
        set(
            gate.bias_source
            for gate in circuit.gates
        )
    )

    for channel in bias_sources:

        brain = channel_brain(
            channel
        )

        local = channel_local(
            channel
        )

        external[
            local,
            brain
        ] = SOURCE_CURRENT

    pending_ibi = torch.zeros(
        NUM_BRAINS
        * RELAY_CHANNELS_PER_BRAIN,
        dtype=torch.float32,
        device=DEVICE,
    )

    total_spikes = 0

    output_history = []

    if DEVICE == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()

    # --------------------------------------------------------------
    # Simulation.
    # --------------------------------------------------------------

    for step in range(
        1,
        SIM_STEPS + 1,
    ):

        if step == 1:

            current_external = (
                external
            )

        else:

            current_external = (
                torch.zeros_like(
                    external
                )
            )

        ibi_current = torch.zeros_like(
            external
        )

        nonzero = torch.nonzero(
            pending_ibi,
            as_tuple=False,
        ).flatten()

        for channel in nonzero.tolist():

            value = pending_ibi[
                channel
            ]

            brain = channel_brain(
                channel
            )

            local = channel_local(
                channel
            )

            ibi_current[
                local,
                brain
            ] = value

        spikes = brains.step(
            external_current=current_external,
            ibi_current=ibi_current,
        )

        relay_spikes = torch.zeros(
            NUM_BRAINS
            * RELAY_CHANNELS_PER_BRAIN,
            dtype=torch.float32,
            device=DEVICE,
        )

        for brain in range(
            NUM_BRAINS
        ):

            start_channel = (
                brain
                * RELAY_CHANNELS_PER_BRAIN
            )

            end_channel = (
                (
                    brain + 1
                )
                * RELAY_CHANNELS_PER_BRAIN
            )

            relay_spikes[
                start_channel:end_channel
            ] = spikes[
                :RELAY_CHANNELS_PER_BRAIN,
                brain
            ]

        pending_ibi = mesh.route(
            relay_spikes
        )

        total_spikes += int(
            spikes.sum().item()
        )

        output_history.append(
            int(
                spikes[
                    channel_local(
                        circuit.output_channel
                    ),
                    channel_brain(
                        circuit.output_channel
                    )
                ].item()
            )
        )

    if DEVICE == "cuda":
        torch.cuda.synchronize()

    elapsed = (
        time.perf_counter()
        - start
    )

    avg_ms = (
        elapsed
        / SIM_STEPS
        * 1000.0
    )

    # --------------------------------------------------------------
    # Deterministic replay.
    # --------------------------------------------------------------

    brains.reset()
    pending_ibi.zero_()

    replay_output = []

    for step in range(
        1,
        SIM_STEPS + 1,
    ):

        if step == 1:

            current_external = (
                external
            )

        else:

            current_external = (
                torch.zeros_like(
                    external
                )
            )

        ibi_current = torch.zeros_like(
            external
        )

        nonzero = torch.nonzero(
            pending_ibi,
            as_tuple=False,
        ).flatten()

        for channel in nonzero.tolist():

            value = pending_ibi[
                channel
            ]

            brain = channel_brain(
                channel
            )

            local = channel_local(
                channel
            )

            ibi_current[
                local,
                brain
            ] = value

        spikes = brains.step(
            external_current=current_external,
            ibi_current=ibi_current,
        )

        relay_spikes = torch.zeros(
            NUM_BRAINS
            * RELAY_CHANNELS_PER_BRAIN,
            dtype=torch.float32,
            device=DEVICE,
        )

        for brain in range(
            NUM_BRAINS
        ):

            start_channel = (
                brain
                * RELAY_CHANNELS_PER_BRAIN
            )

            end_channel = (
                (
                    brain + 1
                )
                * RELAY_CHANNELS_PER_BRAIN
            )

            relay_spikes[
                start_channel:end_channel
            ] = spikes[
                :RELAY_CHANNELS_PER_BRAIN,
                brain
            ]

        pending_ibi = mesh.route(
            relay_spikes
        )

        replay_output.append(
            int(
                spikes[
                    channel_local(
                        circuit.output_channel
                    ),
                    channel_brain(
                        circuit.output_channel
                    )
                ].item()
            )
        )

    deterministic = (
        output_history
        == replay_output
    )

    return {
        "functional_edges":
            len(
                circuit.functional_edges
            ),

        "total_spikes":
            total_spikes,

        "output_history":
            output_history,

        "avg_ms":
            avg_ms,

        "deterministic":
            deterministic,
    }


# ============================================================================
# SOFTWARE NAND REFERENCE
# ============================================================================

def evaluate_circuit_software(
    circuit: ScalingCircuit,
    input_pattern: Tuple[int, ...],
) -> int:

    values = {
        channel: value
        for channel, value
        in zip(
            circuit.input_channels,
            input_pattern,
        )
    }

    for gate in circuit.gates:

        a = values[
            gate.input_a
        ]

        b = values[
            gate.input_b
        ]

        result = int(
            not (
                bool(a)
                and bool(b)
            )
        )

        values[
            gate.output
        ] = result

    return values[
        circuit.output_channel
    ]


# ============================================================================
# REPRESENTATIVE PATTERNS
# ============================================================================

def generate_patterns(
    circuit: ScalingCircuit,
) -> List[
    Tuple[int, ...]
]:

    n = len(
        circuit.input_channels
    )

    patterns = []

    # All zero.
    patterns.append(
        tuple(
            0
            for _ in range(n)
        )
    )

    # All one.
    patterns.append(
        tuple(
            1
            for _ in range(n)
        )
    )

    # Alternating.
    patterns.append(
        tuple(
            i % 2
            for i in range(n)
        )
    )

    # Reverse alternating.
    patterns.append(
        tuple(
            1 - (i % 2)
            for i in range(n)
        )
    )

    # First active.
    patterns.append(
        tuple(
            1 if i == 0 else 0
            for i in range(n)
        )
    )

    # Last active.
    patterns.append(
        tuple(
            1 if i == n - 1 else 0
            for i in range(n)
        )
    )

    # Middle active.
    middle = n // 2

    patterns.append(
        tuple(
            1 if i == middle else 0
            for i in range(n)
        )
    )

    return patterns


# ============================================================================
# MAIN
# ============================================================================

def main():

    print("=" * 78)
    print(
        "STAGE 6N-6 "
        "DISTRIBUTED BOOLEAN CIRCUIT SCALING"
    )
    print("=" * 78)

    if DEVICE != "cuda":

        raise RuntimeError(
            "CUDA GPU required."
        )

    # --------------------------------------------------------------
    # Determinism.
    # --------------------------------------------------------------

    np.random.seed(
        RANDOM_SEED
    )

    torch.manual_seed(
        RANDOM_SEED
    )

    torch.cuda.manual_seed_all(
        RANDOM_SEED
    )

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    print()
    print("GPU")
    print("-" * 78)

    print(
        f"GPU: "
        f"{torch.cuda.get_device_name(0)}"
    )

    print(
        f"PyTorch: "
        f"{torch.__version__}"
    )

    print(
        f"CUDA: "
        f"{torch.version.cuda}"
    )

    # --------------------------------------------------------------
    # Architecture.
    # --------------------------------------------------------------

    print()
    print("ARCHITECTURE")
    print("-" * 78)

    print(
        f"Brain nodes available:    "
        f"{NUM_BRAINS}"
    )

    print(
        f"Neurons / brain:          "
        f"{NEURONS_PER_BRAIN:,}"
    )

    print(
        f"Total neurons:            "
        f"{TOTAL_NEURONS:,}"
    )

    print(
        f"Relay channels / brain:  "
        f"{RELAY_CHANNELS_PER_BRAIN}"
    )

    print(
        "One full FlyWire brain / NAND gate: YES"
    )

    print(
        "Channel-level GPU IBI:   YES"
    )

    print(
        "GPU LIF:                  YES"
    )

    # --------------------------------------------------------------
    # Load FAFB.
    # --------------------------------------------------------------

    print()
    print(
        "LOADING FULL FAFB CONNECTOME"
    )
    print("-" * 78)

    connection_file = (
        "data/flywire_test/"
        "connections_princeton.download"
    )

    cell_type_file = (
        "data/flywire_test/"
        "consolidated_cell_types.download"
    )

    connectome = FullFAFBNTConnectome(
        connection_file,
        cell_type_file,
    )

    connectome.build()

    population = len(
        connectome.neuron_ids
    )

    unique_edges = sum(
        matrix.nnz
        for matrix
        in connectome.matrices.values()
    )

    print(
        f"FAFB population:         "
        f"{population:,}"
    )

    print(
        f"Unique NT edges:         "
        f"{unique_edges:,}"
    )

    assert population == 139_144

    assert unique_edges == 3_732_460

    print(
        "[PASS] Full FAFB population"
    )

    print(
        "[PASS] 3,732,460 NT-specific edges"
    )

    # --------------------------------------------------------------
    # GPU sparse connectome.
    # --------------------------------------------------------------

    print()
    print(
        "CONVERTING SIX NT MATRICES TO GPU"
    )
    print("-" * 78)

    torch.cuda.reset_peak_memory_stats()

    gpu_connectome = GPUConnectome(
        connectome
    )

    print(
        "[PASS] Six NT matrices resident on GPU"
    )

    # --------------------------------------------------------------
    # Scaling loop.
    # --------------------------------------------------------------

    results = []

    for size in CIRCUIT_SIZES:

        circuit = build_scaling_circuit(
            size
        )

        validate_functional_fanout(
            circuit.functional_edges
        )

        print()
        print("=" * 78)
        print(
            f"CIRCUIT: {size} NAND GATES"
        )
        print("=" * 78)

        print(
            f"Input leaves:             "
            f"{len(circuit.input_channels)}"
        )

        print(
            f"Used brains:              "
            f"{len(circuit.used_brains)}"
        )

        print(
            f"Circuit depth:            "
            f"{circuit.depth}"
        )

        print(
            f"Output brain:             "
            f"B{circuit.output_brain}"
        )

        print(
            f"Functional IBI edges:     "
            f"{len(circuit.functional_edges)}"
        )

        print(
            f"Maximum functional "
            f"brain fanout:             "
            f"{MAX_FUNCTIONAL_OUT_PER_BRAIN}"
        )

        assert (
            len(circuit.used_brains)
            <= NUM_BRAINS
        )

        assert (
            len(circuit.functional_edges)
            <= 800
        )

        # ----------------------------------------------------------
        # Test representative patterns.
        # ----------------------------------------------------------

        patterns = generate_patterns(
            circuit
        )

        correct = 0
        total_spikes = 0
        total_ms = 0.0

        for pattern_index, pattern in enumerate(
            patterns,
            start=1,
        ):

            expected = (
                evaluate_circuit_software(
                    circuit,
                    pattern,
                )
            )

            result = run_circuit(
                circuit,
                gpu_connectome,
                pattern,
            )

            observed = int(
                any(
                    result[
                        "output_history"
                    ]
                )
            )

            if observed != expected:

                print()
                print(
                    "BOOLEAN MISMATCH"
                )

                print(
                    f"Pattern:   {pattern}"
                )

                print(
                    f"Expected:  {expected}"
                )

                print(
                    f"Observed:  {observed}"
                )

                print(
                    "Trajectory:"
                )

                print(
                    result[
                        "output_history"
                    ]
                )

                raise AssertionError(
                    f"Boolean mismatch at "
                    f"{size}-gate scale."
                )

            if not result[
                "deterministic"
            ]:

                raise AssertionError(
                    f"Deterministic replay failed "
                    f"at {size}-gate scale."
                )

            correct += 1

            total_spikes += (
                result[
                    "total_spikes"
                ]
            )

            total_ms += (
                result[
                    "avg_ms"
                ]
            )

        mean_ms = (
            total_ms
            / len(patterns)
        )

        print()
        print(
            "SCALING RESULT"
        )
        print("-" * 78)

        print(
            f"Patterns tested:          "
            f"{len(patterns)}"
        )

        print(
            f"Patterns correct:         "
            f"{correct}/{len(patterns)}"
        )

        print(
            f"Pattern spike total:      "
            f"{total_spikes}"
        )

        print(
            f"Average GPU timestep:     "
            f"{mean_ms:.4f} ms"
        )

        print(
            "Deterministic replay:      PASS"
        )

        results.append(
            {
                "size": size,
                "brains": len(
                    circuit.used_brains
                ),
                "depth": circuit.depth,
                "functional_edges":
                    len(
                        circuit.functional_edges
                    ),
                "patterns":
                    len(patterns),
                "spikes":
                    total_spikes,
                "avg_ms":
                    mean_ms,
            }
        )

    # --------------------------------------------------------------
    # Scaling table.
    # --------------------------------------------------------------

    print()
    print("=" * 78)
    print(
        "DISTRIBUTED BOOLEAN SCALING TABLE"
    )
    print("=" * 78)

    print(
        " Gates | Brains | Depth | "
        "IBI edges | Patterns | Spikes | Avg ms"
    )

    print(
        "-------+--------+-------+"
        "-----------+----------+--------+--------"
    )

    for result in results:

        print(
            f"{result['size']:6d} | "
            f"{result['brains']:6d} | "
            f"{result['depth']:5d} | "
            f"{result['functional_edges']:9d} | "
            f"{result['patterns']:8d} | "
            f"{result['spikes']:6d} | "
            f"{result['avg_ms']:7.3f}"
        )

    # --------------------------------------------------------------
    # Architecture validation.
    # --------------------------------------------------------------

    print()
    print("=" * 78)
    print(
        "ARCHITECTURE VALIDATION"
    )
    print("=" * 78)

    assert NUM_BRAINS == 100

    print(
        "[PASS] 100 brain-node capacity"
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
        population
        == 139_144
    )

    print(
        "[PASS] Full FAFB population preserved"
    )

    assert (
        unique_edges
        == 3_732_460
    )

    print(
        "[PASS] 3,732,460 unique NT-specific edges"
    )

    assert all(
        result["brains"]
        <= NUM_BRAINS
        for result in results
    )

    print(
        "[PASS] Every scaling circuit fits within 100 brains"
    )

    assert all(
        result["functional_edges"]
        <= 800
        for result in results
    )

    print(
        "[PASS] Every circuit fits within 800 functional IBI edges"
    )

    assert all(
        result["patterns"] > 0
        for result in results
    )

    print(
        "[PASS] Representative Boolean validation at every scale"
    )

    assert (
        results[-1]["size"]
        == 64
    )

    print(
        "[PASS] 64-NAND circuit reached"
    )

    # --------------------------------------------------------------
    # GPU memory.
    # --------------------------------------------------------------

    print()
    print("=" * 78)
    print(
        "GPU MEMORY REPORT"
    )
    print("=" * 78)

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

    free_gb = (
        free
        / (1024 ** 3)
    )

    total_gb = (
        total
        / (1024 ** 3)
    )

    print(
        f"Current allocated:        "
        f"{allocated:.3f} GB"
    )

    print(
        f"Current reserved:         "
        f"{reserved:.3f} GB"
    )

    print(
        f"Peak allocated:           "
        f"{peak:.3f} GB"
    )

    print(
        f"Free VRAM:                "
        f"{free_gb:.3f} GB"
    )

    print(
        f"Total VRAM:               "
        f"{total_gb:.3f} GB"
    )

    # --------------------------------------------------------------
    # Scientific boundary.
    # --------------------------------------------------------------

    print()
    print("=" * 78)
    print(
        "SCIENTIFIC BOUNDARY"
    )
    print("=" * 78)

    print(
        "Each node is a complete independent "
        "simulation of the FlyWire FAFB connectome."
    )

    print(
        "Each NAND operation is engineered using "
        "LIF threshold dynamics and channel-level IBI."
    )

    print(
        "The internal FlyWire connectome is real "
        "FlyWire-derived data."
    )

    print(
        "The inter-brain communication topology and "
        "Boolean timing are engineered."
    )

    print(
        "This does NOT demonstrate biological NAND "
        "circuits in the fly connectome."
    )

    # --------------------------------------------------------------
    # Final.
    # --------------------------------------------------------------

    print()
    print("=" * 78)
    print(
        "STAGE 6N-6 "
        "DISTRIBUTED BOOLEAN CIRCUIT SCALING: PASS"
    )
    print("=" * 78)

    print()
    print(
        "STAGE 6N-6 COMPLETE"
    )


if __name__ == "__main__":
    main()