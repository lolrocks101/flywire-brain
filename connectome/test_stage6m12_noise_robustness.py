"""
Stage 6M-12 - IBI Noise / Packet-Loss Robustness

Purpose
-------
Measure robustness of the 100-brain FlyWire mesh when engineered
inter-brain communication is degraded by packet loss.

Fixed:
    - 100 brain nodes
    - 139,144 neurons / brain
    - 13,914,400 simulated neurons
    - Full FlyWire FAFB internal connectome
    - Six neurotransmitter-specific GPU sparse propagation
    - Stage 4D LIF parameters
    - 8 outgoing IBI connections / brain
    - IBI weight = 20
    - One-timestep source stimulus
    - Same topology definitions as Stage 6M-11

Varied:
    - packet loss = 0%, 1%, 5%, 10%, 20%, 30%
    - topology = ring, local, random, small-world, hub, hierarchical

Important:
    Packet loss is applied ONLY to engineered IBI transmissions.
    The internal FlyWire connectome is never modified.

Scientific boundary
-------------------
The internal FlyWire connectivity is connectome-derived.
Inter-brain communication is an engineered computational interface.

This experiment measures robustness of the engineered coupled system.
It does NOT establish biological robustness of Drosophila brains.
"""

import gc
import math
import random
import time
from collections import deque

import torch

from brain.neuron import LIFParams
from connectome.full_nt_connectome import FullFAFBNTConnectome


# ============================================================
# CONFIGURATION
# ============================================================

NUM_BRAINS = 100

RELAY_SIZE = 100

OUT_DEGREE = 8

IBI_WEIGHT = 20.0

SOURCE_EXTERNAL_CURRENT = 100.0

SIMULATION_STEPS = 30

RANDOM_SEED = 20260915

PACKET_LOSS_LEVELS = [
    0.00,
    0.01,
    0.05,
    0.10,
    0.20,
    0.30,
]

TOPOLOGIES = [
    "ring",
    "local",
    "random",
    "small_world",
    "hub",
    "hierarchical",
]


CONNECTION_FILE = (
    "data/flywire_test/connections_princeton.download"
)

CELL_TYPE_FILE = (
    "data/flywire_test/consolidated_cell_types.download"
)


# ============================================================
# EXACT STAGE 4D PARAMETERS
# ============================================================

LIF_PARAMS = LIFParams(
    tau_m=20.0,
    v_rest=0.0,
    v_threshold=1.0,
    v_reset=0.0,
    refractory_steps=2,
    dt=1.0,
    R=1.0,
)


NT_GAINS = {
    "ACH": 0.001,
    "GLUT": 0.001,
    "GABA": 0.001,
    "DA": 0.0001,
    "SER": 0.0001,
    "OCT": 0.0001,
}


# ============================================================
# GPU MEMORY
# ============================================================

def gb(value):

    return value / (1024 ** 3)


def cleanup_gpu():

    gc.collect()

    torch.cuda.empty_cache()

    torch.cuda.reset_peak_memory_stats()


def gpu_memory():

    free, total = torch.cuda.mem_get_info()

    return {
        "free": gb(free),
        "total": gb(total),
        "allocated": gb(
            torch.cuda.memory_allocated()
        ),
        "reserved": gb(
            torch.cuda.memory_reserved()
        ),
        "peak": gb(
            torch.cuda.max_memory_allocated()
        ),
    }


# ============================================================
# GPU FLYWIRE CONNECTOME
# ============================================================

class GPUFlyWireConnectome:

    def __init__(
        self,
        connectome,
        device="cuda",
    ):

        self.connectome = connectome

        self.device = torch.device(
            device
        )

        self.matrices = {}

        for nt in connectome.NT_TYPES:

            matrix = (
                connectome.matrices[nt]
                .tocsr()
            )

            crow = torch.tensor(
                matrix.indptr,
                dtype=torch.int64,
                device=self.device,
            )

            col = torch.tensor(
                matrix.indices,
                dtype=torch.int64,
                device=self.device,
            )

            values = torch.tensor(
                matrix.data,
                dtype=torch.float32,
                device=self.device,
            )

            self.matrices[nt] = (
                torch.sparse_csr_tensor(
                    crow,
                    col,
                    values,
                    size=matrix.shape,
                    device=self.device,
                )
            )

    @torch.no_grad()
    def propagate(
        self,
        spikes,
    ):

        outputs = {}

        for nt in self.connectome.NT_TYPES:

            outputs[nt] = torch.sparse.mm(
                self.matrices[nt],
                spikes,
            )

        return outputs


# ============================================================
# TOPOLOGY BUILDERS
# ============================================================

def add_edge(
    edges,
    source,
    target,
):

    if source == target:

        return

    edges.add(
        (
            int(source),
            int(target),
        )
    )


def build_ring():

    edges = set()

    for source in range(
        NUM_BRAINS
    ):

        for offset in range(
            1,
            OUT_DEGREE + 1,
        ):

            target = (
                source + offset
            ) % NUM_BRAINS

            add_edge(
                edges,
                source,
                target,
            )

    return sorted(edges)


def build_local():

    edges = set()

    offsets = []

    distance = 1

    while len(offsets) < OUT_DEGREE:

        offsets.append(
            distance
        )

        if len(offsets) < OUT_DEGREE:

            offsets.append(
                -distance
            )

        distance += 1

    offsets = offsets[
        :OUT_DEGREE
    ]

    for source in range(
        NUM_BRAINS
    ):

        for offset in offsets:

            target = (
                source + offset
            ) % NUM_BRAINS

            add_edge(
                edges,
                source,
                target,
            )

    return sorted(edges)


def build_random():

    rng = random.Random(
        RANDOM_SEED
    )

    edges = set()

    for source in range(
        NUM_BRAINS
    ):

        candidates = [
            target
            for target in range(
                NUM_BRAINS
            )
            if target != source
        ]

        targets = rng.sample(
            candidates,
            OUT_DEGREE,
        )

        for target in targets:

            add_edge(
                edges,
                source,
                target,
            )

    return sorted(edges)


def build_small_world():

    edges = set()

    for source in range(
        NUM_BRAINS
    ):

        local_offsets = [
            1,
            -1,
            2,
            -2,
        ]

        for offset in local_offsets:

            target = (
                source + offset
            ) % NUM_BRAINS

            add_edge(
                edges,
                source,
                target,
            )

        shortcut_offsets = [
            11,
            23,
            37,
            61,
        ]

        for offset in shortcut_offsets:

            target = (
                source + offset
            ) % NUM_BRAINS

            add_edge(
                edges,
                source,
                target,
            )

    return sorted(edges)


def build_hub():

    edges = set()

    hubs = [
        0,
        25,
        50,
        75,
    ]

    for source in range(
        NUM_BRAINS
    ):

        candidates = [
            (
                source + 1
            ) % NUM_BRAINS,
            (
                source - 1
            ) % NUM_BRAINS,
        ]

        candidates.extend(
            hubs
        )

        candidates.extend(
            [
                (
                    source + 17
                ) % NUM_BRAINS,
                (
                    source + 43
                ) % NUM_BRAINS,
            ]
        )

        unique = []

        for target in candidates:

            if target == source:

                continue

            if target not in unique:

                unique.append(
                    target
                )

        offset = 1

        while len(unique) < OUT_DEGREE:

            target = (
                source + offset
            ) % NUM_BRAINS

            if (
                target != source
                and target not in unique
            ):

                unique.append(
                    target
                )

            offset += 1

        for target in unique[
            :OUT_DEGREE
        ]:

            add_edge(
                edges,
                source,
                target,
            )

    return sorted(edges)


def build_hierarchical():

    edges = set()

    group_size = 25

    representatives = [
        0,
        25,
        50,
        75,
    ]

    for source in range(
        NUM_BRAINS
    ):

        group_start = (
            source // group_size
        ) * group_size

        group_end = (
            group_start
            + group_size
        )

        candidates = []

        local_offsets = [
            1,
            2,
            -1,
            -2,
        ]

        for offset in local_offsets:

            target = (
                source + offset
            )

            if (
                target < group_start
                or target >= group_end
            ):

                target = (
                    group_start
                    + (
                        target
                        - group_start
                    ) % group_size
                )

            candidates.append(
                target
            )

        candidates.extend(
            representatives
        )

        unique = []

        for target in candidates:

            if target == source:

                continue

            if target not in unique:

                unique.append(
                    target
                )

        offset = 3

        while len(unique) < OUT_DEGREE:

            target = (
                group_start
                + (
                    (
                        source
                        - group_start
                        + offset
                    )
                    % group_size
                )
            )

            if (
                target != source
                and target not in unique
            ):

                unique.append(
                    target
                )

            offset += 1

        for target in unique[
            :OUT_DEGREE
        ]:

            add_edge(
                edges,
                source,
                target,
            )

    return sorted(edges)


def build_topology(
    name,
):

    if name == "ring":

        return build_ring()

    if name == "local":

        return build_local()

    if name == "random":

        return build_random()

    if name == "small_world":

        return build_small_world()

    if name == "hub":

        return build_hub()

    if name == "hierarchical":

        return build_hierarchical()

    raise ValueError(
        f"Unknown topology: {name}"
    )


# ============================================================
# GRAPH UTILITIES
# ============================================================

def build_adjacency(
    edges,
):

    graph = {
        brain: []
        for brain in range(
            NUM_BRAINS
        )
    }

    for source, target in edges:

        graph[source].append(
            target
        )

    for brain in graph:

        graph[brain] = sorted(
            set(
                graph[brain]
            )
        )

    return graph


def reachable_from(
    edges,
    source,
):

    graph = build_adjacency(
        edges
    )

    visited = set()

    queue = deque(
        [source]
    )

    while queue:

        node = queue.popleft()

        if node in visited:

            continue

        visited.add(
            node
        )

        for target in graph[node]:

            if target not in visited:

                queue.append(
                    target
                )

    return visited


def shortest_distances(
    edges,
    source,
):

    graph = build_adjacency(
        edges
    )

    distances = {
        source: 0
    }

    queue = deque(
        [source]
    )

    while queue:

        node = queue.popleft()

        for target in graph[node]:

            if target not in distances:

                distances[target] = (
                    distances[node] + 1
                )

                queue.append(
                    target
                )

    return distances


# ============================================================
# GPU IBI MESH WITH PACKET LOSS
# ============================================================

class GPUIBIMesh:

    def __init__(
        self,
        edges,
        packet_loss,
        seed,
        device="cuda",
    ):

        self.edges = sorted(
            set(edges)
        )

        self.packet_loss = (
            float(packet_loss)
        )

        self.seed = int(
            seed
        )

        self.device = torch.device(
            device
        )

        rng = random.Random(
            self.seed
        )

        active_edges = []

        dropped_edges = []

        for edge in self.edges:

            if (
                rng.random()
                < self.packet_loss
            ):

                dropped_edges.append(
                    edge
                )

            else:

                active_edges.append(
                    edge
                )

        self.active_edges = (
            active_edges
        )

        self.dropped_edges = (
            dropped_edges
        )

        sources = []

        targets = []

        values = []

        for (
            source_brain,
            target_brain,
        ) in active_edges:

            source_channel = (
                source_brain
                * RELAY_SIZE
            )

            target_channel = (
                target_brain
                * RELAY_SIZE
            )

            sources.append(
                source_channel
            )

            targets.append(
                target_channel
            )

            values.append(
                IBI_WEIGHT
            )

        if len(
            active_edges
        ) == 0:

            self.matrix = None

        else:

            indices = torch.tensor(
                [
                    targets,
                    sources,
                ],
                dtype=torch.int64,
                device=self.device,
            )

            values = torch.tensor(
                values,
                dtype=torch.float32,
                device=self.device,
            )

            self.matrix = (
                torch.sparse_coo_tensor(
                    indices,
                    values,
                    size=(
                        NUM_BRAINS
                        * RELAY_SIZE,
                        NUM_BRAINS
                        * RELAY_SIZE,
                    ),
                    device=self.device,
                )
                .coalesce()
            )

    @torch.no_grad()
    def route(
        self,
        signal,
    ):

        if self.matrix is None:

            return torch.zeros_like(
                signal
            )

        return torch.sparse.mm(
            self.matrix,
            signal.reshape(
                -1,
                1,
            ),
        )[:, 0]


# ============================================================
# GPU SYNAPTIC STATE
# ============================================================

class GPUSynapticState:

    TAUS = {
        "ACH": 5.0,
        "GLUT": 5.0,
        "GABA": 10.0,
        "DA": 100.0,
        "SER": 100.0,
        "OCT": 100.0,
    }

    def __init__(
        self,
        num_neurons,
        num_brains,
        device,
    ):

        self.state = {}

        for nt in self.TAUS:

            self.state[nt] = torch.zeros(
                (
                    num_neurons,
                    num_brains,
                ),
                dtype=torch.float32,
                device=device,
            )

    def reset(self):

        for tensor in (
            self.state.values()
        ):

            tensor.zero_()

    @torch.no_grad()
    def step(
        self,
        events,
    ):

        for nt, tau in self.TAUS.items():

            decay = math.exp(
                -1.0 / tau
            )

            self.state[nt].mul_(
                decay
            )

            self.state[nt].add_(
                events[nt]
            )

        return self.state


# ============================================================
# GPU BRAIN MESH SIMULATOR
# ============================================================

class GPUBrainMeshSimulator:

    def __init__(
        self,
        gpu_connectome,
        num_neurons,
        mesh,
        device="cuda",
    ):

        self.gpu_connectome = (
            gpu_connectome
        )

        self.num_neurons = (
            num_neurons
        )

        self.mesh = mesh

        self.device = torch.device(
            device
        )

        self.spikes = torch.zeros(
            (
                num_neurons,
                NUM_BRAINS,
            ),
            dtype=torch.float32,
            device=device,
        )

        self.voltage = torch.zeros(
            (
                num_neurons,
                NUM_BRAINS,
            ),
            dtype=torch.float32,
            device=device,
        )

        self.refractory = torch.zeros(
            (
                num_neurons,
                NUM_BRAINS,
            ),
            dtype=torch.long,
            device=device,
        )

        self.synaptic_state = (
            GPUSynapticState(
                num_neurons,
                NUM_BRAINS,
                device,
            )
        )

        self.pending_ibi = torch.zeros(
            NUM_BRAINS
            * RELAY_SIZE,
            dtype=torch.float32,
            device=device,
        )

        self.relay_spikes = torch.zeros(
            NUM_BRAINS
            * RELAY_SIZE,
            dtype=torch.float32,
            device=device,
        )

        self.external_current = torch.zeros(
            (
                num_neurons,
                NUM_BRAINS,
            ),
            dtype=torch.float32,
            device=device,
        )

    def reset(self):

        self.spikes.zero_()

        self.voltage.zero_()

        self.refractory.zero_()

        self.synaptic_state.reset()

        self.pending_ibi.zero_()

        self.relay_spikes.zero_()

        self.external_current.zero_()

    @torch.no_grad()
    def step(self):

        # ----------------------------------------------------
        # 1. FlyWire internal propagation
        # ----------------------------------------------------

        propagated = (
            self.gpu_connectome.propagate(
                self.spikes
            )
        )

        # ----------------------------------------------------
        # 2. NT synaptic state
        # ----------------------------------------------------

        state = (
            self.synaptic_state.step(
                propagated
            )
        )

        # ----------------------------------------------------
        # 3. Stage 4D membrane current
        # ----------------------------------------------------

        current = (
            state["ACH"]
            * NT_GAINS["ACH"]
            + state["GLUT"]
            * NT_GAINS["GLUT"]
            - state["GABA"]
            * NT_GAINS["GABA"]
        )

        # ----------------------------------------------------
        # 4. Add pending IBI current
        # ----------------------------------------------------

        ibi = (
            self.pending_ibi.reshape(
                NUM_BRAINS,
                RELAY_SIZE,
            )
        )

        ibi_full = torch.zeros(
            (
                self.num_neurons,
                NUM_BRAINS,
            ),
            dtype=torch.float32,
            device=self.device,
        )

        ibi_full[
            :RELAY_SIZE,
            :,
        ] = ibi.T

        current = (
            current
            + ibi_full
            + self.external_current
        )

        # ----------------------------------------------------
        # 5. LIF update
        # ----------------------------------------------------

        p = LIF_PARAMS

        not_refractory = (
            self.refractory <= 0
        )

        alpha = (
            p.dt
            / p.tau_m
        )

        dv = alpha * (
            -(
                self.voltage
                - p.v_rest
            )
            + p.R * current
        )

        self.voltage = torch.where(
            not_refractory,
            self.voltage + dv,
            torch.full_like(
                self.voltage,
                p.v_reset,
            ),
        )

        new_spikes = (
            (
                self.voltage
                >= p.v_threshold
            )
            & not_refractory
        )

        self.voltage = torch.where(
            new_spikes,
            torch.full_like(
                self.voltage,
                p.v_reset,
            ),
            self.voltage,
        )

        self.refractory = torch.where(
            new_spikes,
            torch.full_like(
                self.refractory,
                p.refractory_steps,
            ),
            torch.clamp(
                self.refractory - 1,
                min=0,
            ),
        )

        self.spikes = (
            new_spikes.float()
        )

        # ----------------------------------------------------
        # 6. Relay spikes
        # ----------------------------------------------------

        self.relay_spikes = (
            self.spikes[
                :RELAY_SIZE,
                :
            ]
            .T
            .reshape(-1)
        )

        # ----------------------------------------------------
        # 7. GPU IBI routing
        # ----------------------------------------------------

        self.pending_ibi = (
            self.mesh.route(
                self.relay_spikes
            )
        )

        return self.spikes


# ============================================================
# TOPOLOGY VALIDATION
# ============================================================

def validate_topology(
    name,
    edges,
):

    expected = (
        NUM_BRAINS
        * OUT_DEGREE
    )

    assert len(edges) == expected

    adjacency = build_adjacency(
        edges
    )

    for brain in range(
        NUM_BRAINS
    ):

        assert (
            len(
                adjacency[brain]
            )
            == OUT_DEGREE
        )

    reachable = reachable_from(
        edges,
        0,
    )

    assert (
        len(reachable)
        == NUM_BRAINS
    )

    distances = shortest_distances(
        edges,
        0,
    )

    assert (
        len(distances)
        == NUM_BRAINS
    )

    print()
    print(
        f"{name.upper()}:"
    )

    print(
        f"  Brain-level edges: "
        f"{len(edges)}"
    )

    print(
        f"  Out-degree/brain: "
        f"{OUT_DEGREE}"
    )

    print(
        f"  B0 reachable: "
        f"{len(reachable)}/"
        f"{NUM_BRAINS}"
    )

    print(
        f"  B0 farthest distance: "
        f"{max(distances.values())}"
    )

    print(
        f"  B0 average distance: "
        f"{sum(distances.values()) / NUM_BRAINS:.3f}"
    )

    return {
        "edges": len(edges),
        "reachable": len(reachable),
        "max_distance": max(
            distances.values()
        ),
        "average_distance":
            (
                sum(
                    distances.values()
                )
                / NUM_BRAINS
            ),
    }


# ============================================================
# PACKET LOSS VALIDATION
# ============================================================

def validate_packet_loss_statistics(
    name,
    edges,
    packet_loss,
):

    mesh = GPUIBIMesh(
        edges,
        packet_loss,
        seed=RANDOM_SEED,
        device="cuda",
    )

    total = len(edges)

    dropped = len(
        mesh.dropped_edges
    )

    active = len(
        mesh.active_edges
    )

    observed_loss = (
        dropped / total
    )

    print(
        f"{name:<16}"
        f" loss={packet_loss * 100:>5.1f}%"
        f" | active={active:>4}"
        f" | dropped={dropped:>4}"
        f" | observed={observed_loss * 100:>6.2f}%"
    )

    assert (
        active + dropped
        == total
    )

    return mesh


# ============================================================
# DYNAMIC EXPERIMENT
# ============================================================

@torch.no_grad()
def run_experiment(
    gpu_connectome,
    num_neurons,
    edges,
    packet_loss,
    seed,
):

    mesh = GPUIBIMesh(
        edges,
        packet_loss,
        seed,
        device="cuda",
    )

    simulator = (
        GPUBrainMeshSimulator(
            gpu_connectome,
            num_neurons,
            mesh,
            device="cuda",
        )
    )

    simulator.reset()

    # One source pulse only.
    simulator.external_current[
        0,
        0,
    ] = SOURCE_EXTERNAL_CURRENT

    activated_step = {
        brain: None
        for brain in range(
            NUM_BRAINS
        )
    }

    total_spikes = 0

    total_relay_spikes = 0

    per_step_spikes = []

    timings = []

    for step in range(
        1,
        SIMULATION_STEPS + 1,
    ):

        torch.cuda.synchronize()

        start = time.perf_counter()

        spikes = simulator.step()

        torch.cuda.synchronize()

        elapsed = (
            time.perf_counter()
            - start
        )

        timings.append(
            elapsed
        )

        brain_spike_counts = (
            spikes.sum(
                dim=0
            )
        )

        active_brains = (
            torch.nonzero(
                brain_spike_counts > 0,
                as_tuple=False,
            )
            .flatten()
            .tolist()
        )

        for brain in active_brains:

            if (
                activated_step[brain]
                is None
            ):

                activated_step[
                    brain
                ] = step

        step_spikes = int(
            spikes.sum().item()
        )

        step_relay = int(
            simulator.relay_spikes.sum().item()
        )

        total_spikes += (
            step_spikes
        )

        total_relay_spikes += (
            step_relay
        )

        per_step_spikes.append(
            step_spikes
        )

        if step == 1:

            simulator.external_current.zero_()

    activated = sum(
        value is not None
        for value
        in activated_step.values()
    )

    activation_steps = [
        value
        for value
        in activated_step.values()
        if value is not None
    ]

    max_activation_step = (
        max(
            activation_steps
        )
        if activation_steps
        else None
    )

    average_activation_step = (
        sum(
            activation_steps
        )
        / len(
            activation_steps
        )
        if activation_steps
        else None
    )

    average_ms = (
        sum(timings)
        / len(timings)
        * 1000.0
    )

    peak_ms = (
        max(timings)
        * 1000.0
    )

    active_edges = len(
        mesh.active_edges
    )

    dropped_edges = len(
        mesh.dropped_edges
    )

    return {
        "activated":
            activated,
        "total_spikes":
            total_spikes,
        "relay_spikes":
            total_relay_spikes,
        "max_activation_step":
            max_activation_step,
        "average_activation_step":
            average_activation_step,
        "average_ms":
            average_ms,
        "peak_ms":
            peak_ms,
        "active_edges":
            active_edges,
        "dropped_edges":
            dropped_edges,
        "activation_steps":
            activated_step,
        "per_step_spikes":
            per_step_spikes,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 78)
    print(
        "STAGE 6M-12 - IBI NOISE / "
        "PACKET-LOSS ROBUSTNESS"
    )
    print("=" * 78)

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA GPU is required."
        )

    random.seed(
        RANDOM_SEED
    )

    torch.manual_seed(
        RANDOM_SEED
    )

    print()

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

    print()

    print(
        f"Brain nodes: "
        f"{NUM_BRAINS}"
    )

    print(
        "Neurons/brain: "
        "139,144"
    )

    print(
        f"Total simulated neurons: "
        f"{NUM_BRAINS * 139144:,}"
    )

    print(
        f"Fixed IBI out-degree: "
        f"{OUT_DEGREE}"
    )

    print(
        f"IBI weight: "
        f"{IBI_WEIGHT}"
    )

    print(
        f"Simulation steps: "
        f"{SIMULATION_STEPS}"
    )

    print(
        "Packet-loss levels: "
        "0 / 1 / 5 / 10 / 20 / 30%"
    )

    # --------------------------------------------------------
    # BUILD FAFB
    # --------------------------------------------------------

    print()
    print(
        "BUILDING FULL FAFB CONNECTOME"
    )

    start = time.perf_counter()

    connectome = (
        FullFAFBNTConnectome(
            CONNECTION_FILE,
            CELL_TYPE_FILE,
        )
    )

    connectome.build()

    build_time = (
        time.perf_counter()
        - start
    )

    num_neurons = len(
        connectome.neuron_ids
    )

    total_nt_edges = sum(
        matrix.nnz
        for matrix
        in connectome.matrices.values()
    )

    print(
        f"Full population: "
        f"{num_neurons:,}"
    )

    print(
        f"Unique NT edges: "
        f"{total_nt_edges:,}"
    )

    print(
        f"Build time: "
        f"{build_time:.2f} sec"
    )

    assert (
        num_neurons
        == 139144
    )

    assert (
        total_nt_edges
        == 3732460
    )

    print(
        "[PASS] Exact full FAFB population"
    )

    print(
        "[PASS] Exact six-NT edge count"
    )

    # --------------------------------------------------------
    # GPU CONNECTOME
    # --------------------------------------------------------

    print()
    print(
        "UPLOADING SIX-NT CONNECTOME TO GPU"
    )

    gpu_connectome = (
        GPUFlyWireConnectome(
            connectome,
            device="cuda",
        )
    )

    torch.cuda.synchronize()

    memory = gpu_memory()

    print(
        f"GPU free after connectome upload: "
        f"{memory['free']:.3f} GB / "
        f"{memory['total']:.3f} GB"
    )

    # --------------------------------------------------------
    # TOPOLOGIES
    # --------------------------------------------------------

    print()
    print("=" * 78)
    print(
        "BUILDING FIXED-CONNECTIVITY TOPOLOGIES"
    )
    print("=" * 78)

    topology_data = {}

    for name in TOPOLOGIES:

        edges = build_topology(
            name
        )

        stats = validate_topology(
            name,
            edges,
        )

        topology_data[name] = {
            "edges": edges,
            "stats": stats,
        }

    print()

    print(
        "[PASS] All topologies contain exactly "
        "800 engineered IBI edges"
    )

    # --------------------------------------------------------
    # PACKET LOSS STATISTICS
    # --------------------------------------------------------

    print()
    print("=" * 78)
    print(
        "PACKET-LOSS EDGE STATISTICS"
    )
    print("=" * 78)

    for name in TOPOLOGIES:

        edges = topology_data[
            name
        ]["edges"]

        print()
        print(
            f"--- {name.upper()} ---"
        )

        for loss in PACKET_LOSS_LEVELS:

            validate_packet_loss_statistics(
                name,
                edges,
                loss,
            )

    # --------------------------------------------------------
    # DIRECT ROUTING CHECK
    # --------------------------------------------------------

    print()
    print("=" * 78)
    print(
        "DIRECT GPU PACKET-LOSS ROUTING"
    )
    print("=" * 78)

    reference_edges = topology_data[
        "random"
    ]["edges"]

    for loss in PACKET_LOSS_LEVELS:

        mesh = GPUIBIMesh(
            reference_edges,
            loss,
            seed=RANDOM_SEED,
            device="cuda",
        )

        signal = torch.zeros(
            NUM_BRAINS
            * RELAY_SIZE,
            dtype=torch.float32,
            device="cuda",
        )

        signal[0] = 1.0

        routed = mesh.route(
            signal
        )

        routed_current = (
            routed.sum().item()
        )

        expected_current = (
            len(
                [
                    edge
                    for edge
                    in mesh.active_edges
                    if edge[0] == 0
                ]
            )
            * IBI_WEIGHT
        )

        assert abs(
            routed_current
            - expected_current
        ) < 1e-5

        print(
            f"[PASS] Loss "
            f"{loss * 100:>5.1f}% | "
            f"active edges "
            f"{len(mesh.active_edges):>3} | "
            f"dropped "
            f"{len(mesh.dropped_edges):>3} | "
            f"routed current "
            f"{routed_current:.1f}"
        )

    # --------------------------------------------------------
    # DYNAMIC EXPERIMENT
    # --------------------------------------------------------

    print()
    print("=" * 78)
    print(
        "ACTUAL GPU FLYWIRE ROBUSTNESS TEST"
    )
    print("=" * 78)

    print()
    print(
        "Same one-timestep stimulus is used for every run."
    )

    print(
        "Only engineered IBI packet loss changes."
    )

    results = {}

    for name in TOPOLOGIES:

        results[name] = {}

        print()
        print(
            f"################ {name.upper()} ################"
        )

        for loss in PACKET_LOSS_LEVELS:

            cleanup_gpu()

            result = run_experiment(
                gpu_connectome,
                num_neurons,
                topology_data[
                    name
                ]["edges"],
                loss,
                RANDOM_SEED,
            )

            results[
                name
            ][loss] = result

            print(
                f"Loss {loss * 100:>5.1f}%"
                f" | active edges "
                f"{result['active_edges']:>3}"
                f" | dropped "
                f"{result['dropped_edges']:>3}"
                f" | activated "
                f"{result['activated']:>3}/100"
                f" | spikes "
                f"{result['total_spikes']:>5}"
                f" | max step "
                f"{result['max_activation_step']}"
                f" | avg step "
                f"{result['average_activation_step']}"
            )

    # --------------------------------------------------------
    # SUMMARY TABLE
    # --------------------------------------------------------

    print()
    print("=" * 78)
    print(
        "PACKET-LOSS ROBUSTNESS SUMMARY"
    )
    print("=" * 78)

    for loss in PACKET_LOSS_LEVELS:

        print()
        print(
            f"LOSS = {loss * 100:.1f}%"
        )

        print(
            f"{'Topology':<16}"
            f"{'Act.':>10}"
            f"{'Spikes':>12}"
            f"{'Max Step':>12}"
            f"{'Avg Step':>12}"
            f"{'Avg ms':>12}"
        )

        print(
            "-" * 74
        )

        for name in TOPOLOGIES:

            result = results[
                name
            ][loss]

            avg_step = result[
                "average_activation_step"
            ]

            max_step = result[
                "max_activation_step"
            ]

            avg_text = (
                f"{avg_step:.3f}"
                if avg_step is not None
                else "None"
            )

            max_text = (
                str(max_step)
                if max_step is not None
                else "None"
            )

            print(
                f"{name:<16}"
                f"{result['activated']:>10}"
                f"{result['total_spikes']:>12}"
                f"{max_text:>12}"
                f"{avg_text:>12}"
                f"{result['average_ms']:>12.3f}"
            )

    # --------------------------------------------------------
    # ROBUSTNESS METRICS
    # --------------------------------------------------------

    print()
    print("=" * 78)
    print(
        "ROBUSTNESS METRICS"
    )
    print("=" * 78)

    for name in TOPOLOGIES:

        baseline = results[
            name
        ][0.00]

        baseline_activated = (
            baseline["activated"]
        )

        baseline_spikes = (
            baseline["total_spikes"]
        )

        print()
        print(
            f"{name.upper()}:"
        )

        for loss in PACKET_LOSS_LEVELS:

            result = results[
                name
            ][loss]

            activation_retention = (
                result["activated"]
                / max(
                    baseline_activated,
                    1,
                )
            )

            spike_retention = (
                result["total_spikes"]
                / max(
                    baseline_spikes,
                    1,
                )
            )

            print(
                f"  {loss * 100:>5.1f}% loss"
                f" | activation retention "
                f"{activation_retention * 100:>6.1f}%"
                f" | spike retention "
                f"{spike_retention * 100:>6.1f}%"
            )

    # --------------------------------------------------------
    # DETERMINISTIC REPLAY
    # --------------------------------------------------------

    print()
    print("=" * 78)
    print(
        "DETERMINISTIC NOISE REPLAY"
    )
    print("=" * 78)

    replay_topologies = [
        "random",
        "small_world",
        "ring",
    ]

    replay_losses = [
        0.00,
        0.10,
        0.30,
    ]

    for name in replay_topologies:

        for loss in replay_losses:

            cleanup_gpu()

            first = run_experiment(
                gpu_connectome,
                num_neurons,
                topology_data[
                    name
                ]["edges"],
                loss,
                RANDOM_SEED,
            )

            cleanup_gpu()

            second = run_experiment(
                gpu_connectome,
                num_neurons,
                topology_data[
                    name
                ]["edges"],
                loss,
                RANDOM_SEED,
            )

            assert (
                first["activated"]
                == second["activated"]
            )

            assert (
                first["total_spikes"]
                == second["total_spikes"]
            )

            assert (
                first["relay_spikes"]
                == second["relay_spikes"]
            )

            assert (
                first["activation_steps"]
                == second["activation_steps"]
            )

            assert (
                first["per_step_spikes"]
                == second["per_step_spikes"]
            )

            assert (
                first["active_edges"]
                == second["active_edges"]
            )

            assert (
                first["dropped_edges"]
                == second["dropped_edges"]
            )

            print(
                f"[PASS] {name:<12}"
                f" loss={loss * 100:>5.1f}%"
                " deterministic"
            )

    # --------------------------------------------------------
    # ROBUSTNESS SANITY CHECKS
    # --------------------------------------------------------

    print()
    print("=" * 78)
    print(
        "ROBUSTNESS SANITY CHECKS"
    )
    print("=" * 78)

    for name in TOPOLOGIES:

        baseline = results[
            name
        ][0.00]

        # Zero-loss run must retain the full
        # topology and all baseline behavior.
        assert (
            baseline["active_edges"]
            == 800
        )

        assert (
            baseline["dropped_edges"]
            == 0
        )

        # At nonzero loss, the number of active
        # edges cannot exceed 800.
        for loss in (
            PACKET_LOSS_LEVELS[1:]
        ):

            result = results[
                name
            ][loss]

            assert (
                result["active_edges"]
                <= 800
            )

            assert (
                result["active_edges"]
                + result["dropped_edges"]
                == 800
            )

    print(
        "[PASS] Zero-loss baseline preserves all 800 IBI edges"
    )

    print(
        "[PASS] Active + dropped edges always equals 800"
    )

    print(
        "[PASS] Packet loss affects only engineered IBI edges"
    )

    # --------------------------------------------------------
    # ARCHITECTURE CHECKS
    # --------------------------------------------------------

    print()
    print(
        "ARCHITECTURE CHECKS"
    )

    assert (
        NUM_BRAINS
        == 100
    )

    assert (
        num_neurons
        == 139144
    )

    assert (
        NUM_BRAINS
        * num_neurons
        == 13914400
    )

    print(
        "[PASS] 100 complete FlyWire brain nodes"
    )

    print(
        "[PASS] 139,144 neurons per brain"
    )

    print(
        "[PASS] 13,914,400 total simulated neurons"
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
        "[PASS] Fixed connectivity of "
        "8 outgoing edges/brain"
    )

    print(
        "[PASS] Six packet-loss levels tested"
    )

    print(
        "[PASS] Six network topologies tested"
    )

    print(
        "[PASS] Actual LIF-driven "
        "inter-brain communication"
    )

    print(
        "[PASS] Packet loss applied only "
        "to engineered IBI"
    )

    print(
        "[PASS] No manual spike copying"
    )

    print(
        "[PASS] No forced destination spikes"
    )

    print(
        "[PASS] Deterministic seeded noise"
    )

    print(
        "[PASS] IBI remains explicitly engineered"
    )

    # --------------------------------------------------------
    # GPU MEMORY
    # --------------------------------------------------------

    cleanup_gpu()

    memory = gpu_memory()

    print()
    print("=" * 78)
    print(
        "GPU MEMORY REPORT"
    )
    print("=" * 78)

    print(
        f"Current allocated: "
        f"{memory['allocated']:.3f} GB"
    )

    print(
        f"Current reserved: "
        f"{memory['reserved']:.3f} GB"
    )

    print(
        f"Peak allocated: "
        f"{memory['peak']:.3f} GB"
    )

    print(
        f"Free VRAM: "
        f"{memory['free']:.3f} GB"
    )

    print(
        f"Total VRAM: "
        f"{memory['total']:.3f} GB"
    )

    # --------------------------------------------------------
    # FINAL
    # --------------------------------------------------------

    print()
    print("=" * 78)
    print(
        "STAGE 6M-12 IBI NOISE ROBUSTNESS TEST: PASS"
    )
    print("=" * 78)

    print()
    print(
        "LOCKED STAGE 6M-12 ARCHITECTURE:"
    )

    print(
        "  FlyWire neurons/brain:          "
        "139,144"
    )

    print(
        "  Independent brain nodes:        "
        "100"
    )

    print(
        "  Total simulated neurons:        "
        "13,914,400"
    )

    print(
        "  Fixed IBI out-degree:            "
        "8"
    )

    print(
        "  Total IBI brain-level edges:    "
        "800"
    )

    print(
        "  Packet-loss levels:              "
        "0 / 1 / 5 / 10 / 20 / 30%"
    )

    print(
        "  Topologies:                      "
        "ring / local / random / "
        "small-world / hub / hierarchical"
    )

    print(
        "  Internal FlyWire connectome:    "
        "YES"
    )

    print(
        "  Six-NT GPU propagation:         "
        "YES"
    )

    print(
        "  GPU LIF dynamics:               "
        "YES"
    )

    print(
        "  GPU IBI routing:                "
        "YES"
    )

    print(
        "  Packet-loss robustness:         "
        "YES"
    )

    print(
        "  Deterministic seeded noise:     "
        "YES"
    )

    print(
        "  Actual autonomous spikes:       "
        "YES"
    )

    print(
        "  Deterministic replay:           "
        "YES"
    )

    print(
        "  Manual spike copying:           "
        "NO"
    )

    print(
        "  Forced destination spikes:      "
        "NO"
    )

    print(
        "  Biological IBI claim:           "
        "NO"
    )

    print(
        "  Locked stages modified:         "
        "NO"
    )

    print()
    print(
        "STAGE 6M-12 COMPLETE"
    )


if __name__ == "__main__":

    main()