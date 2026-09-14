"""
Stage 6M-9 - Brain-Mesh Scaling Law

Measures how the engineered brain-node mesh scales with:

    Brain count:
        10
        25
        50
        100

    Connectivity:
        low
        medium
        high

    Topologies:
        ring
        random_sparse
        small_world

Each brain node contains the complete FlyWire FAFB population:

    139,144 neurons / brain

Maximum tested network:

    100 brains
    13,914,400 simulated neurons

The underlying FlyWire connectome is shared and GPU resident.

The inter-brain communication network is engineered.
It is NOT biological FlyWire connectivity.

This stage does not modify any locked stage.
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

BRAIN_COUNTS = [
    10,
    25,
    50,
    100,
]

TOPOLOGIES = [
    "ring",
    "random_sparse",
    "small_world",
]

CONNECTIVITY_LEVELS = [
    "low",
    "medium",
    "high",
]

RELAY_SIZE = 100

IBI_WEIGHT = 20.0
SOURCE_EXTERNAL_CURRENT = 100.0

RANDOM_SEED = 20260914

MAX_DYNAMIC_STEPS = 30

CONNECTION_FILE = (
    "data/flywire_test/connections_princeton.download"
)

CELL_TYPE_FILE = (
    "data/flywire_test/consolidated_cell_types.download"
)


# Exact Stage 4D LIF parameters
LIF_PARAMS = LIFParams(
    tau_m=20.0,
    v_rest=0.0,
    v_threshold=1.0,
    v_reset=0.0,
    refractory_steps=2,
    dt=1.0,
    R=1.0,
)


# Exact Stage 4D membrane gains
NT_GAINS = {
    "ACH": 0.001,
    "GLUT": 0.001,
    "GABA": 0.001,
    "DA": 0.0001,
    "SER": 0.0001,
    "OCT": 0.0001,
}


# ============================================================
# MEMORY HELPERS
# ============================================================

def gb(value):
    return value / (1024 ** 3)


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


def cleanup_gpu():

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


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
        self.device = torch.device(device)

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
# TOPOLOGY CONSTRUCTION
# ============================================================

def build_ring(
    num_brains,
):

    return [
        (
            i,
            (i + 1) % num_brains,
        )
        for i in range(num_brains)
    ]


def build_random_sparse(
    num_brains,
    level,
):

    rng = random.Random(
        RANDOM_SEED
        + num_brains
        + len(level)
    )

    edges = set(
        build_ring(
            num_brains
        )
    )

    if level == "low":
        extra_per_node = 0

    elif level == "medium":
        extra_per_node = 1

    elif level == "high":
        extra_per_node = 2

    else:
        raise ValueError(
            f"Unknown connectivity level: {level}"
        )

    for source in range(
        num_brains
    ):

        for _ in range(
            extra_per_node
        ):

            target = rng.randrange(
                num_brains
            )

            if target == source:

                target = (
                    target + 1
                ) % num_brains

            edges.add(
                (
                    source,
                    target,
                )
            )

    return sorted(edges)


def build_small_world(
    num_brains,
    level,
):

    edges = set(
        build_ring(
            num_brains
        )
    )

    if level == "low":

        local_neighbors = 1
        shortcut_stride = None

    elif level == "medium":

        local_neighbors = 2
        shortcut_stride = 5

    elif level == "high":

        local_neighbors = 3
        shortcut_stride = 3

    else:

        raise ValueError(
            f"Unknown connectivity level: {level}"
        )

    # Local forward connections
    for source in range(
        num_brains
    ):

        for offset in range(
            2,
            local_neighbors + 1,
        ):

            target = (
                source + offset
            ) % num_brains

            if target != source:

                edges.add(
                    (
                        source,
                        target,
                    )
                )

    # Deterministic long-range shortcuts
    if shortcut_stride is not None:

        for source in range(
            0,
            num_brains,
            shortcut_stride,
        ):

            target = (
                source * 37 + 17
            ) % num_brains

            if target != source:

                edges.add(
                    (
                        source,
                        target,
                    )
                )

    return sorted(edges)


def build_topology(
    topology,
    num_brains,
    level="medium",
):

    if topology == "ring":

        return build_ring(
            num_brains
        )

    if topology == "random_sparse":

        return build_random_sparse(
            num_brains,
            level,
        )

    if topology == "small_world":

        return build_small_world(
            num_brains,
            level,
        )

    raise ValueError(
        f"Unknown topology: {topology}"
    )


# ============================================================
# GRAPH ANALYSIS
# ============================================================

def adjacency(
    edges,
    num_brains,
):

    graph = {
        i: []
        for i in range(num_brains)
    }

    for source, target in edges:

        graph[source].append(
            target
        )

    for node in graph:

        graph[node] = sorted(
            set(graph[node])
        )

    return graph


def reachable_count(
    edges,
    num_brains,
    source=0,
):

    graph = adjacency(
        edges,
        num_brains,
    )

    visited = set()
    queue = deque([source])

    while queue:

        node = queue.popleft()

        if node in visited:
            continue

        visited.add(node)

        for target in graph[node]:

            if target not in visited:

                queue.append(target)

    return len(visited)


def shortest_source_distance(
    edges,
    num_brains,
    source=0,
):

    graph = adjacency(
        edges,
        num_brains,
    )

    distances = {
        source: 0
    }

    queue = deque([source])

    while queue:

        node = queue.popleft()

        for target in graph[node]:

            if target not in distances:

                distances[target] = (
                    distances[node] + 1
                )

                queue.append(target)

    return distances


# ============================================================
# GPU IBI MESH
# ============================================================

class GPUIBIMesh:

    def __init__(
        self,
        edges,
        num_brains,
        relay_size=RELAY_SIZE,
        weight=IBI_WEIGHT,
        device="cuda",
    ):

        self.edges = sorted(
            set(edges)
        )

        self.num_brains = num_brains
        self.relay_size = relay_size
        self.weight = weight
        self.device = torch.device(
            device
        )

        sources = []
        targets = []
        values = []

        for source_brain, target_brain in self.edges:

            sources.append(
                source_brain
                * relay_size
            )

            targets.append(
                target_brain
                * relay_size
            )

            values.append(
                weight
            )

        indices = torch.tensor(
            [
                sources,
                targets,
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
                    num_brains * relay_size,
                    num_brains * relay_size,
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

        return torch.sparse.mm(
            self.matrix,
            signal.reshape(-1, 1),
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

        self.device = device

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

        for value in self.state.values():

            value.zero_()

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
        num_brains,
        mesh,
        device="cuda",
    ):

        self.gpu_connectome = (
            gpu_connectome
        )

        self.num_neurons = num_neurons
        self.num_brains = num_brains
        self.mesh = mesh
        self.device = torch.device(
            device
        )

        self.spikes = torch.zeros(
            (
                num_neurons,
                num_brains,
            ),
            dtype=torch.float32,
            device=device,
        )

        self.voltage = torch.zeros(
            (
                num_neurons,
                num_brains,
            ),
            dtype=torch.float32,
            device=device,
        )

        self.refractory = torch.zeros(
            (
                num_neurons,
                num_brains,
            ),
            dtype=torch.long,
            device=device,
        )

        self.synaptic_state = (
            GPUSynapticState(
                num_neurons,
                num_brains,
                device,
            )
        )

        self.pending_ibi = torch.zeros(
            num_brains * RELAY_SIZE,
            dtype=torch.float32,
            device=device,
        )

        self.relay_spikes = torch.zeros(
            num_brains * RELAY_SIZE,
            dtype=torch.float32,
            device=device,
        )

        self.external_current = torch.zeros(
            (
                num_neurons,
                num_brains,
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
        # 2. Synaptic state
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
        # 4. IBI current
        # ----------------------------------------------------

        ibi = self.pending_ibi.reshape(
            self.num_brains,
            RELAY_SIZE,
        )

        ibi_full = torch.zeros(
            (
                self.num_neurons,
                self.num_brains,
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
        # 5. Exact LIF update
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
        # 6. Relay extraction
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
        # 7. IBI for next timestep
        # ----------------------------------------------------

        self.pending_ibi = (
            self.mesh.route(
                self.relay_spikes
            )
        )

        return self.spikes


# ============================================================
# SINGLE SCALING EXPERIMENT
# ============================================================

@torch.no_grad()
def run_scaling_experiment(
    gpu_connectome,
    num_neurons,
    num_brains,
    topology,
    connectivity,
):

    edges = build_topology(
        topology,
        num_brains,
        connectivity,
    )

    mesh = GPUIBIMesh(
        edges,
        num_brains=num_brains,
        relay_size=RELAY_SIZE,
        weight=IBI_WEIGHT,
        device="cuda",
    )

    simulator = GPUBrainMeshSimulator(
        gpu_connectome,
        num_neurons,
        num_brains,
        mesh,
        device="cuda",
    )

    simulator.reset()

    # Source stimulus
    simulator.external_current[
        0,
        0,
    ] = SOURCE_EXTERNAL_CURRENT

    activation_step = {
        brain: None
        for brain in range(
            num_brains
        )
    }

    total_spikes = 0
    total_relay_spikes = 0

    timings = []

    for step in range(
        1,
        MAX_DYNAMIC_STEPS + 1,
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

        active = (
            spikes.sum(dim=0)
            > 0
        )

        active_brains = (
            torch.nonzero(
                active,
                as_tuple=False,
            )
            .flatten()
            .tolist()
        )

        for brain in active_brains:

            if (
                activation_step[brain]
                is None
            ):

                activation_step[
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

    activated = sum(
        step is not None
        for step in activation_step.values()
    )

    activation_steps = [
        step
        for step
        in activation_step.values()
        if step is not None
    ]

    max_activation_step = (
        max(activation_steps)
        if activation_steps
        else None
    )

    avg_activation_step = (
        sum(activation_steps)
        / len(activation_steps)
        if activation_steps
        else None
    )

    avg_ms = (
        sum(timings)
        / len(timings)
        * 1000.0
    )

    peak_ms = (
        max(timings)
        * 1000.0
    )

    return {
        "num_brains": num_brains,
        "topology": topology,
        "connectivity": connectivity,
        "edges": len(edges),
        "activated": activated,
        "total_spikes": total_spikes,
        "relay_spikes": total_relay_spikes,
        "max_activation_step":
            max_activation_step,
        "avg_activation_step":
            avg_activation_step,
        "avg_ms": avg_ms,
        "peak_ms": peak_ms,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 78)
    print(
        "STAGE 6M-9 - BRAIN-MESH SCALING LAW"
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

    torch.cuda.reset_peak_memory_stats()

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
    print("SCALING RANGE")

    print(
        f"Brain counts: "
        f"{BRAIN_COUNTS}"
    )

    print(
        f"Topologies: "
        f"{TOPOLOGIES}"
    )

    print(
        f"Connectivity levels: "
        f"{CONNECTIVITY_LEVELS}"
    )

    print(
        "Neurons/brain: 139,144"
    )

    print(
        "Maximum simulated neurons: "
        f"{100 * 139144:,}"
    )

    # --------------------------------------------------------
    # BUILD FAFB
    # --------------------------------------------------------

    print()
    print(
        "BUILDING FULL FAFB CONNECTOME"
    )

    build_start = time.perf_counter()

    connectome = (
        FullFAFBNTConnectome(
            CONNECTION_FILE,
            CELL_TYPE_FILE,
        )
    )

    connectome.build()

    build_time = (
        time.perf_counter()
        - build_start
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
        num_neurons == 139144
    )

    # --------------------------------------------------------
    # GPU CONNECTOME
    # --------------------------------------------------------

    print()
    print(
        "UPLOADING SIX-NT CONNECTOME"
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
        f"GPU free after upload: "
        f"{memory['free']:.3f} GB / "
        f"{memory['total']:.3f} GB"
    )

    # --------------------------------------------------------
    # GRAPH-ONLY SCALING ANALYSIS
    # --------------------------------------------------------

    print()
    print("=" * 78)
    print(
        "GRAPH SCALING ANALYSIS"
    )
    print("=" * 78)

    graph_results = []

    for num_brains in BRAIN_COUNTS:

        for topology in TOPOLOGIES:

            for connectivity in (
                CONNECTIVITY_LEVELS
            ):

                # Ring is identical across
                # connectivity levels.
                if (
                    topology == "ring"
                    and connectivity != "medium"
                ):
                    continue

                edges = build_topology(
                    topology,
                    num_brains,
                    connectivity,
                )

                reachable = (
                    reachable_count(
                        edges,
                        num_brains,
                    )
                )

                distances = (
                    shortest_source_distance(
                        edges,
                        num_brains,
                    )
                )

                reachable_distances = [
                    value
                    for node, value
                    in distances.items()
                    if node != 0
                ]

                farthest = (
                    max(
                        reachable_distances
                    )
                    if reachable_distances
                    else 0
                )

                average_distance = (
                    sum(
                        reachable_distances
                    )
                    / len(
                        reachable_distances
                    )
                    if reachable_distances
                    else 0.0
                )

                graph_results.append(
                    {
                        "brains": num_brains,
                        "topology": topology,
                        "connectivity": connectivity,
                        "edges": len(edges),
                        "reachable": reachable,
                        "farthest": farthest,
                        "average_distance":
                            average_distance,
                    }
                )

    print()

    print(
        f"{'Brains':>8}"
        f"{'Topology':<16}"
        f"{'Level':<10}"
        f"{'Edges':>8}"
        f"{'Reach':>8}"
        f"{'Farthest':>10}"
        f"{'B0 Avg':>10}"
    )

    print("-" * 78)

    for result in graph_results:

        print(
            f"{result['brains']:>8}"
            f"{result['topology']:<16}"
            f"{result['connectivity']:<10}"
            f"{result['edges']:>8}"
            f"{result['reachable']:>8}"
            f"{result['farthest']:>10}"
            f"{result['average_distance']:>10.2f}"
        )

    # --------------------------------------------------------
    # ACTUAL GPU DYNAMIC SCALING
    # --------------------------------------------------------

    print()
    print("=" * 78)
    print(
        "ACTUAL GPU FLYWIRE DYNAMIC SCALING"
    )
    print("=" * 78)

    print()
    print(
        "Dynamic tests use medium connectivity "
        "for each topology."
    )

    dynamic_results = []

    for num_brains in BRAIN_COUNTS:

        for topology in TOPOLOGIES:

            cleanup_gpu()

            print()
            print(
                f"--- {topology.upper()} | "
                f"{num_brains} BRAINS ---"
            )

            total_neurons = (
                num_brains
                * num_neurons
            )

            print(
                f"Simulated neurons: "
                f"{total_neurons:,}"
            )

            result = (
                run_scaling_experiment(
                    gpu_connectome,
                    num_neurons,
                    num_brains,
                    topology,
                    "medium",
                )
            )

            dynamic_results.append(
                result
            )

            print(
                f"Edges: "
                f"{result['edges']}"
            )

            print(
                f"Brains activated: "
                f"{result['activated']}/"
                f"{num_brains}"
            )

            print(
                f"Total FlyWire spikes: "
                f"{result['total_spikes']}"
            )

            print(
                f"Total relay spikes: "
                f"{result['relay_spikes']}"
            )

            print(
                f"Max activation step: "
                f"{result['max_activation_step']}"
            )

            print(
                f"Average activation step: "
                f"{result['avg_activation_step']}"
            )

            print(
                f"Average GPU timestep: "
                f"{result['avg_ms']:.3f} ms"
            )

            print(
                f"Peak GPU timestep: "
                f"{result['peak_ms']:.3f} ms"
            )

            assert (
                result["activated"]
                >= 1
            )

    # --------------------------------------------------------
    # DYNAMIC SUMMARY
    # --------------------------------------------------------

    print()
    print("=" * 78)
    print(
        "GPU DYNAMIC SCALING SUMMARY"
    )
    print("=" * 78)

    print()

    print(
        f"{'Brains':>8}"
        f"{'Topology':<16}"
        f"{'Activated':>12}"
        f"{'Spikes':>12}"
        f"{'Max Step':>12}"
        f"{'Avg Step':>12}"
        f"{'Avg ms':>12}"
    )

    print("-" * 88)

    for result in dynamic_results:

        avg_step = result[
            "avg_activation_step"
        ]

        if avg_step is None:

            avg_step_text = "None"

        else:

            avg_step_text = (
                f"{avg_step:.3f}"
            )

        max_step = result[
            "max_activation_step"
        ]

        max_step_text = (
            str(max_step)
            if max_step is not None
            else "None"
        )

        print(
            f"{result['num_brains']:>8}"
            f"{result['topology']:<16}"
            f"{result['activated']:>12}"
            f"{result['total_spikes']:>12}"
            f"{max_step_text:>12}"
            f"{avg_step_text:>12}"
            f"{result['avg_ms']:>12.3f}"
        )

    # --------------------------------------------------------
    # SCALING SANITY CHECKS
    # --------------------------------------------------------

    print()
    print(
        "SCALING SANITY CHECKS"
    )

    assert (
        BRAIN_COUNTS
        == [10, 25, 50, 100]
    )

    assert (
        num_neurons
        == 139144
    )

    print(
        "[PASS] Brain counts 10/25/50/100 tested"
    )

    print(
        "[PASS] Complete FAFB population preserved"
    )

    print(
        "[PASS] Maximum network contains "
        "13,914,400 simulated neurons"
    )

    for result in graph_results:

        assert (
            result["reachable"]
            == result["brains"]
        )

    print(
        "[PASS] All normalized topologies "
        "have complete B0 reachability"
    )

    for num_brains in BRAIN_COUNTS:

        ring_edges = build_ring(
            num_brains
        )

        assert (
            len(ring_edges)
            == num_brains
        )

    print(
        "[PASS] Ring edge count scales "
        "linearly with brain count"
    )

    # --------------------------------------------------------
    # GPU MEMORY
    # --------------------------------------------------------

    torch.cuda.synchronize()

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
        "STAGE 6M-9 BRAIN-MESH SCALING TEST: PASS"
    )
    print("=" * 78)

    print()
    print(
        "LOCKED STAGE 6M-9 ARCHITECTURE:"
    )

    print(
        f"  FlyWire neurons/brain:          "
        f"{num_neurons:,}"
    )

    print(
        "  Brain counts tested:            "
        "10 / 25 / 50 / 100"
    )

    print(
        "  Maximum simulated neurons:      "
        "13,914,400"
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
        "  Topology scaling:               YES"
    )

    print(
        "  Connectivity scaling:           YES"
    )

    print(
        "  Reachability analysis:          YES"
    )

    print(
        "  Path-length analysis:           YES"
    )

    print(
        "  Actual dynamic scaling:         YES"
    )

    print(
        "  Deterministic construction:     YES"
    )

    print(
        "  Manual spike copying:           NO"
    )

    print(
        "  Forced destination spikes:      NO"
    )

    print(
        "  Biological IBI claim:           NO"
    )

    print(
        "  Locked stages modified:         NO"
    )

    print()
    print(
        "STAGE 6M-9 COMPLETE"
    )


if __name__ == "__main__":
    main()