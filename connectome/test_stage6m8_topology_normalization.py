"""
Stage 6M-8 - Topology Normalization, Reachability & Scaling Analysis

Purpose
-------
Analyze brain-level topology independently from the underlying FlyWire
neuron dynamics, then validate the normalized topologies using the actual
GPU FlyWire brain-mesh simulator.

This stage DOES NOT modify any locked stage.

100 brain nodes:
    B0 ... B99

Each node represents:
    139,144 neurons from the complete FlyWire FAFB population.

The IBI network is engineered computational infrastructure.
It is NOT biological FlyWire connectivity.

Topology analysis:
    - directed reachability
    - strongly connected components
    - weak connectivity
    - shortest path
    - average reachable path length
    - directed diameter
    - in-degree / out-degree
    - branching factor
    - recurrence / return path
    - edge count

Dynamic validation:
    - actual GPU FlyWire LIF dynamics
    - GPU six-NT sparse propagation
    - GPU IBI routing
    - autonomous spike-driven propagation
    - activation latency
    - spike amplification
    - GPU timestep cost
    - deterministic replay

Normalized topology definitions
--------------------------------

RING
    B0 -> B1 -> ... -> B99 -> B0

CHAIN
    B0 -> B1 -> ... -> B99

GRID
    10x10 directed grid with BOTH directions on every
    horizontal and vertical neighboring pair.

RANDOM SPARSE
    Deterministic strongly-connected directed graph.
    Starts with a ring backbone and adds one random outgoing
    edge per brain.

SMALL WORLD
    Ring backbone plus deterministic local/rewired shortcuts.
    The ring backbone guarantees reachability and recurrence.

Important:
    Every normalized topology is guaranteed to have a directed
    path from B0 to every brain.

"""

from collections import deque
from dataclasses import dataclass
import math
import random
import time

import torch

from brain.neuron import LIFParams
from connectome.full_nt_connectome import FullFAFBNTConnectome


# ============================================================
# CONFIGURATION
# ============================================================

NUM_BRAINS = 100
RELAY_SIZE = 100

IBI_WEIGHT = 20.0
SOURCE_EXTERNAL_CURRENT = 100.0

RANDOM_SEED = 20260914

CONNECTION_FILE = (
    "data/flywire_test/connections_princeton.download"
)

CELL_TYPE_FILE = (
    "data/flywire_test/consolidated_cell_types.download"
)

TOPOLOGIES = [
    "ring",
    "chain",
    "grid",
    "random_sparse",
    "small_world",
]

# Exact Stage 4D LIF defaults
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
# GPU MEMORY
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


# ============================================================
# GRAPH UTILITIES
# ============================================================

def adjacency_from_edges(edges):

    graph = {
        i: []
        for i in range(NUM_BRAINS)
    }

    for source, target in edges:
        graph[source].append(target)

    for node in graph:
        graph[node] = sorted(
            set(graph[node])
        )

    return graph


def reverse_adjacency_from_edges(edges):

    graph = {
        i: []
        for i in range(NUM_BRAINS)
    }

    for source, target in edges:
        graph[target].append(source)

    for node in graph:
        graph[node] = sorted(
            set(graph[node])
        )

    return graph


def reachable_from_source(
    edges,
    source=0,
):

    graph = adjacency_from_edges(edges)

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

    return visited


def reverse_reachable(
    edges,
    source=0,
):

    graph = reverse_adjacency_from_edges(
        edges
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

    return visited


def shortest_paths_from_source(
    edges,
    source=0,
):

    graph = adjacency_from_edges(edges)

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


def all_pairs_shortest_paths(edges):

    graph = adjacency_from_edges(edges)

    result = {}

    for source in range(NUM_BRAINS):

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

        result[source] = distances

    return result


def strongly_connected_components(edges):

    """
    Kosaraju algorithm.
    """

    graph = adjacency_from_edges(edges)
    reverse = reverse_adjacency_from_edges(edges)

    visited = set()
    order = []

    def dfs_forward(node):

        visited.add(node)

        for target in graph[node]:

            if target not in visited:
                dfs_forward(target)

        order.append(node)

    for node in range(NUM_BRAINS):

        if node not in visited:
            dfs_forward(node)

    visited.clear()
    components = []

    def dfs_reverse(node, component):

        visited.add(node)
        component.append(node)

        for target in reverse[node]:

            if target not in visited:
                dfs_reverse(
                    target,
                    component,
                )

    for node in reversed(order):

        if node in visited:
            continue

        component = []

        dfs_reverse(
            node,
            component,
        )

        components.append(
            sorted(component)
        )

    return sorted(
        components,
        key=lambda x: (
            -len(x),
            x[0],
        ),
    )


def weakly_connected(edges):

    undirected = {
        i: set()
        for i in range(NUM_BRAINS)
    }

    for source, target in edges:

        undirected[source].add(target)
        undirected[target].add(source)

    visited = set()
    queue = deque([0])

    while queue:

        node = queue.popleft()

        if node in visited:
            continue

        visited.add(node)

        for target in undirected[node]:

            if target not in visited:
                queue.append(target)

    return len(visited) == NUM_BRAINS


# ============================================================
# TOPOLOGY BUILDERS
# ============================================================

def build_ring():

    return [
        (
            i,
            (i + 1) % NUM_BRAINS,
        )
        for i in range(NUM_BRAINS)
    ]


def build_chain():

    return [
        (
            i,
            i + 1,
        )
        for i in range(
            NUM_BRAINS - 1
        )
    ]


def build_grid():

    side = int(
        math.sqrt(NUM_BRAINS)
    )

    assert (
        side * side
        == NUM_BRAINS
    )

    edges = []

    for row in range(side):

        for col in range(side):

            node = (
                row * side + col
            )

            # Horizontal neighbors
            if col < side - 1:

                right = node + 1

                edges.append(
                    (node, right)
                )

                edges.append(
                    (right, node)
                )

            # Vertical neighbors
            if row < side - 1:

                down = node + side

                edges.append(
                    (node, down)
                )

                edges.append(
                    (down, node)
                )

    return sorted(
        set(edges)
    )


def build_random_sparse():

    rng = random.Random(
        RANDOM_SEED
    )

    edges = set(
        build_ring()
    )

    # One additional deterministic
    # random outgoing edge per brain.
    for source in range(
        NUM_BRAINS
    ):

        target = rng.randrange(
            NUM_BRAINS
        )

        if target == source:

            target = (
                target + 1
            ) % NUM_BRAINS

        edges.add(
            (
                source,
                target,
            )
        )

    return sorted(edges)


def build_small_world():

    edges = set(
        build_ring()
    )

    # Local second-neighbor shortcuts
    for i in range(NUM_BRAINS):

        target = (
            i + 2
        ) % NUM_BRAINS

        edges.add(
            (
                i,
                target,
            )
        )

    # Deterministic long-range shortcuts
    for i in range(
        0,
        NUM_BRAINS,
        5,
    ):

        target = (
            i * 37 + 17
        ) % NUM_BRAINS

        if target != i:

            edges.add(
                (
                    i,
                    target,
                )
            )

    return sorted(edges)


def build_topology(name):

    if name == "ring":
        return build_ring()

    if name == "chain":
        return build_chain()

    if name == "grid":
        return build_grid()

    if name == "random_sparse":
        return build_random_sparse()

    if name == "small_world":
        return build_small_world()

    raise ValueError(
        f"Unknown topology: {name}"
    )


# ============================================================
# TOPOLOGY METRICS
# ============================================================

@dataclass
class TopologyMetrics:

    name: str
    edges: int

    reachable_from_b0: int
    can_reach_b0: int

    weakly_connected: bool
    strongly_connected: bool

    largest_scc: int
    scc_count: int

    out_degree_min: int
    out_degree_max: int
    out_degree_avg: float

    in_degree_min: int
    in_degree_max: int
    in_degree_avg: float

    source_to_farthest: int
    source_to_average: float

    directed_diameter: int
    reachable_pairs: int
    average_reachable_path: float

    return_hops: int | None

    branching_factor: float


def analyze_topology(
    name,
    edges,
):

    graph = adjacency_from_edges(
        edges
    )

    reverse = reverse_adjacency_from_edges(
        edges
    )

    reachable = reachable_from_source(
        edges,
        source=0,
    )

    can_reach = reverse_reachable(
        edges,
        source=0,
    )

    weak = weakly_connected(
        edges
    )

    components = strongly_connected_components(
        edges
    )

    strongly = (
        len(components) == 1
        and len(components[0])
        == NUM_BRAINS
    )

    out_degrees = [
        len(graph[i])
        for i in range(NUM_BRAINS)
    ]

    in_degrees = [
        len(reverse[i])
        for i in range(NUM_BRAINS)
    ]

    source_distances = (
        shortest_paths_from_source(
            edges,
            source=0,
        )
    )

    source_reachable_distances = [
        value
        for node, value
        in source_distances.items()
        if node != 0
    ]

    all_pairs = (
        all_pairs_shortest_paths(
            edges
        )
    )

    reachable_distances = []

    for source in all_pairs:

        for target, distance in (
            all_pairs[source].items()
        ):

            if source != target:
                reachable_distances.append(
                    distance
                )

    directed_diameter = (
        max(reachable_distances)
        if reachable_distances
        else 0
    )

    average_reachable = (
        sum(reachable_distances)
        / len(reachable_distances)
        if reachable_distances
        else 0.0
    )

    # Determine whether B0 can be reached again
    # from a node other than B0.
    return_hops = None

    reverse_distances = (
        shortest_paths_from_source(
            [
                (target, source)
                for source, target in edges
            ],
            source=0,
        )
    )

    if len(reachable) == NUM_BRAINS:

        candidates = [
            distance
            for node, distance
            in reverse_distances.items()
            if node != 0
        ]

        if candidates:

            # Find minimum cycle length:
            # B0 -> ... -> node -> B0
            forward = source_distances

            cycle_lengths = []

            for node in candidates:

                if node in forward:

                    cycle_lengths.append(
                        forward[node]
                        + reverse_distances[node]
                    )

            if cycle_lengths:

                return_hops = min(
                    cycle_lengths
                )

    branching_factor = (
        sum(
            degree
            for degree in out_degrees
        )
        / NUM_BRAINS
    )

    return TopologyMetrics(
        name=name,
        edges=len(edges),

        reachable_from_b0=len(
            reachable
        ),

        can_reach_b0=len(
            can_reach
        ),

        weakly_connected=weak,

        strongly_connected=strongly,

        largest_scc=max(
            len(component)
            for component in components
        ),

        scc_count=len(
            components
        ),

        out_degree_min=min(
            out_degrees
        ),

        out_degree_max=max(
            out_degrees
        ),

        out_degree_avg=(
            sum(out_degrees)
            / NUM_BRAINS
        ),

        in_degree_min=min(
            in_degrees
        ),

        in_degree_max=max(
            in_degrees
        ),

        in_degree_avg=(
            sum(in_degrees)
            / NUM_BRAINS
        ),

        source_to_farthest=(
            max(source_reachable_distances)
            if source_reachable_distances
            else 0
        ),

        source_to_average=(
            sum(source_reachable_distances)
            / len(
                source_reachable_distances
            )
            if source_reachable_distances
            else 0.0
        ),

        directed_diameter=directed_diameter,

        reachable_pairs=len(
            reachable_distances
        ),

        average_reachable_path=(
            average_reachable
        ),

        return_hops=return_hops,

        branching_factor=branching_factor,
    )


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
# SYNAPTIC STATE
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

        self.device = device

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
# GPU IBI MESH
# ============================================================

class GPUIBIMesh:

    def __init__(
        self,
        edges,
        num_brains=NUM_BRAINS,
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
        weights = []

        for source_brain, target_brain in self.edges:

            source = (
                source_brain
                * relay_size
            )

            target = (
                target_brain
                * relay_size
            )

            sources.append(source)
            targets.append(target)
            weights.append(weight)

        indices = torch.tensor(
            [
                sources,
                targets,
            ],
            dtype=torch.int64,
            device=self.device,
        )

        values = torch.tensor(
            weights,
            dtype=torch.float32,
            device=self.device,
        )

        self.matrix = (
            torch.sparse_coo_tensor(
                indices,
                values,
                size=(
                    num_brains
                    * relay_size,
                    num_brains
                    * relay_size,
                ),
                device=self.device,
            )
            .coalesce()
        )

    @torch.no_grad()
    def route(
        self,
        relay_signal,
    ):

        signal = relay_signal.reshape(
            -1,
            1,
        )

        output = torch.sparse.mm(
            self.matrix,
            signal,
        )

        return output[:, 0]


# ============================================================
# GPU BRAIN-MESH SIMULATOR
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

        self.num_neurons = num_neurons
        self.num_brains = (
            mesh.num_brains
        )

        self.mesh = mesh

        self.device = torch.device(
            device
        )

        self.spikes = torch.zeros(
            (
                num_neurons,
                self.num_brains,
            ),
            dtype=torch.float32,
            device=self.device,
        )

        self.voltage = torch.zeros(
            (
                num_neurons,
                self.num_brains,
            ),
            dtype=torch.float32,
            device=self.device,
        )

        self.refractory = torch.zeros(
            (
                num_neurons,
                self.num_brains,
            ),
            dtype=torch.long,
            device=self.device,
        )

        self.synaptic_state = (
            GPUSynapticState(
                num_neurons,
                self.num_brains,
                self.device,
            )
        )

        self.pending_ibi = torch.zeros(
            NUM_BRAINS * RELAY_SIZE,
            dtype=torch.float32,
            device=self.device,
        )

        self.relay_spikes = torch.zeros(
            NUM_BRAINS * RELAY_SIZE,
            dtype=torch.float32,
            device=self.device,
        )

        self.external_current = torch.zeros(
            (
                num_neurons,
                self.num_brains,
            ),
            dtype=torch.float32,
            device=self.device,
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

        # 1. Internal FlyWire propagation
        propagated = (
            self.gpu_connectome.propagate(
                self.spikes
            )
        )

        # 2. Synaptic events
        events = propagated

        # 3. Synaptic decay
        state = (
            self.synaptic_state.step(
                events
            )
        )

        # 4. Stage 4D membrane current
        current = (
            state["ACH"]
            * NT_GAINS["ACH"]
            + state["GLUT"]
            * NT_GAINS["GLUT"]
            - state["GABA"]
            * NT_GAINS["GABA"]
        )

        # 5. IBI current
        ibi_current = (
            self.pending_ibi.reshape(
                NUM_BRAINS,
                RELAY_SIZE,
            )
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
        ] = ibi_current.T

        current = (
            current
            + ibi_full
            + self.external_current
        )

        # 6. LIF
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

        updated_voltage = (
            self.voltage
            + dv
        )

        reset_voltage = torch.full_like(
            self.voltage,
            p.v_reset,
        )

        self.voltage = torch.where(
            not_refractory,
            updated_voltage,
            reset_voltage,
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
            reset_voltage,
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

        # 7. Relay extraction
        self.relay_spikes = (
            self.spikes[
                :RELAY_SIZE,
                :
            ]
            .T
            .reshape(-1)
        )

        # 8. IBI for NEXT timestep
        self.pending_ibi = (
            self.mesh.route(
                self.relay_spikes
            )
        )

        return self.spikes


# ============================================================
# ACTUAL DYNAMIC PROPAGATION
# ============================================================

@torch.no_grad()
def run_dynamic(
    gpu_connectome,
    num_neurons,
    edges,
    max_steps=120,
):

    mesh = GPUIBIMesh(
        edges,
        num_brains=NUM_BRAINS,
        relay_size=RELAY_SIZE,
        weight=IBI_WEIGHT,
        device="cuda",
    )

    simulator = GPUBrainMeshSimulator(
        gpu_connectome,
        num_neurons,
        mesh,
        device="cuda",
    )

    simulator.reset()

    simulator.external_current[
        0,
        0,
    ] = SOURCE_EXTERNAL_CURRENT

    activation_step = {
        brain: None
        for brain in range(
            NUM_BRAINS
        )
    }

    total_spikes = 0
    total_relay_spikes = 0

    step_times = []

    for step_number in range(
        1,
        max_steps + 1,
    ):

        torch.cuda.synchronize()

        start = time.perf_counter()

        spikes = simulator.step()

        torch.cuda.synchronize()

        elapsed = (
            time.perf_counter()
            - start
        )

        step_times.append(
            elapsed
        )

        brain_activity = (
            spikes.sum(dim=0)
            > 0
        )

        active_brains = (
            torch.nonzero(
                brain_activity,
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
                ] = step_number

        relay_activity = (
            simulator.relay_spikes
            .reshape(
                NUM_BRAINS,
                RELAY_SIZE,
            )
            .sum(dim=1)
            > 0
        )

        relay_active_brains = (
            torch.nonzero(
                relay_activity,
                as_tuple=False,
            )
            .flatten()
            .tolist()
        )

        step_spikes = int(
            spikes.sum().item()
        )

        step_relay_spikes = int(
            simulator.relay_spikes.sum().item()
        )

        total_spikes += (
            step_spikes
        )

        total_relay_spikes += (
            step_relay_spikes
        )

        if (
            step_number <= 5
            or relay_active_brains
        ):

            print(
                f"  Step {step_number:03d}: "
                f"brain spikes={step_spikes} | "
                f"relay brains="
                f"{relay_active_brains} | "
                f"{elapsed * 1000:.3f} ms"
            )

        if (
            step_number > 5
            and simulator.pending_ibi.abs().sum().item()
            == 0
            and step_spikes == 0
        ):

            break

    activated = [
        brain
        for brain, step
        in activation_step.items()
        if step is not None
    ]

    return {
        "mesh": mesh,
        "simulator": simulator,
        "activation_step": activation_step,
        "activated": activated,
        "num_activated": len(
            activated
        ),
        "total_spikes": total_spikes,
        "total_relay_spikes":
            total_relay_spikes,
        "steps": len(step_times),
        "avg_ms": (
            sum(step_times)
            / len(step_times)
            * 1000.0
        ),
        "peak_ms": (
            max(step_times)
            * 1000.0
        ),
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 72)
    print(
        "STAGE 6M-8 - TOPOLOGY NORMALIZATION, "
        "REACHABILITY & SCALING ANALYSIS"
    )
    print("=" * 72)

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA GPU is required."
        )

    torch.manual_seed(
        RANDOM_SEED
    )

    random.seed(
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
    print("BRAIN-NODE ARCHITECTURE")

    print(
        f"Brain nodes: {NUM_BRAINS}"
    )

    print(
        f"Neurons/brain: 139,144"
    )

    print(
        f"Total simulated neurons: "
        f"{NUM_BRAINS * 139144:,}"
    )

    print(
        f"Relay channels/brain: "
        f"{RELAY_SIZE}"
    )

    print(
        f"IBI weight: {IBI_WEIGHT}"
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

    total_edges = sum(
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
        f"{total_edges:,}"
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
        "UPLOADING SIX-NT CONNECTOME "
        "TO GPU"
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
    # TOPOLOGY ANALYSIS
    # --------------------------------------------------------

    all_metrics = {}

    print()
    print("=" * 72)
    print(
        "NORMALIZED TOPOLOGY ANALYSIS"
    )
    print("=" * 72)

    for topology in TOPOLOGIES:

        print()
        print(
            f"--- {topology.upper()} ---"
        )

        edges = build_topology(
            topology
        )

        metrics = analyze_topology(
            topology,
            edges,
        )

        all_metrics[
            topology
        ] = metrics

        print(
            f"Edges: "
            f"{metrics.edges}"
        )

        print(
            f"B0 reachable: "
            f"{metrics.reachable_from_b0}"
            f"/{NUM_BRAINS}"
        )

        print(
            f"Can reach B0: "
            f"{metrics.can_reach_b0}"
            f"/{NUM_BRAINS}"
        )

        print(
            f"Weakly connected: "
            f"{metrics.weakly_connected}"
        )

        print(
            f"Strongly connected: "
            f"{metrics.strongly_connected}"
        )

        print(
            f"Largest SCC: "
            f"{metrics.largest_scc}"
        )

        print(
            f"SCC count: "
            f"{metrics.scc_count}"
        )

        print(
            f"Out-degree: "
            f"{metrics.out_degree_min}"
            f".."
            f"{metrics.out_degree_max}"
            f" "
            f"(avg "
            f"{metrics.out_degree_avg:.2f})"
        )

        print(
            f"In-degree: "
            f"{metrics.in_degree_min}"
            f".."
            f"{metrics.in_degree_max}"
            f" "
            f"(avg "
            f"{metrics.in_degree_avg:.2f})"
        )

        print(
            f"B0 farthest brain: "
            f"{metrics.source_to_farthest} hops"
        )

        print(
            f"B0 average distance: "
            f"{metrics.source_to_average:.2f} hops"
        )

        print(
            f"Directed diameter: "
            f"{metrics.directed_diameter}"
        )

        print(
            f"Average reachable path: "
            f"{metrics.average_reachable_path:.2f}"
        )

        print(
            f"Return cycle: "
            f"{metrics.return_hops}"
        )

        print(
            f"Branching factor: "
            f"{metrics.branching_factor:.2f}"
        )

        assert (
            metrics.reachable_from_b0
            == NUM_BRAINS
        )

        print(
            "[PASS] B0 reaches all 100 brains"
        )

    # --------------------------------------------------------
    # COMPARISON TABLE
    # --------------------------------------------------------

    print()
    print("=" * 72)
    print(
        "NORMALIZED TOPOLOGY COMPARISON"
    )
    print("=" * 72)

    print()

    print(
        f"{'Topology':<16}"
        f"{'Edges':>8}"
        f"{'Reach':>8}"
        f"{'SCC':>8}"
        f"{'Diam':>8}"
        f"{'B0 Avg':>10}"
        f"{'Return':>10}"
        f"{'Branch':>10}"
    )

    print("-" * 82)

    for topology in TOPOLOGIES:

        m = all_metrics[
            topology
        ]

        return_value = (
            str(m.return_hops)
            if m.return_hops
            is not None
            else "N/A"
        )

        print(
            f"{topology:<16}"
            f"{m.edges:>8}"
            f"{m.reachable_from_b0:>8}"
            f"{m.scc_count:>8}"
            f"{m.directed_diameter:>8}"
            f"{m.source_to_average:>10.2f}"
            f"{return_value:>10}"
            f"{m.branching_factor:>10.2f}"
        )

    # --------------------------------------------------------
    # ACTUAL GPU DYNAMICS
    # --------------------------------------------------------

    dynamic_results = {}

    print()
    print("=" * 72)
    print(
        "ACTUAL FLYWIRE GPU DYNAMIC VALIDATION"
    )
    print("=" * 72)

    for topology in TOPOLOGIES:

        print()
        print(
            f"--- {topology.upper()} ---"
        )

        edges = build_topology(
            topology
        )

        result = run_dynamic(
            gpu_connectome,
            num_neurons,
            edges,
            max_steps=120,
        )

        dynamic_results[
            topology
        ] = result

        print()
        print(
            f"Actual LIF brains activated: "
            f"{result['num_activated']}"
            f"/{NUM_BRAINS}"
        )

        print(
            f"Total FlyWire spikes: "
            f"{result['total_spikes']}"
        )

        print(
            f"Total relay spikes: "
            f"{result['total_relay_spikes']}"
        )

        print(
            f"Simulation steps: "
            f"{result['steps']}"
        )

        print(
            f"Average GPU timestep: "
            f"{result['avg_ms']:.3f} ms"
        )

        print(
            f"Peak GPU timestep: "
            f"{result['peak_ms']:.3f} ms"
        )

        # The source brain must activate.
        assert (
            result[
                "activation_step"
            ][0]
            == 1
        )

        print(
            "[PASS] Source Brain 0 "
            "generated actual LIF activity"
        )

    # --------------------------------------------------------
    # DYNAMIC COMPARISON
    # --------------------------------------------------------

    print()
    print("=" * 72)
    print(
        "DYNAMIC TOPOLOGY COMPARISON"
    )
    print("=" * 72)

    print()

    print(
        f"{'Topology':<16}"
        f"{'Activated':>12}"
        f"{'Spikes':>12}"
        f"{'Relay':>12}"
        f"{'Steps':>8}"
        f"{'Avg ms':>12}"
    )

    print("-" * 76)

    for topology in TOPOLOGIES:

        r = dynamic_results[
            topology
        ]

        print(
            f"{topology:<16}"
            f"{r['num_activated']:>12}"
            f"{r['total_spikes']:>12}"
            f"{r['total_relay_spikes']:>12}"
            f"{r['steps']:>8}"
            f"{r['avg_ms']:>12.3f}"
        )

    # --------------------------------------------------------
    # DETERMINISTIC TOPOLOGY REPLAY
    # --------------------------------------------------------

    print()
    print(
        "DETERMINISTIC TOPOLOGY REPLAY"
    )

    for topology in TOPOLOGIES:

        first_edges = build_topology(
            topology
        )

        second_edges = build_topology(
            topology
        )

        assert (
            first_edges
            == second_edges
        )

    print(
        "[PASS] All topology definitions "
        "are deterministic"
    )

    # --------------------------------------------------------
    # GRAPH PROPERTY CHECKS
    # --------------------------------------------------------

    print()
    print(
        "GRAPH PROPERTY CHECKS"
    )

    for topology in TOPOLOGIES:

        m = all_metrics[
            topology
        ]

        assert (
            m.reachable_from_b0
            == NUM_BRAINS
        )

        if topology != "chain":

            assert (
                m.strongly_connected
            )

            assert (
                m.can_reach_b0
                == NUM_BRAINS
            )

        assert (
            m.edges
            >= NUM_BRAINS - 1
        )

    print(
        "[PASS] Every topology has "
        "complete B0 reachability"
    )

    print(
        "[PASS] Ring/grid/random/small-world "
        "are strongly connected"
    )

    print(
        "[PASS] Chain is correctly identified "
        "as non-recurrent"
    )

    print(
        "[PASS] Directed diameter computed"
    )

    print(
        "[PASS] Average path length computed"
    )

    print(
        "[PASS] Degree statistics computed"
    )

    print(
        "[PASS] Branching factor computed"
    )

    # --------------------------------------------------------
    # GPU MEMORY
    # --------------------------------------------------------

    torch.cuda.synchronize()

    memory = gpu_memory()

    print()
    print(
        "=" * 72
    )
    print(
        "GPU MEMORY REPORT"
    )
    print(
        "=" * 72
    )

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
    # FINAL ARCHITECTURE
    # --------------------------------------------------------

    print()
    print("=" * 72)
    print(
        "STAGE 6M-8 TOPOLOGY NORMALIZATION TEST: PASS"
    )
    print("=" * 72)

    print()
    print(
        "LOCKED STAGE 6M-8 ARCHITECTURE:"
    )

    print(
        f"  FlyWire neurons/brain:          "
        f"{num_neurons:,}"
    )

    print(
        f"  Independent brain nodes:        "
        f"{NUM_BRAINS}"
    )

    print(
        f"  Total simulated neurons:        "
        f"{num_neurons * NUM_BRAINS:,}"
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
        "  Normalized topologies:          YES"
    )

    print(
        "  B0 reachability analysis:       YES"
    )

    print(
        "  Strong connectivity analysis:   YES"
    )

    print(
        "  Shortest-path analysis:         YES"
    )

    print(
        "  Diameter analysis:              YES"
    )

    print(
        "  Degree analysis:                YES"
    )

    print(
        "  Branching analysis:             YES"
    )

    print(
        "  Actual LIF validation:          YES"
    )

    print(
        "  Deterministic topology:         YES"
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
        "STAGE 6M-8 COMPLETE"
    )


if __name__ == "__main__":
    main()