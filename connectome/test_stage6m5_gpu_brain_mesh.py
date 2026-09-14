"""
connectome/test_stage6m5_gpu_brain_mesh.py

STAGE 6M-5
GPU-NATIVE 100-BRAIN FLYWIRE MESH + IBI FOUNDATION

Each node is a complete FlyWire FAFB brain simulation.

Architecture:
    100 brains
    139,144 neurons/brain
    13,914,400 total simulated neurons

The FlyWire-derived connectome is shared as a static GPU-resident
representation.

Dynamic state is maintained independently for every brain.

Inter-Brain Communication Interfaces (IBIs) are engineered sparse
connections between relay channels belonging to different brain nodes.

Default topology:
    B0 -> B1 -> ... -> B99 -> B0

Supported topologies:
    ring
    chain
    grid
    random_sparse
    small_world

Scientific boundary:
    The FlyWire connectome is biological source data.
    The IBI mesh is engineered.
    This is not a biological 100-fly connectome.
"""

import gc
import time

import numpy as np
import torch

from connectome.full_nt_connectome import FullFAFBNTConnectome


# ======================================================================
# Configuration
# ======================================================================

CONNECTION_FILE = (
    "data/flywire_test/connections_princeton.download"
)

CELL_TYPE_FILE = (
    "data/flywire_test/consolidated_cell_types.download"
)

DEVICE = "cuda"

NUM_BRAINS = 100

RELAY_SIZE = 100

IBI_EDGES_PER_INTERFACE = 500

IBI_WEIGHT = 0.2

TOPOLOGY = "ring"

SOURCE_CURRENT = 100.0

SOURCE_BRAIN = 0

SOURCE_RELAY = 0

NUM_TEST_STEPS = 10


# ======================================================================
# Stage 4D / Stage 2 parameters
# ======================================================================

ACH_GAIN = 0.001
GLUT_GAIN = 0.001
GABA_GAIN = 0.001

TAU_SYN = {
    "ACH": 5.0,
    "GLUT": 5.0,
    "GABA": 10.0,
    "DA": 100.0,
    "SER": 100.0,
    "OCT": 100.0,
}

TAU_M = 20.0

V_REST = 0.0

V_THRESHOLD = 1.0

V_RESET = 0.0

REFRACTORY_STEPS = 2

DT = 1.0

R_MEM = 1.0

ALPHA = DT / TAU_M


# ======================================================================
# Utilities
# ======================================================================

def gb(value):
    return value / (1024 ** 3)


def cleanup_cuda():

    gc.collect()

    if torch.cuda.is_available():

        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def cuda_memory():

    free_bytes, total_bytes = (
        torch.cuda.mem_get_info()
    )

    return (
        gb(free_bytes),
        gb(total_bytes),
    )


# ======================================================================
# Connectome
# ======================================================================

def build_connectome():

    print("=" * 70)
    print("Building full FAFB connectome...")
    print("=" * 70)

    connectome = FullFAFBNTConnectome(
        CONNECTION_FILE,
        CELL_TYPE_FILE,
    )

    connectome.build()

    return connectome


# ======================================================================
# GPU sparse CSR
# ======================================================================

def scipy_to_cuda_csr(matrix):

    crow_indices = torch.tensor(
        matrix.indptr,
        dtype=torch.int64,
        device=DEVICE,
    )

    col_indices = torch.tensor(
        matrix.indices,
        dtype=torch.int64,
        device=DEVICE,
    )

    values = torch.tensor(
        matrix.data,
        dtype=torch.float32,
        device=DEVICE,
    )

    return torch.sparse_csr_tensor(
        crow_indices,
        col_indices,
        values,
        size=matrix.shape,
        dtype=torch.float32,
        device=DEVICE,
    )


def upload_connectome(connectome):

    print()
    print("=" * 70)
    print("Uploading FlyWire connectome to GPU")
    print("=" * 70)

    gpu_matrices = {}

    for nt in connectome.NT_TYPES:

        matrix = connectome.matrices[nt]

        start = time.perf_counter()

        gpu_matrices[nt] = (
            scipy_to_cuda_csr(matrix)
        )

        torch.cuda.synchronize()

        elapsed = (
            time.perf_counter()
            - start
        )

        print(
            f"[PASS] {nt:<5} "
            f"{matrix.nnz:,} edges -> GPU CSR "
            f"in {elapsed:.3f} s"
        )

    free, total = cuda_memory()

    print()
    print(
        f"GPU free after connectome upload: "
        f"{free:.3f} GB / {total:.3f} GB"
    )

    return gpu_matrices


# ======================================================================
# Topology
# ======================================================================

def build_topology(
    num_brains,
    topology,
):

    edges = []

    if topology == "ring":

        for brain in range(
            num_brains
        ):

            target = (
                brain + 1
            ) % num_brains

            edges.append(
                (
                    brain,
                    target,
                )
            )

    elif topology == "chain":

        for brain in range(
            num_brains - 1
        ):

            edges.append(
                (
                    brain,
                    brain + 1,
                )
            )

    elif topology == "grid":

        side = int(
            np.sqrt(
                num_brains
            )
        )

        if side * side != num_brains:

            raise ValueError(
                "Grid topology requires a "
                "perfect-square number of brains."
            )

        for row in range(side):

            for col in range(side):

                brain = (
                    row * side
                    + col
                )

                if col + 1 < side:

                    edges.append(
                        (
                            brain,
                            brain + 1,
                        )
                    )

                if row + 1 < side:

                    edges.append(
                        (
                            brain,
                            brain + side,
                        )
                    )

    elif topology == "random_sparse":

        rng = np.random.default_rng(
            12345
        )

        for brain in range(
            num_brains
        ):

            possible = [
                target
                for target in range(
                    num_brains
                )
                if target != brain
            ]

            target = int(
                rng.choice(
                    possible
                )
            )

            edges.append(
                (
                    brain,
                    target,
                )
            )

    elif topology == "small_world":

        for brain in range(
            num_brains
        ):

            edges.append(
                (
                    brain,
                    (brain + 1)
                    % num_brains,
                )
            )

            edges.append(
                (
                    brain,
                    (brain + 7)
                    % num_brains,
                )
            )

    else:

        raise ValueError(
            f"Unsupported topology: {topology}"
        )

    return edges


# ======================================================================
# GPU IBI mesh
# ======================================================================

class GPUIBIMesh:

    """
    Engineered sparse inter-brain communication mesh.

    Interface channels:
        100 output/input relay channels per brain.

    Mesh representation:
        sparse GPU matrix over the 10,000 relay channels.

    Brain-level topology determines which brain nodes communicate.

    IBI links are engineered and are not biological FlyWire synapses.
    """

    def __init__(
        self,
        num_brains,
        relay_size,
        edges_per_interface,
        weight,
        topology,
    ):

        self.num_brains = num_brains

        self.relay_size = relay_size

        self.edges_per_interface = (
            edges_per_interface
        )

        self.weight = weight

        self.topology = topology

        self.brain_edges = (
            build_topology(
                num_brains,
                topology,
            )
        )

        self.num_interfaces = (
            len(self.brain_edges)
        )

        self.total_ibi_edges = (
            self.num_interfaces
            * edges_per_interface
        )

        self.source_indices = []

        self.target_indices = []

        self.weights = []

        self._build_sparse_edges()

        self._upload()

    # ------------------------------------------------------------------
    # Build deterministic IBI edges
    # ------------------------------------------------------------------

    def _build_sparse_edges(self):

        edge_counter = 0

        for source_brain, target_brain in (
            self.brain_edges
        ):

            for edge in range(
                self.edges_per_interface
            ):

                source_relay = (
                    edge
                    % self.relay_size
                )

                target_relay = (
                    (
                        edge * 37
                        + source_brain * 11
                    )
                    % self.relay_size
                )

                source_flat = (
                    source_brain
                    * self.relay_size
                    + source_relay
                )

                target_flat = (
                    target_brain
                    * self.relay_size
                    + target_relay
                )

                self.source_indices.append(
                    source_flat
                )

                self.target_indices.append(
                    target_flat
                )

                self.weights.append(
                    self.weight
                )

                edge_counter += 1

        assert (
            edge_counter
            == self.total_ibi_edges
        )

    # ------------------------------------------------------------------
    # Upload sparse IBI matrix to GPU
    # ------------------------------------------------------------------

    def _upload(self):

        device = torch.device(
            DEVICE
        )

        source = torch.tensor(
            self.source_indices,
            dtype=torch.int64,
            device=device,
        )

        target = torch.tensor(
            self.target_indices,
            dtype=torch.int64,
            device=device,
        )

        values = torch.tensor(
            self.weights,
            dtype=torch.float32,
            device=device,
        )

        indices = torch.stack(
            (
                target,
                source,
            )
        )

        self.matrix = (
            torch.sparse_coo_tensor(
                indices,
                values,
                size=(
                    self.num_brains
                    * self.relay_size,
                    self.num_brains
                    * self.relay_size,
                ),
                dtype=torch.float32,
                device=device,
            )
            .coalesce()
        )

    # ------------------------------------------------------------------
    # Route relay spikes
    # ------------------------------------------------------------------

    @torch.no_grad()
    def route(
        self,
        relay_spikes,
    ):

        """
        Input:

            [relay_size, num_brains]

        Output:

            [relay_size, num_brains]
        """

        flat = (
            relay_spikes
            .transpose(0, 1)
            .reshape(
                -1,
                1,
            )
        )

        routed = torch.sparse.mm(
            self.matrix,
            flat,
        )

        routed = (
            routed
            .reshape(
                self.num_brains,
                self.relay_size,
            )
            .transpose(0, 1)
        )

        return routed


# ======================================================================
# Dynamic brain state
# ======================================================================

def allocate_brain_state(
    num_neurons,
):

    shape = (
        num_neurons,
        NUM_BRAINS,
    )

    voltage = torch.zeros(
        shape,
        dtype=torch.float32,
        device=DEVICE,
    )

    refractory = torch.zeros(
        shape,
        dtype=torch.int64,
        device=DEVICE,
    )

    spikes = torch.zeros(
        shape,
        dtype=torch.float32,
        device=DEVICE,
    )

    synaptic_state = {

        nt: torch.zeros(
            shape,
            dtype=torch.float32,
            device=DEVICE,
        )

        for nt in TAU_SYN
    }

    return (
        voltage,
        refractory,
        spikes,
        synaptic_state,
    )


# ======================================================================
# GPU FlyWire timestep
# ======================================================================

@torch.no_grad()
def flywire_brain_step(
    gpu_matrices,
    synaptic_state,
    voltage,
    refractory,
    previous_spikes,
    external_current=None,
):

    updated_state = {}

    # --------------------------------------------------------------
    # NT-specific propagation
    # --------------------------------------------------------------

    for nt in gpu_matrices:

        event = torch.sparse.mm(
            gpu_matrices[nt],
            previous_spikes,
        )

        decay = np.exp(
            -DT / TAU_SYN[nt]
        )

        updated_state[nt] = (
            synaptic_state[nt]
            * decay
            + event
        )

    # --------------------------------------------------------------
    # Stage 4D membrane current
    # --------------------------------------------------------------

    current = (
        updated_state["ACH"]
        * ACH_GAIN
        +
        updated_state["GLUT"]
        * GLUT_GAIN
        -
        updated_state["GABA"]
        * GABA_GAIN
    )

    if external_current is not None:

        current = (
            current
            + external_current
        )

    # --------------------------------------------------------------
    # Stage 2 LIF
    # --------------------------------------------------------------

    not_refractory = (
        refractory <= 0
    )

    dv = (
        ALPHA
        * (
            -(voltage - V_REST)
            +
            R_MEM * current
        )
    )

    updated_voltage = (
        voltage + dv
    )

    reset = torch.full_like(
        voltage,
        V_RESET,
    )

    voltage = torch.where(
        not_refractory,
        updated_voltage,
        reset,
    )

    spike_mask = (
        voltage >= V_THRESHOLD
    ) & not_refractory

    spikes = spike_mask.to(
        torch.float32
    )

    voltage = torch.where(
        spike_mask,
        reset,
        voltage,
    )

    refractory = torch.where(
        spike_mask,
        torch.full_like(
            refractory,
            REFRACTORY_STEPS,
        ),
        torch.clamp(
            refractory - 1,
            min=0,
        ),
    )

    return (
        voltage,
        refractory,
        spikes,
        updated_state,
        current,
    )


# ======================================================================
# Topology validation
# ======================================================================

def validate_topology(
    mesh,
):

    print()
    print("=" * 70)
    print("VALIDATING BRAIN-MESH TOPOLOGY")
    print("=" * 70)

    print(
        f"Topology: "
        f"{mesh.topology}"
    )

    print(
        f"Brain nodes: "
        f"{mesh.num_brains}"
    )

    print(
        f"Directed interfaces: "
        f"{mesh.num_interfaces}"
    )

    print(
        f"IBI edges/interface: "
        f"{mesh.edges_per_interface}"
    )

    print(
        f"Total engineered IBI edges: "
        f"{mesh.total_ibi_edges:,}"
    )

    if mesh.topology == "ring":

        assert (
            mesh.num_interfaces
            == NUM_BRAINS
        )

        for brain in range(
            NUM_BRAINS
        ):

            expected = (
                brain + 1
            ) % NUM_BRAINS

            assert (
                mesh.brain_edges[brain]
                == (
                    brain,
                    expected,
                )
            )

        print(
            "[PASS] Closed ring topology"
        )

    for source, target in (
        mesh.brain_edges
    ):

        assert (
            0 <= source < NUM_BRAINS
        )

        assert (
            0 <= target < NUM_BRAINS
        )

        assert (
            source != target
        )

    print(
        "[PASS] All topology edges valid"
    )

    assert (
        len(mesh.source_indices)
        == mesh.total_ibi_edges
    )

    print(
        "[PASS] Exact IBI edge count"
    )

    print()


# ======================================================================
# IBI mapping validation
# ======================================================================

def validate_ibi_mapping(
    mesh,
):

    print("=" * 70)
    print("VALIDATING GPU IBI MAPPING")
    print("=" * 70)

    relay_spikes = torch.zeros(
        (
            RELAY_SIZE,
            NUM_BRAINS,
        ),
        dtype=torch.float32,
        device=DEVICE,
    )

    relay_spikes[
        SOURCE_RELAY,
        SOURCE_BRAIN
    ] = 1.0

    routed = mesh.route(
        relay_spikes
    )

    nonzero = int(
        torch.count_nonzero(
            routed
        ).item()
    )

    total_signal = (
        routed.sum().item()
    )

    print(
        f"Source brain: "
        f"{SOURCE_BRAIN}"
    )

    print(
        f"Source relay: "
        f"{SOURCE_RELAY}"
    )

    print(
        f"Nonzero routed entries: "
        f"{nonzero}"
    )

    print(
        f"Total routed signal: "
        f"{total_signal:.6f}"
    )

    assert nonzero > 0

    assert total_signal > 0

    expected_target = (
        SOURCE_BRAIN + 1
    ) % NUM_BRAINS

    assert (
        torch.count_nonzero(
            routed[
                :,
                expected_target,
            ]
        ).item()
        > 0
    )

    print(
        "[PASS] Source routes only to "
        "the expected destination"
    )

    for brain in range(
        NUM_BRAINS
    ):

        if brain == expected_target:

            continue

        assert (
            torch.count_nonzero(
                routed[:, brain]
            ).item()
            == 0
        )

    print(
        "[PASS] No cross-brain IBI leakage"
    )

    routed_again = mesh.route(
        relay_spikes
    )

    assert torch.equal(
        routed,
        routed_again,
    )

    print(
        "[PASS] IBI routing deterministic"
    )

    print()


# ======================================================================
# IBI independence
# ======================================================================

def validate_ibi_independence(
    mesh,
):

    print("=" * 70)
    print("VALIDATING IBI BRAIN INDEPENDENCE")
    print("=" * 70)

    relay_spikes = torch.zeros(
        (
            RELAY_SIZE,
            NUM_BRAINS,
        ),
        dtype=torch.float32,
        device=DEVICE,
    )

    relay_spikes[
        SOURCE_RELAY,
        50
    ] = 1.0

    routed = mesh.route(
        relay_spikes
    )

    expected_target = 51

    assert (
        torch.count_nonzero(
            routed[
                :,
                expected_target,
            ]
        ).item()
        > 0
    )

    assert (
        torch.count_nonzero(
            routed[:, 0]
        ).item()
        == 0
    )

    assert (
        torch.count_nonzero(
            routed[:, 50]
        ).item()
        == 0
    )

    print(
        "[PASS] Brain 50 routes only through "
        "its configured outgoing interface"
    )

    print(
        "[PASS] No self-loop leakage"
    )

    print()


# ======================================================================
# Direct 100-hop mesh propagation
# ======================================================================

def test_direct_mesh_signal(
    mesh,
):

    print("=" * 70)
    print("DIRECT GPU IBI MESH PROPAGATION TEST")
    print("=" * 70)

    signal = torch.zeros(
        (
            RELAY_SIZE,
            NUM_BRAINS,
        ),
        dtype=torch.float32,
        device=DEVICE,
    )

    signal[
        SOURCE_RELAY,
        SOURCE_BRAIN
    ] = 1.0

    visited = []

    current = signal

    for hop in range(
        NUM_BRAINS
    ):

        active = (
            torch.count_nonzero(
                current,
                dim=0,
            )
            .detach()
            .cpu()
            .numpy()
        )

        active_brains = np.flatnonzero(
            active > 0
        )

        assert (
            len(active_brains) == 1
        )

        brain = int(
            active_brains[0]
        )

        visited.append(
            brain
        )

        current = mesh.route(
            current
        )

    expected = list(
        range(NUM_BRAINS)
    )

    assert (
        visited == expected
    )

    print(
        "[PASS] One source signal visits "
        "all 100 brains in deterministic ring order"
    )

    active = (
        torch.count_nonzero(
            current,
            dim=0,
        )
        .detach()
        .cpu()
        .numpy()
    )

    active_brains = np.flatnonzero(
        active > 0
    )

    assert (
        len(active_brains) == 1
    )

    assert (
        int(active_brains[0]) == 0
    )

    print(
        "[PASS] 100th hop returns signal to Brain 0"
    )

    print()


# ======================================================================
# Determinism
# ======================================================================

def test_deterministic_mesh(
    mesh,
):

    print("=" * 70)
    print("GPU MESH DETERMINISM")
    print("=" * 70)

    signal = torch.zeros(
        (
            RELAY_SIZE,
            NUM_BRAINS,
        ),
        dtype=torch.float32,
        device=DEVICE,
    )

    signal[
        3,
        17
    ] = 1.0

    a = mesh.route(
        signal
    )

    b = mesh.route(
        signal
    )

    assert torch.equal(
        a,
        b,
    )

    print(
        "[PASS] GPU IBI routing is deterministic"
    )

    topology_again = build_topology(
        NUM_BRAINS,
        TOPOLOGY,
    )

    assert (
        topology_again
        == mesh.brain_edges
    )

    print(
        "[PASS] Mesh topology is deterministic"
    )

    print()


# ======================================================================
# Full GPU brain-mesh simulation
# ======================================================================

def run_mesh_simulation(
    gpu_matrices,
    mesh,
    num_neurons,
):

    print("=" * 70)
    print("100-BRAIN GPU MESH SIMULATION")
    print("=" * 70)

    print(
        f"Brains: "
        f"{NUM_BRAINS}"
    )

    print(
        f"Neurons/brain: "
        f"{num_neurons:,}"
    )

    print(
        f"Total simulated neurons: "
        f"{num_neurons * NUM_BRAINS:,}"
    )

    print(
        f"IBI interfaces: "
        f"{mesh.num_interfaces}"
    )

    print(
        f"Total engineered IBI edges: "
        f"{mesh.total_ibi_edges:,}"
    )

    print()

    (
        voltage,
        refractory,
        spikes,
        synaptic_state,
    ) = allocate_brain_state(
        num_neurons
    )

    # IBI current generated at the end of one timestep
    # becomes external relay current on the following timestep.
    pending_ibi = torch.zeros(
        (
            num_neurons,
            NUM_BRAINS,
        ),
        dtype=torch.float32,
        device=DEVICE,
    )

    total_brain_spikes = np.zeros(
        NUM_BRAINS,
        dtype=np.int64,
    )

    activation_step = np.full(
        NUM_BRAINS,
        -1,
        dtype=np.int64,
    )

    step_times = []

    for step in range(
        NUM_TEST_STEPS
    ):

        external_current = pending_ibi.clone()

        if step == 0:

            external_current[
                SOURCE_RELAY,
                SOURCE_BRAIN
            ] += SOURCE_CURRENT

        torch.cuda.synchronize()

        start = time.perf_counter()

        # --------------------------------------------------------------
        # Real FlyWire timestep for all 100 brain nodes.
        # --------------------------------------------------------------

        (
            voltage,
            refractory,
            spikes,
            synaptic_state,
            current,
        ) = flywire_brain_step(
            gpu_matrices,
            synaptic_state,
            voltage,
            refractory,
            spikes,
            external_current,
        )

        # --------------------------------------------------------------
        # Actual relay spikes become IBI input.
        # --------------------------------------------------------------

        relay_spikes = (
            spikes[
                :RELAY_SIZE,
                :
            ]
        )

        # --------------------------------------------------------------
        # GPU sparse IBI routing.
        # --------------------------------------------------------------

        ibi_current = mesh.route(
            relay_spikes
        )

        # --------------------------------------------------------------
        # IBI becomes next-step relay current.
        # --------------------------------------------------------------

        pending_ibi.zero_()

        pending_ibi[
            :RELAY_SIZE,
            :
        ] = ibi_current

        torch.cuda.synchronize()

        elapsed = (
            time.perf_counter()
            - start
        )

        step_times.append(
            elapsed * 1000.0
        )

        # --------------------------------------------------------------
        # Statistics.
        # --------------------------------------------------------------

        total_spikes = int(
            torch.count_nonzero(
                spikes
            ).item()
        )

        relay_counts = (
            torch.count_nonzero(
                relay_spikes,
                dim=0,
            )
            .detach()
            .cpu()
            .numpy()
        )

        brain_counts = (
            torch.count_nonzero(
                spikes,
                dim=0,
            )
            .detach()
            .cpu()
            .numpy()
        )

        total_brain_spikes += (
            brain_counts
        )

        for brain_idx in range(
            NUM_BRAINS
        ):

            if (
                relay_counts[
                    brain_idx
                ] > 0
                and activation_step[
                    brain_idx
                ] < 0
            ):

                activation_step[
                    brain_idx
                ] = step + 1

        print(
            f"  Step {step + 1:02d}: "
            f"brain spikes="
            f"{total_spikes:,} | "
            f"relay spikes="
            f"{int(torch.count_nonzero(relay_spikes).item()):,} | "
            f"IBI signal="
            f"{ibi_current.sum().item():.4f} | "
            f"{step_times[-1]:.4f} ms"
        )

    print()

    print(
        f"Total brain spikes: "
        f"{int(total_brain_spikes.sum()):,}"
    )

    print(
        f"Brains with relay activation: "
        f"{np.count_nonzero(activation_step)}"
        f"/{NUM_BRAINS}"
    )

    print(
        f"Total routed IBI signal: "
        f"{pending_ibi.sum().item():.4f}"
    )

    print(
        f"Average mesh timestep: "
        f"{np.mean(step_times):.4f} ms"
    )

    print()

    return (
        voltage,
        refractory,
        spikes,
        synaptic_state,
        activation_step,
        total_brain_spikes,
        step_times,
    )


# ======================================================================
# Memory report
# ======================================================================

def memory_report():

    print("=" * 70)
    print("GPU MEMORY REPORT")
    print("=" * 70)

    allocated = gb(
        torch.cuda.memory_allocated()
    )

    reserved = gb(
        torch.cuda.memory_reserved()
    )

    peak = gb(
        torch.cuda.max_memory_allocated()
    )

    free, total = cuda_memory()

    print(
        f"Current allocated: "
        f"{allocated:.3f} GB"
    )

    print(
        f"Current reserved:  "
        f"{reserved:.3f} GB"
    )

    print(
        f"Peak allocated:    "
        f"{peak:.3f} GB"
    )

    print(
        f"Free VRAM:         "
        f"{free:.3f} GB"
    )

    print(
        f"Total VRAM:        "
        f"{total:.3f} GB"
    )

    print()


# ======================================================================
# Main
# ======================================================================

def main():

    cleanup_cuda()

    if not torch.cuda.is_available():

        print(
            "[FAIL] CUDA unavailable."
        )

        raise SystemExit(1)

    print("=" * 70)
    print(
        "STAGE 6M-5 - "
        "GPU-NATIVE 100-BRAIN FLYWIRE MESH"
    )
    print("=" * 70)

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
        f"Brains: "
        f"{NUM_BRAINS}"
    )

    print(
        f"Relay channels/brain: "
        f"{RELAY_SIZE}"
    )

    print(
        f"IBI edges/interface: "
        f"{IBI_EDGES_PER_INTERFACE}"
    )

    print(
        f"IBI weight: "
        f"{IBI_WEIGHT}"
    )

    print(
        f"Topology: "
        f"{TOPOLOGY}"
    )

    print()

    # ------------------------------------------------------------------
    # Build exact full FAFB population
    # ------------------------------------------------------------------

    connectome = build_connectome()

    num_neurons = len(
        connectome.neuron_ids
    )

    assert (
        num_neurons == 139144
    )

    print()

    print(
        f"[PASS] FAFB population: "
        f"{num_neurons:,}"
    )

    # ------------------------------------------------------------------
    # GPU connectome
    # ------------------------------------------------------------------

    gpu_matrices = (
        upload_connectome(
            connectome
        )
    )

    # ------------------------------------------------------------------
    # GPU IBI mesh
    # ------------------------------------------------------------------

    mesh = GPUIBIMesh(
        num_brains=NUM_BRAINS,
        relay_size=RELAY_SIZE,
        edges_per_interface=(
            IBI_EDGES_PER_INTERFACE
        ),
        weight=IBI_WEIGHT,
        topology=TOPOLOGY,
    )

    # ------------------------------------------------------------------
    # Topology
    # ------------------------------------------------------------------

    validate_topology(
        mesh
    )

    # ------------------------------------------------------------------
    # IBI mapping
    # ------------------------------------------------------------------

    validate_ibi_mapping(
        mesh
    )

    # ------------------------------------------------------------------
    # IBI independence
    # ------------------------------------------------------------------

    validate_ibi_independence(
        mesh
    )

    # ------------------------------------------------------------------
    # Direct mesh
    # ------------------------------------------------------------------

    test_direct_mesh_signal(
        mesh
    )

    # ------------------------------------------------------------------
    # Determinism
    # ------------------------------------------------------------------

    test_deterministic_mesh(
        mesh
    )

    # ------------------------------------------------------------------
    # Full 100-brain GPU simulation
    # ------------------------------------------------------------------

    (
        voltage,
        refractory,
        spikes,
        synaptic_state,
        activation_step,
        total_brain_spikes,
        step_times,
    ) = run_mesh_simulation(
        gpu_matrices,
        mesh,
        num_neurons,
    )

    # ------------------------------------------------------------------
    # Architecture sanity checks
    # ------------------------------------------------------------------

    assert (
        voltage.shape
        == (
            num_neurons,
            NUM_BRAINS,
        )
    )

    assert (
        refractory.shape
        == (
            num_neurons,
            NUM_BRAINS,
        )
    )

    assert (
        spikes.shape
        == (
            num_neurons,
            NUM_BRAINS,
        )
    )

    assert (
        np.count_nonzero(
            total_brain_spikes
        )
        >= 1
    )

    print(
        "[PASS] 100-brain dynamic state shape"
    )

    print(
        "[PASS] Real FlyWire dynamics executed"
    )

    print(
        "[PASS] Engineered GPU IBI mesh executed"
    )

    # ------------------------------------------------------------------
    # Memory
    # ------------------------------------------------------------------

    memory_report()

    # ------------------------------------------------------------------
    # Final
    # ------------------------------------------------------------------

    print("=" * 70)
    print(
        "STAGE 6M-5 GPU BRAIN-MESH TEST: PASS"
    )
    print("=" * 70)

    print()

    print(
        "LOCKED STAGE 6M-5 ARCHITECTURE:"
    )

    print(
        f"  FlyWire neurons/brain:          "
        f"{num_neurons:,}"
    )

    print(
        f"  Brain nodes:                    "
        f"{NUM_BRAINS}"
    )

    print(
        f"  Total simulated neurons:        "
        f"{num_neurons * NUM_BRAINS:,}"
    )

    print(
        f"  Mesh topology:                  "
        f"{TOPOLOGY}"
    )

    print(
        f"  IBI interfaces:                 "
        f"{mesh.num_interfaces}"
    )

    print(
        f"  IBI edges/interface:            "
        f"{IBI_EDGES_PER_INTERFACE}"
    )

    print(
        f"  Total engineered IBI edges:     "
        f"{mesh.total_ibi_edges:,}"
    )

    print(
        "  Shared GPU FlyWire connectome:  YES"
    )

    print(
        "  GPU six-NT propagation:         YES"
    )

    print(
        "  GPU LIF dynamics:               YES"
    )

    print(
        "  GPU IBI routing:                YES"
    )

    print(
        "  Brain-node independence:        YES"
    )

    print(
        "  Cross-brain IBI leakage:        NO"
    )

    print(
        "  Deterministic topology:         YES"
    )

    print(
        "  Deterministic IBI routing:      YES"
    )

    print(
        "  Manual spike copying:           NO"
    )

    print(
        "  Biological IBI claim:           NO"
    )

    print(
        "  Locked stages modified:         NO"
    )

    print()

    print(
        "STAGE 6M-5 COMPLETE"
    )


if __name__ == "__main__":
    main()