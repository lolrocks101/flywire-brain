"""
connectome/test_stage6m4_gpu_full_brain_step.py

STAGE 6M-4
GPU-NATIVE FULL FLYWIRE BRAIN STEP

Purpose
-------
Combine the previously validated components into one GPU-native
simulation timestep for 100 independent FlyWire FAFB brains.

Pipeline
--------
    previous spikes
          |
          v
    six NT sparse GPU propagations
          |
          v
    synaptic events
          |
          v
    exponential synaptic state
          |
          v
    excitatory/inhibitory current
          |
          v
    GPU LIF membrane integration
          |
          v
    new spikes

Architecture
------------
    100 independent brains
    139,144 neurons / brain
    13,914,400 simulated neurons total
    3,732,460 unique NT edges
    six GPU sparse CSR matrices
    all dynamic state on GPU

Scientific boundary
-------------------
The biological source is the FlyWire FAFB connectome.

The neuron and synaptic dynamics are engineering models,
not complete biological reconstructions.

The 100 brains are independent simulations of the same
FlyWire-derived connectome.

Engineered inter-brain communication is NOT used in this stage.

This stage validates GPU execution of the full local brain
dynamics before adding the GPU IBI mesh.
"""

import gc
import time

import numpy as np
import torch

from connectome.full_nt_connectome import FullFAFBNTConnectome


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

CONNECTION_FILE = (
    "data/flywire_test/connections_princeton.download"
)

CELL_TYPE_FILE = (
    "data/flywire_test/consolidated_cell_types.download"
)

DEVICE = "cuda"

NUM_BRAINS = 100

NUM_STEPS = 100

# LIF parameters.
#
# These match the Stage 2 model defaults.
TAU_M = 20.0
V_REST = 0.0
V_THRESHOLD = 1.0
V_RESET = 0.0
REFRACTORY_STEPS = 2
DT = 1.0
R_MEM = 1.0

ALPHA = DT / TAU_M

# Synaptic time constants.
#
# These are the Stage 4 synaptic-state values.
TAU_SYN = {
    "ACH": 5.0,
    "GLUT": 5.0,
    "GABA": 10.0,
    "DA": 100.0,
    "SER": 100.0,
    "OCT": 100.0,
}

# Network gains.
#
# Excitatory channels contribute positively.
# GABA contributes negatively.
#
# DA/SER/OCT maintain their own synaptic state but do not
# directly contribute to membrane current in this simplified
# Stage 4 model.
SYNAPTIC_GAINS = {
    "ACH": 0.001,
    "GLUT": 0.001,
    "GABA": -0.001,
    "DA": 0.0,
    "SER": 0.0,
    "OCT": 0.0,
}

RTOL = 1e-4
ATOL = 1e-5


# ---------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------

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


# ---------------------------------------------------------------------
# Build connectome
# ---------------------------------------------------------------------

def build_connectome():

    print("=" * 70)
    print("Building full FAFB connectome...")
    print("=" * 70)

    connectome = FullFAFBNTConnectome(
        CONNECTION_FILE,
        CELL_TYPE_FILE,
    )

    connectome.build()

    print()

    return connectome


# ---------------------------------------------------------------------
# SciPy CSR -> CUDA sparse CSR
# ---------------------------------------------------------------------

def scipy_to_cuda_csr(
    matrix,
):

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


# ---------------------------------------------------------------------
# Upload connectome
# ---------------------------------------------------------------------

def build_gpu_matrices(
    connectome,
):

    print("=" * 70)
    print("Uploading six NT matrices to GPU")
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
            f"{matrix.nnz:,} edges "
            f"-> CUDA CSR "
            f"in {elapsed:.3f} s"
        )

    free, total = cuda_memory()

    print()

    print(
        f"GPU free after connectome upload: "
        f"{free:.3f} GB / {total:.3f} GB"
    )

    print()

    return gpu_matrices


# ---------------------------------------------------------------------
# Create deterministic 100-brain input state
# ---------------------------------------------------------------------

def create_initial_spikes(
    num_neurons,
):

    """
    Create a [neurons, brains] spike tensor.

    Brain 0 receives the controlled source spike used in
    previous FlyWire tests.

    The remaining brains receive deterministic independent
    source patterns.

    This is an initialization condition only.
    """

    spikes = torch.zeros(
        (
            num_neurons,
            NUM_BRAINS,
        ),
        dtype=torch.float32,
        device=DEVICE,
    )

    for brain_idx in range(NUM_BRAINS):

        sources = [
            brain_idx,
            brain_idx + 100,
            brain_idx + 1000,
            brain_idx + 10000,
            brain_idx + 50000,
        ]

        for source in sources:

            source_idx = (
                source % num_neurons
            )

            spikes[
                source_idx,
                brain_idx
            ] = 1.0

    return spikes


# ---------------------------------------------------------------------
# Allocate full GPU dynamic state
# ---------------------------------------------------------------------

def allocate_dynamic_state(
    num_neurons,
):

    print("=" * 70)
    print("Allocating GPU dynamic state")
    print("=" * 70)

    shape = (
        num_neurons,
        NUM_BRAINS,
    )

    # Membrane voltage.
    voltage = torch.full(
        shape,
        V_REST,
        dtype=torch.float32,
        device=DEVICE,
    )

    # Refractory countdown.
    refractory = torch.zeros(
        shape,
        dtype=torch.int64,
        device=DEVICE,
    )

    # Six independent synaptic state tensors.
    synaptic_state = {}

    for nt in TAU_SYN:

        synaptic_state[nt] = (
            torch.zeros(
                shape,
                dtype=torch.float32,
                device=DEVICE,
            )
        )

    spikes = torch.zeros(
        shape,
        dtype=torch.float32,
        device=DEVICE,
    )

    print(
        f"Dynamic state shape: {shape}"
    )

    print(
        f"Voltage: "
        f"{gb(voltage.numel() * voltage.element_size()):.3f} GB"
    )

    print(
        f"Refractory: "
        f"{gb(refractory.numel() * refractory.element_size()):.3f} GB"
    )

    syn_bytes = sum(
        state.numel() * state.element_size()
        for state in synaptic_state.values()
    )

    print(
        f"Six synaptic states: "
        f"{gb(syn_bytes):.3f} GB"
    )

    print(
        f"Spikes: "
        f"{gb(spikes.numel() * spikes.element_size()):.3f} GB"
    )

    print()

    return (
        voltage,
        refractory,
        synaptic_state,
        spikes,
    )


# ---------------------------------------------------------------------
# GPU full brain timestep
# ---------------------------------------------------------------------

@torch.no_grad()
def gpu_brain_step(
    gpu_matrices,
    synaptic_state,
    voltage,
    refractory,
    previous_spikes,
):
    """
    Execute one complete GPU-native brain timestep.

    Input:
        previous_spikes [neurons, brains]

    Output:
        new_spikes [neurons, brains]

    Pipeline:
        sparse NT propagation
        -> synaptic event
        -> exponential decay
        -> membrane current
        -> LIF
        -> spike
    """

    # -------------------------------------------------------------
    # NT propagation + synaptic state update
    # -------------------------------------------------------------

    current = torch.zeros_like(
        voltage
    )

    new_synaptic_state = {}

    for nt in gpu_matrices:

        # Propagate previous spikes through the real
        # FlyWire-derived NT-specific connectome.
        event = torch.sparse.mm(
            gpu_matrices[nt],
            previous_spikes,
        )

        # Exponential synaptic decay:
        #
        # state[t] =
        #     state[t-1] * exp(-dt/tau)
        #     + event[t]
        #
        decay = np.exp(
            -DT / TAU_SYN[nt]
        )

        state = (
            synaptic_state[nt] * decay
            + event
        )

        new_synaptic_state[nt] = state

        # Only ACH, GLUT and GABA directly contribute
        # to the membrane current in this simplified model.
        gain = SYNAPTIC_GAINS[nt]

        if gain != 0.0:

            current = (
                current
                + gain * state
            )

    # -------------------------------------------------------------
    # LIF membrane integration
    # -------------------------------------------------------------

    not_refractory = (
        refractory <= 0
    )

    dv = (
        ALPHA
        * (
            -(voltage - V_REST)
            + R_MEM * current
        )
    )

    updated_voltage = (
        voltage + dv
    )

    reset_voltage = (
        torch.full_like(
            voltage,
            V_RESET,
        )
    )

    voltage = torch.where(
        not_refractory,
        updated_voltage,
        reset_voltage,
    )

    # -------------------------------------------------------------
    # Spike detection
    # -------------------------------------------------------------

    spikes_bool = (
        voltage >= V_THRESHOLD
    ) & not_refractory

    spikes = spikes_bool.to(
        torch.float32
    )

    # Reset spiking neurons.
    voltage = torch.where(
        spikes_bool,
        reset_voltage,
        voltage,
    )

    # -------------------------------------------------------------
    # Refractory update
    # -------------------------------------------------------------

    refractory = torch.where(
        spikes_bool,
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
        new_synaptic_state,
        spikes,
        current,
    )


# ---------------------------------------------------------------------
# CPU reference for one brain
# ---------------------------------------------------------------------

def cpu_brain_step(
    connectome,
    synaptic_state,
    voltage,
    refractory,
    previous_spikes,
):
    """
    CPU reference implementation of exactly the same simplified
    full brain timestep.

    Used to validate GPU dynamics on a representative brain.
    """

    current = np.zeros_like(
        voltage,
        dtype=np.float32,
    )

    new_synaptic_state = {}

    for nt in connectome.NT_TYPES:

        matrix = (
            connectome.matrices[nt]
        )

        event = (
            matrix
            @ previous_spikes
        ).astype(
            np.float32
        )

        decay = np.exp(
            -DT / TAU_SYN[nt]
        )

        state = (
            synaptic_state[nt]
            * decay
            + event
        )

        new_synaptic_state[nt] = state

        gain = SYNAPTIC_GAINS[nt]

        if gain != 0.0:

            current += (
                gain * state
            )

    not_refractory = (
        refractory <= 0
    )

    dv = (
        ALPHA
        * (
            -(voltage - V_REST)
            + R_MEM * current
        )
    )

    updated_voltage = (
        voltage + dv
    )

    voltage = np.where(
        not_refractory,
        updated_voltage,
        V_RESET,
    ).astype(
        np.float32
    )

    spikes_bool = (
        voltage >= V_THRESHOLD
    ) & not_refractory

    spikes = (
        spikes_bool.astype(
            np.float32
        )
    )

    voltage = np.where(
        spikes_bool,
        V_RESET,
        voltage,
    ).astype(
        np.float32
    )

    refractory = np.where(
        spikes_bool,
        REFRACTORY_STEPS,
        np.maximum(
            refractory - 1,
            0,
        ),
    ).astype(
        np.int64
    )

    return (
        voltage,
        refractory,
        new_synaptic_state,
        spikes,
        current,
    )


# ---------------------------------------------------------------------
# GPU vs CPU correctness
# ---------------------------------------------------------------------

def test_gpu_cpu_full_step(
    connectome,
    gpu_matrices,
):

    print("=" * 70)
    print("GPU vs CPU FULL-BRAIN STEP VALIDATION")
    print("=" * 70)

    num_neurons = len(
        connectome.neuron_ids
    )

    # Use one representative brain.
    brain_idx = 0

    initial_spikes = (
        create_initial_spikes(
            num_neurons
        )
    )

    gpu_spikes = (
        initial_spikes[:, brain_idx]
    )

    # CPU initial state.
    cpu_voltage = np.full(
        num_neurons,
        V_REST,
        dtype=np.float32,
    )

    cpu_refractory = np.zeros(
        num_neurons,
        dtype=np.int64,
    )

    cpu_synaptic_state = {
        nt: np.zeros(
            num_neurons,
            dtype=np.float32,
        )
        for nt in TAU_SYN
    }

    cpu_previous_spikes = (
        gpu_spikes
        .detach()
        .cpu()
        .numpy()
        .astype(
            np.float32
        )
    )

    # GPU initial state.
    gpu_voltage = torch.full(
        (num_neurons, 1),
        V_REST,
        dtype=torch.float32,
        device=DEVICE,
    )

    gpu_refractory = torch.zeros(
        (num_neurons, 1),
        dtype=torch.int64,
        device=DEVICE,
    )

    gpu_synaptic_state = {
        nt: torch.zeros(
            (num_neurons, 1),
            dtype=torch.float32,
            device=DEVICE,
        )
        for nt in TAU_SYN
    }

    gpu_previous_spikes = (
        gpu_spikes
        .reshape(-1, 1)
    )

    for step in range(5):

        (
            cpu_voltage,
            cpu_refractory,
            cpu_synaptic_state,
            cpu_spikes,
            cpu_current,
        ) = cpu_brain_step(
            connectome,
            cpu_synaptic_state,
            cpu_voltage,
            cpu_refractory,
            cpu_previous_spikes,
        )

        (
            gpu_voltage,
            gpu_refractory,
            gpu_synaptic_state,
            gpu_spikes,
            gpu_current,
        ) = gpu_brain_step(
            gpu_matrices,
            gpu_synaptic_state,
            gpu_voltage,
            gpu_refractory,
            gpu_previous_spikes,
        )

        torch.cuda.synchronize()

        # ---------------------------------------------------------
        # Voltage comparison
        # ---------------------------------------------------------

        gpu_voltage_np = (
            gpu_voltage[:, 0]
            .detach()
            .cpu()
            .numpy()
        )

        voltage_error = np.max(
            np.abs(
                cpu_voltage
                - gpu_voltage_np
            )
        )

        assert np.allclose(
            cpu_voltage,
            gpu_voltage_np,
            rtol=RTOL,
            atol=ATOL,
        )

        # ---------------------------------------------------------
        # Spike comparison
        # ---------------------------------------------------------

        gpu_spikes_np = (
            gpu_spikes[:, 0]
            .detach()
            .cpu()
            .numpy()
        )

        assert np.array_equal(
            cpu_spikes,
            gpu_spikes_np,
        )

        # ---------------------------------------------------------
        # Current comparison
        # ---------------------------------------------------------

        gpu_current_np = (
            gpu_current[:, 0]
            .detach()
            .cpu()
            .numpy()
        )

        current_error = np.max(
            np.abs(
                cpu_current
                - gpu_current_np
            )
        )

        assert np.allclose(
            cpu_current,
            gpu_current_np,
            rtol=RTOL,
            atol=ATOL,
        )

        # ---------------------------------------------------------
        # Synaptic-state comparison
        # ---------------------------------------------------------

        for nt in TAU_SYN:

            gpu_state_np = (
                gpu_synaptic_state[nt][:, 0]
                .detach()
                .cpu()
                .numpy()
            )

            assert np.allclose(
                cpu_synaptic_state[nt],
                gpu_state_np,
                rtol=RTOL,
                atol=ATOL,
            )

        # ---------------------------------------------------------
        # Refractory comparison
        # ---------------------------------------------------------

        gpu_refractory_np = (
            gpu_refractory[:, 0]
            .detach()
            .cpu()
            .numpy()
        )

        assert np.array_equal(
            cpu_refractory,
            gpu_refractory_np,
        )

        print(
            f"[PASS] Step {step + 1}: "
            f"CPU/GPU full dynamics match "
            f"(voltage error "
            f"{voltage_error:.8f}, "
            f"current error "
            f"{current_error:.8f})"
        )

        cpu_previous_spikes = (
            cpu_spikes
        )

        gpu_previous_spikes = (
            gpu_spikes
        )

    print()

    print(
        "[PASS] Complete GPU brain timestep "
        "matches CPU reference"
    )

    print()


# ---------------------------------------------------------------------
# Actual 100-brain simulation
# ---------------------------------------------------------------------

def run_100_brain_simulation(
    connectome,
    gpu_matrices,
    num_neurons,
):

    print("=" * 70)
    print("100-BRAIN GPU FULL-DYNAMICS SIMULATION")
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
        f"Simulation steps: "
        f"{NUM_STEPS}"
    )

    print()

    (
        voltage,
        refractory,
        synaptic_state,
        spikes,
    ) = allocate_dynamic_state(
        num_neurons
    )

    # Initial controlled activity.
    spikes = create_initial_spikes(
        num_neurons
    )

    torch.cuda.synchronize()

    total_spikes = 0

    peak_voltage = 0.0

    peak_current = 0.0

    step_times = []

    print(
        "Running full GPU simulation..."
    )

    for step in range(
        NUM_STEPS
    ):

        torch.cuda.synchronize()

        start = time.perf_counter()

        (
            voltage,
            refractory,
            synaptic_state,
            new_spikes,
            current,
        ) = gpu_brain_step(
            gpu_matrices,
            synaptic_state,
            voltage,
            refractory,
            spikes,
        )

        torch.cuda.synchronize()

        elapsed = (
            time.perf_counter()
            - start
        )

        step_times.append(
            elapsed * 1000.0
        )

        spikes = new_spikes

        step_spikes = int(
            torch.count_nonzero(
                spikes
            ).item()
        )

        total_spikes += (
            step_spikes
        )

        step_peak_voltage = (
            torch.max(
                torch.abs(
                    voltage
                )
            ).item()
        )

        step_peak_current = (
            torch.max(
                torch.abs(
                    current
                )
            ).item()
        )

        peak_voltage = max(
            peak_voltage,
            step_peak_voltage,
        )

        peak_current = max(
            peak_current,
            step_peak_current,
        )

        if (
            step < 5
            or (step + 1) % 10 == 0
        ):

            print(
                f"  Step {step + 1:03d}: "
                f"{step_spikes:,} spikes | "
                f"peak |V| "
                f"{step_peak_voltage:.6f} | "
                f"peak |I| "
                f"{step_peak_current:.6f} | "
                f"{step_times[-1]:.4f} ms"
            )

    torch.cuda.synchronize()

    avg_step_ms = (
        sum(step_times)
        / len(step_times)
    )

    print()

    print(
        f"Total spikes: "
        f"{total_spikes:,}"
    )

    print(
        f"Peak membrane magnitude: "
        f"{peak_voltage:.6f}"
    )

    print(
        f"Peak current magnitude: "
        f"{peak_current:.6f}"
    )

    print(
        f"Average full-brain GPU step: "
        f"{avg_step_ms:.4f} ms"
    )

    print()

    return (
        avg_step_ms,
        total_spikes,
        voltage,
        synaptic_state,
        spikes,
    )


# ---------------------------------------------------------------------
# Independent brain-state test
# ---------------------------------------------------------------------

def test_independent_brain_states(
    final_voltage,
    final_spikes,
):

    print("=" * 70)
    print("100-BRAIN STATE INDEPENDENCE TEST")
    print("=" * 70)

    comparisons = [
        (0, 1),
        (0, 50),
        (1, 99),
        (50, 99),
    ]

    for a, b in comparisons:

        voltage_equal = torch.equal(
            final_voltage[:, a],
            final_voltage[:, b],
        )

        spikes_equal = torch.equal(
            final_spikes[:, a],
            final_spikes[:, b],
        )

        assert not (
            voltage_equal
            and spikes_equal
        ), (
            f"Brains {a} and {b} "
            f"unexpectedly have identical "
            f"final dynamic states."
        )

        print(
            f"[PASS] Brain {a:02d} and "
            f"Brain {b:02d} remain "
            f"independent"
        )

    print()


# ---------------------------------------------------------------------
# Deterministic replay
# ---------------------------------------------------------------------

def deterministic_replay(
    gpu_matrices,
    num_neurons,
):

    print("=" * 70)
    print("GPU FULL-DYNAMICS DETERMINISTIC REPLAY")
    print("=" * 70)

    def run_short():

        (
            voltage,
            refractory,
            synaptic_state,
            spikes,
        ) = allocate_dynamic_state(
            num_neurons
        )

        spikes = create_initial_spikes(
            num_neurons
        )

        for _ in range(10):

            (
                voltage,
                refractory,
                synaptic_state,
                spikes,
                current,
            ) = gpu_brain_step(
                gpu_matrices,
                synaptic_state,
                voltage,
                refractory,
                spikes,
            )

        torch.cuda.synchronize()

        return (
            voltage.clone(),
            refractory.clone(),
            {
                nt: state.clone()
                for nt, state
                in synaptic_state.items()
            },
            spikes.clone(),
        )

    result_a = run_short()

    cleanup_cuda()

    # Re-uploading is not required for correctness,
    # but the matrices remain logically identical.
    result_b = run_short()

    voltage_a, refractory_a, states_a, spikes_a = (
        result_a
    )

    voltage_b, refractory_b, states_b, spikes_b = (
        result_b
    )

    assert torch.equal(
        voltage_a,
        voltage_b,
    )

    assert torch.equal(
        refractory_a,
        refractory_b,
    )

    assert torch.equal(
        spikes_a,
        spikes_b,
    )

    for nt in states_a:

        assert torch.equal(
            states_a[nt],
            states_b[nt],
        )

    print(
        "[PASS] Voltage deterministic"
    )

    print(
        "[PASS] Refractory state deterministic"
    )

    print(
        "[PASS] Synaptic states deterministic"
    )

    print(
        "[PASS] Spikes deterministic"
    )

    print()

    print(
        "[PASS] Full GPU brain dynamics "
        "are deterministic"
    )

    print()


# ---------------------------------------------------------------------
# Memory report
# ---------------------------------------------------------------------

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


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():

    cleanup_cuda()

    if not torch.cuda.is_available():

        print(
            "[FAIL] CUDA is not available."
        )

        raise SystemExit(1)

    print("=" * 70)
    print(
        "STAGE 6M-4 - "
        "GPU-NATIVE FULL FLYWIRE BRAIN STEP"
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

    # -------------------------------------------------------------
    # Connectome
    # -------------------------------------------------------------

    connectome = build_connectome()

    num_neurons = len(
        connectome.neuron_ids
    )

    assert num_neurons == 139144

    print(
        f"[PASS] FAFB population: "
        f"{num_neurons:,}"
    )

    print()

    # -------------------------------------------------------------
    # GPU connectome
    # -------------------------------------------------------------

    gpu_matrices = (
        build_gpu_matrices(
            connectome
        )
    )

    # -------------------------------------------------------------
    # CPU/GPU full timestep validation
    # -------------------------------------------------------------

    test_gpu_cpu_full_step(
        connectome,
        gpu_matrices,
    )

    # -------------------------------------------------------------
    # Full 100-brain GPU dynamics
    # -------------------------------------------------------------

    (
        avg_step_ms,
        total_spikes,
        final_voltage,
        final_synaptic_state,
        final_spikes,
    ) = run_100_brain_simulation(
        connectome,
        gpu_matrices,
        num_neurons,
    )

    # -------------------------------------------------------------
    # Independent dynamic states
    # -------------------------------------------------------------

    test_independent_brain_states(
        final_voltage,
        final_spikes,
    )

    # -------------------------------------------------------------
    # Deterministic replay
    # -------------------------------------------------------------

    deterministic_replay(
        gpu_matrices,
        num_neurons,
    )

    # -------------------------------------------------------------
    # Memory
    # -------------------------------------------------------------

    memory_report()

    # -------------------------------------------------------------
    # Final
    # -------------------------------------------------------------

    cleanup_cuda()

    print("=" * 70)
    print(
        "STAGE 6M-4 "
        "GPU FULL-BRAIN STEP TEST: PASS"
    )
    print("=" * 70)

    print()

    print(
        "LOCKED STAGE 6M-4 ARCHITECTURE:"
    )

    print(
        f"  FAFB neurons/brain:             "
        f"{num_neurons:,}"
    )

    print(
        f"  Independent brains:             "
        f"{NUM_BRAINS}"
    )

    print(
        f"  Total simulated neurons:        "
        f"{num_neurons * NUM_BRAINS:,}"
    )

    print(
        "  Shared GPU connectome:          YES"
    )

    print(
        "  Six NT propagation:             YES"
    )

    print(
        "  GPU synaptic state:             YES"
    )

    print(
        "  GPU excitatory/inhibitory:      YES"
    )

    print(
        "  GPU LIF membrane dynamics:      YES"
    )

    print(
        "  GPU spike generation:           YES"
    )

    print(
        "  Full timestep CPU validated:    YES"
    )

    print(
        "  Independent brain states:       YES"
    )

    print(
        "  Deterministic replay:           YES"
    )

    print(
        "  Engineered IBI:                 NO"
    )

    print(
        "  Locked stages modified:         NO"
    )

    print()

    print(
        f"  Average GPU full step:          "
        f"{avg_step_ms:.4f} ms"
    )

    print(
        f"  Total spikes during test:       "
        f"{total_spikes:,}"
    )

    print()

    print(
        "STAGE 6M-4 COMPLETE"
    )


if __name__ == "__main__":
    main()