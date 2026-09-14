"""
connectome/test_stage6m3_100_brain_gpu_propagation.py

STAGE 6M-3
100-BRAIN GPU BATCH PROPAGATION

Purpose
-------
Test GPU propagation of the real FlyWire FAFB connectome across
100 independent simulated brains.

Architecture
------------
    100 independent brain states
            |
            v
    13,914,400 simulated neurons
            |
            v
    one shared FAFB connectome
            |
            v
    six GPU sparse CSR NT matrices
            |
            v
    batched GPU propagation

Important
---------
The connectome is shared because all 100 simulated brains use the
same FlyWire FAFB structural connectome.

The dynamic spike vectors are independent for every brain.

This stage does NOT implement the engineered IBI mesh yet.

Scientific boundary
-------------------
This is 100 independent simulations of the same FlyWire-derived
connectome executed in parallel on one GPU.

It is NOT a biological 100-fly network.

The GPU is computational infrastructure only.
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

NUM_ITERATIONS = 100

RTOL = 1e-4
ATOL = 1e-5


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def gb(value):
    return value / (1024 ** 3)


def cleanup_cuda():
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def cuda_memory():
    free_bytes, total_bytes = torch.cuda.mem_get_info()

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
# Convert SciPy CSR to CUDA sparse CSR
# ---------------------------------------------------------------------

def scipy_to_torch_sparse_csr(
    matrix,
    device,
):

    crow_indices = torch.tensor(
        matrix.indptr,
        dtype=torch.int64,
        device=device,
    )

    col_indices = torch.tensor(
        matrix.indices,
        dtype=torch.int64,
        device=device,
    )

    values = torch.tensor(
        matrix.data,
        dtype=torch.float32,
        device=device,
    )

    return torch.sparse_csr_tensor(
        crow_indices,
        col_indices,
        values,
        size=matrix.shape,
        device=device,
        dtype=torch.float32,
    )


# ---------------------------------------------------------------------
# Upload shared connectome
# ---------------------------------------------------------------------

def build_gpu_matrices(connectome):

    print("=" * 70)
    print("Uploading shared FAFB connectome to GPU")
    print("=" * 70)

    gpu_matrices = {}

    free_before, total = cuda_memory()

    print(
        f"GPU before upload: "
        f"{free_before:.3f} GB free / "
        f"{total:.3f} GB total"
    )

    print()

    for nt in connectome.NT_TYPES:

        matrix = connectome.matrices[nt]

        start = time.perf_counter()

        gpu_matrix = scipy_to_torch_sparse_csr(
            matrix,
            DEVICE,
        )

        torch.cuda.synchronize()

        elapsed = (
            time.perf_counter()
            - start
        )

        gpu_matrices[nt] = gpu_matrix

        print(
            f"[PASS] {nt:<5} "
            f"{matrix.nnz:,} edges "
            f"-> CUDA CSR "
            f"in {elapsed:.3f} s"
        )

    free_after, _ = cuda_memory()

    print()

    print(
        f"GPU after upload: "
        f"{free_after:.3f} GB free"
    )

    print()

    return gpu_matrices


# ---------------------------------------------------------------------
# Create 100 independent brain spike states
# ---------------------------------------------------------------------

def create_independent_spikes(
    num_brains,
    num_neurons,
):

    """
    Create:

        [num_neurons, num_brains]

    Each column represents one independent brain.

    The patterns are deterministic but intentionally different
    between brains.
    """

    spikes = torch.zeros(
        (
            num_neurons,
            num_brains,
        ),
        dtype=torch.float32,
        device=DEVICE,
    )

    # Each brain receives a deterministic set of source neurons.
    #
    # Brain b uses:
    #
    #   b
    #   b + 100
    #   b + 1000
    #   b + 10000
    #
    # modulo the FAFB population.
    #
    # This gives each brain a distinct input state while keeping
    # the total number of active sources controlled.

    for brain_idx in range(num_brains):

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
# CPU reference for selected brains
# ---------------------------------------------------------------------

def cpu_reference(
    connectome,
    spikes_cpu,
    brain_indices,
):

    results = {}

    for brain_idx in brain_indices:

        spike_vector = (
            spikes_cpu[:, brain_idx]
        )

        nt_results = {}

        for nt in connectome.NT_TYPES:

            matrix = (
                connectome.matrices[nt]
            )

            nt_results[nt] = (
                matrix @ spike_vector
            )

        results[brain_idx] = nt_results

    return results


# ---------------------------------------------------------------------
# GPU batched propagation
# ---------------------------------------------------------------------

def gpu_batched_propagation(
    connectome,
    gpu_matrices,
    spikes,
):

    results = {}

    for nt in connectome.NT_TYPES:

        result = torch.sparse.mm(
            gpu_matrices[nt],
            spikes,
        )

        results[nt] = result

    return results


# ---------------------------------------------------------------------
# Verify dimensions
# ---------------------------------------------------------------------

def test_dimensions(
    connectome,
    spikes,
    gpu_results,
):

    print("=" * 70)
    print("100-BRAIN GPU DIMENSION TEST")
    print("=" * 70)

    num_neurons = len(
        connectome.neuron_ids
    )

    expected_shape = (
        num_neurons,
        NUM_BRAINS,
    )

    print(
        f"Expected batch shape: "
        f"{expected_shape}"
    )

    assert spikes.shape == expected_shape

    print(
        "[PASS] Input spike tensor shape"
    )

    for nt in connectome.NT_TYPES:

        assert (
            gpu_results[nt].shape
            == expected_shape
        )

        print(
            f"[PASS] {nt:<5} output shape "
            f"{tuple(gpu_results[nt].shape)}"
        )

    print()


# ---------------------------------------------------------------------
# CPU/GPU numerical validation
# ---------------------------------------------------------------------

def test_cpu_gpu_correctness(
    connectome,
    spikes,
    gpu_results,
):

    print("=" * 70)
    print("100-BRAIN CPU vs GPU CORRECTNESS")
    print("=" * 70)

    num_neurons = len(
        connectome.neuron_ids
    )

    # Validate a representative subset.
    #
    # This avoids performing 100 separate CPU reference operations
    # when the GPU batch result itself is already the main target.
    #
    # We still validate several different brain positions.

    brain_indices = [
        0,
        1,
        25,
        50,
        75,
        99,
    ]

    spikes_cpu = (
        spikes
        .detach()
        .cpu()
        .numpy()
    )

    reference = cpu_reference(
        connectome,
        spikes_cpu,
        brain_indices,
    )

    all_passed = True

    for brain_idx in brain_indices:

        print(
            f"Brain {brain_idx:02d}:"
        )

        for nt in connectome.NT_TYPES:

            cpu_result = (
                reference[brain_idx][nt]
            )

            gpu_result = (
                gpu_results[nt][:, brain_idx]
                .detach()
                .cpu()
                .numpy()
            )

            max_error = np.max(
                np.abs(
                    cpu_result.astype(
                        np.float32
                    )
                    - gpu_result
                )
            )

            matches = np.allclose(
                cpu_result,
                gpu_result,
                rtol=RTOL,
                atol=ATOL,
            )

            if matches:

                print(
                    f"  [PASS] {nt:<5} "
                    f"max error "
                    f"{max_error:.8f}"
                )

            else:

                print(
                    f"  [FAIL] {nt:<5} "
                    f"max error "
                    f"{max_error:.8f}"
                )

                all_passed = False

    print()

    assert all_passed, (
        "CPU/GPU mismatch detected "
        "in 100-brain batch propagation."
    )

    print(
        "[PASS] Representative 100-brain "
        "CPU/GPU results match"
    )

    print()


# ---------------------------------------------------------------------
# Independence test
# ---------------------------------------------------------------------

def test_brain_independence(
    spikes,
    gpu_results,
):

    print("=" * 70)
    print("100-BRAIN INDEPENDENCE TEST")
    print("=" * 70)

    # Each brain receives a distinct deterministic input.
    #
    # We compare complete output vectors for several brain pairs.

    comparisons = [
        (0, 1),
        (0, 50),
        (1, 99),
        (50, 99),
    ]

    for a, b in comparisons:

        identical_all_nt = True

        for nt in gpu_results:

            va = gpu_results[nt][:, a]
            vb = gpu_results[nt][:, b]

            if not torch.equal(
                va,
                vb,
            ):
                identical_all_nt = False
                break

        assert not identical_all_nt, (
            f"Brains {a} and {b} unexpectedly "
            f"produced identical outputs."
        )

        print(
            f"[PASS] Brain {a:02d} and "
            f"Brain {b:02d} have independent "
            f"batch outputs"
        )

    print()


# ---------------------------------------------------------------------
# Cross-brain isolation
# ---------------------------------------------------------------------

def test_cross_brain_isolation(
    gpu_matrices,
    spikes,
):

    print("=" * 70)
    print("CROSS-BRAIN ISOLATION TEST")
    print("=" * 70)

    # Make a copy and modify only brain 0.
    modified = spikes.clone()

    # Add a controlled source spike to brain 0 only.
    num_neurons = spikes.shape[0]

    target_source = (
        min(12345, num_neurons - 1)
    )

    modified[
        target_source,
        0
    ] = modified[
        target_source,
        0
    ] + 1.0

    baseline_results = {}
    modified_results = {}

    for nt in gpu_matrices:

        baseline_results[nt] = (
            torch.sparse.mm(
                gpu_matrices[nt],
                spikes,
            )
        )

        modified_results[nt] = (
            torch.sparse.mm(
                gpu_matrices[nt],
                modified,
            )
        )

    torch.cuda.synchronize()

    for nt in gpu_matrices:

        # Brain 0 should be allowed to change.
        delta0 = torch.sum(
            torch.abs(
                modified_results[nt][:, 0]
                - baseline_results[nt][:, 0]
            )
        ).item()

        assert delta0 >= 0.0

        # Brains 1..99 must remain exactly unchanged.
        unchanged = torch.equal(
            modified_results[nt][:, 1:],
            baseline_results[nt][:, 1:],
        )

        assert unchanged, (
            f"Cross-brain leakage detected in {nt}."
        )

        print(
            f"[PASS] {nt:<5} "
            f"brain-0 modification does not "
            f"leak into brains 1-99"
        )

    print()


# ---------------------------------------------------------------------
# Benchmark GPU batched propagation
# ---------------------------------------------------------------------

def benchmark_gpu(
    connectome,
    gpu_matrices,
    spikes,
):

    print("=" * 70)
    print("100-BRAIN GPU BATCH BENCHMARK")
    print("=" * 70)

    # Warm-up.
    for nt in connectome.NT_TYPES:

        _ = torch.sparse.mm(
            gpu_matrices[nt],
            spikes,
        )

    torch.cuda.synchronize()

    print(
        "GPU warm-up complete."
    )

    start = time.perf_counter()

    for _ in range(NUM_ITERATIONS):

        for nt in connectome.NT_TYPES:

            _ = torch.sparse.mm(
                gpu_matrices[nt],
                spikes,
            )

    torch.cuda.synchronize()

    elapsed = (
        time.perf_counter()
        - start
    )

    avg_iteration_ms = (
        elapsed
        / NUM_ITERATIONS
        * 1000.0
    )

    per_brain_ms = (
        avg_iteration_ms
        / NUM_BRAINS
    )

    print(
        f"Brains: "
        f"{NUM_BRAINS}"
    )

    print(
        f"Neurons/brain: "
        f"{spikes.shape[0]:,}"
    )

    print(
        f"Total simulated neurons: "
        f"{spikes.shape[0] * NUM_BRAINS:,}"
    )

    print(
        f"Iterations: "
        f"{NUM_ITERATIONS}"
    )

    print(
        f"Six-NT batch propagation: "
        f"{avg_iteration_ms:.4f} ms"
    )

    print(
        f"Equivalent per-brain cost: "
        f"{per_brain_ms:.6f} ms"
    )

    print()

    return avg_iteration_ms


# ---------------------------------------------------------------------
# Sequential GPU comparison
# ---------------------------------------------------------------------

def benchmark_sequential_gpu(
    connectome,
    gpu_matrices,
    spikes,
):

    print("=" * 70)
    print("SEQUENTIAL GPU BASELINE")
    print("=" * 70)

    start = time.perf_counter()

    for _ in range(NUM_ITERATIONS):

        for brain_idx in range(
            NUM_BRAINS
        ):

            spike_vector = (
                spikes[:, brain_idx]
                .reshape(-1, 1)
            )

            for nt in connectome.NT_TYPES:

                _ = torch.sparse.mm(
                    gpu_matrices[nt],
                    spike_vector,
                )

    torch.cuda.synchronize()

    elapsed = (
        time.perf_counter()
        - start
    )

    avg_ms = (
        elapsed
        / NUM_ITERATIONS
        * 1000.0
    )

    print(
        f"Sequential 100-brain GPU time: "
        f"{avg_ms:.4f} ms"
    )

    print()

    return avg_ms


# ---------------------------------------------------------------------
# Deterministic replay
# ---------------------------------------------------------------------

def test_deterministic_replay(
    gpu_matrices,
    spikes,
):

    print("=" * 70)
    print("100-BRAIN GPU DETERMINISTIC REPLAY")
    print("=" * 70)

    for nt in gpu_matrices:

        result_a = torch.sparse.mm(
            gpu_matrices[nt],
            spikes,
        )

        result_b = torch.sparse.mm(
            gpu_matrices[nt],
            spikes,
        )

        torch.cuda.synchronize()

        if torch.equal(
            result_a,
            result_b,
        ):

            print(
                f"[PASS] {nt:<5} deterministic"
            )

        else:

            raise AssertionError(
                f"{nt} GPU replay mismatch."
            )

    print()

    print(
        "[PASS] All six NT batched GPU "
        "operations are deterministic"
    )

    print()


# ---------------------------------------------------------------------
# Memory report
# ---------------------------------------------------------------------

def memory_report():

    print("=" * 70)
    print("100-BRAIN GPU MEMORY REPORT")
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
        "STAGE 6M-3 - "
        "100-BRAIN GPU BATCH PROPAGATION"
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

    print(
        f"Number of brains: "
        f"{NUM_BRAINS}"
    )

    print()

    # -------------------------------------------------------------
    # Build real FAFB connectome
    # -------------------------------------------------------------

    connectome = build_connectome()

    num_neurons = len(
        connectome.neuron_ids
    )

    assert num_neurons == 139144, (
        f"Unexpected FAFB population: "
        f"{num_neurons}"
    )

    print(
        f"[PASS] FAFB population verified: "
        f"{num_neurons:,}"
    )

    print()

    # -------------------------------------------------------------
    # Upload one shared connectome
    # -------------------------------------------------------------

    gpu_matrices = build_gpu_matrices(
        connectome
    )

    # -------------------------------------------------------------
    # Create 100 independent brain states
    # -------------------------------------------------------------

    print("=" * 70)
    print("Creating 100 independent GPU brain states")
    print("=" * 70)

    spikes = create_independent_spikes(
        NUM_BRAINS,
        num_neurons,
    )

    print(
        f"Spike tensor shape: "
        f"{tuple(spikes.shape)}"
    )

    print(
        f"Total simulated neurons: "
        f"{num_neurons * NUM_BRAINS:,}"
    )

    active_spikes = int(
        torch.count_nonzero(
            spikes
        ).item()
    )

    print(
        f"Active source spikes: "
        f"{active_spikes:,}"
    )

    print(
        "[PASS] 100 independent GPU "
        "brain input states created"
    )

    print()

    # -------------------------------------------------------------
    # Batch propagation
    # -------------------------------------------------------------

    print("=" * 70)
    print("Running batched GPU propagation")
    print("=" * 70)

    gpu_results = (
        gpu_batched_propagation(
            connectome,
            gpu_matrices,
            spikes,
        )
    )

    torch.cuda.synchronize()

    print(
        "[PASS] Six-NT propagation completed "
        "for all 100 brains"
    )

    print()

    # -------------------------------------------------------------
    # Dimension checks
    # -------------------------------------------------------------

    test_dimensions(
        connectome,
        spikes,
        gpu_results,
    )

    # -------------------------------------------------------------
    # CPU vs GPU correctness
    # -------------------------------------------------------------

    test_cpu_gpu_correctness(
        connectome,
        spikes,
        gpu_results,
    )

    # -------------------------------------------------------------
    # Brain independence
    # -------------------------------------------------------------

    test_brain_independence(
        spikes,
        gpu_results,
    )

    # -------------------------------------------------------------
    # Cross-brain isolation
    # -------------------------------------------------------------

    test_cross_brain_isolation(
        gpu_matrices,
        spikes,
    )

    # -------------------------------------------------------------
    # GPU benchmark
    # -------------------------------------------------------------

    batch_ms = benchmark_gpu(
        connectome,
        gpu_matrices,
        spikes,
    )

    # -------------------------------------------------------------
    # Sequential GPU baseline
    # -------------------------------------------------------------

    sequential_ms = (
        benchmark_sequential_gpu(
            connectome,
            gpu_matrices,
            spikes,
        )
    )

    print("=" * 70)
    print("BATCHING SPEEDUP")
    print("=" * 70)

    if batch_ms > 0:

        batching_speedup = (
            sequential_ms
            / batch_ms
        )

        print(
            f"Sequential GPU: "
            f"{sequential_ms:.4f} ms"
        )

        print(
            f"Batched GPU:    "
            f"{batch_ms:.4f} ms"
        )

        print(
            f"Batching speedup: "
            f"{batching_speedup:.2f}x"
        )

    print()

    # -------------------------------------------------------------
    # Determinism
    # -------------------------------------------------------------

    test_deterministic_replay(
        gpu_matrices,
        spikes,
    )

    # -------------------------------------------------------------
    # Memory
    # -------------------------------------------------------------

    memory_report()

    # -------------------------------------------------------------
    # Final result
    # -------------------------------------------------------------

    cleanup_cuda()

    print("=" * 70)
    print(
        "STAGE 6M-3 "
        "100-BRAIN GPU PROPAGATION TEST: PASS"
    )
    print("=" * 70)

    print()

    print(
        "LOCKED STAGE 6M-3 ARCHITECTURE:"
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
        "  Shared FAFB connectome:         YES"
    )

    print(
        "  GPU sparse CSR:                 YES"
    )

    print(
        "  Six NT matrices:                YES"
    )

    print(
        "  Batched brain propagation:      YES"
    )

    print(
        "  CPU/GPU validation:             YES"
    )

    print(
        "  Brain independence:             YES"
    )

    print(
        "  Cross-brain leakage:            NO"
    )

    print(
        "  Deterministic replay:           YES"
    )

    print(
        "  Engineered IBI used:            NO"
    )

    print(
        "  Locked stages modified:         NO"
    )

    print()

    print(
        "STAGE 6M-3 COMPLETE"
    )


if __name__ == "__main__":
    main()