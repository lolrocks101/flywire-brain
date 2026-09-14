"""
connectome/test_stage6m2_gpu_sparse_propagation.py

STAGE 6M-2
GPU SPARSE FLYWIRE CONNECTOME PROPAGATION

Purpose
-------
Move the real FAFB neurotransmitter connectome onto CUDA and validate
GPU sparse propagation against the existing CPU implementation.

This stage:
    - loads the real FAFB connectome
    - builds the real six NT-specific matrices
    - converts each matrix to PyTorch sparse CSR on CUDA
    - propagates a controlled spike vector
    - compares CPU and GPU results
    - benchmarks CPU vs GPU propagation
    - tests repeated GPU propagation
    - verifies deterministic GPU replay

It does NOT modify any locked stage.

Scientific boundary
-------------------
The FlyWire connectome is biological source data.

GPU execution is purely a computational acceleration technique.

The engineered IBI / 100-brain mesh is NOT used in this stage.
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

NUM_ITERATIONS = 100

RTOL = 1e-4
ATOL = 1e-5


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def cleanup_cuda():
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def gb(value):
    return value / (1024 ** 3)


def cuda_memory():
    if not torch.cuda.is_available():
        return 0.0, 0.0

    free_bytes, total_bytes = torch.cuda.mem_get_info()

    return gb(free_bytes), gb(total_bytes)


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
# Matrix summary
# ---------------------------------------------------------------------

def matrix_stats(connectome):
    print("=" * 70)
    print("FAFB CONNECTOME MATRIX SUMMARY")
    print("=" * 70)

    print(
        f"Full population: "
        f"{len(connectome.neuron_ids):,}"
    )

    print(
        f"NT types: "
        f"{', '.join(connectome.NT_TYPES)}"
    )

    total_edges = 0

    for nt in connectome.NT_TYPES:

        matrix = connectome.matrices[nt]

        edges = matrix.nnz

        total_edges += edges

        print(
            f"{nt:<5}: "
            f"shape={matrix.shape} "
            f"edges={edges:,} "
            f"data={matrix.data.nbytes / (1024 ** 2):.2f} MB"
        )

    print()

    print(
        f"Total unique NT edges: "
        f"{total_edges:,}"
    )

    print()


# ---------------------------------------------------------------------
# CPU reference
# ---------------------------------------------------------------------

def cpu_propagate(matrix, spikes):
    """
    Matrix convention:

        matrix[post, pre]

    Therefore:

        current = matrix @ spikes
    """

    return matrix @ spikes


# ---------------------------------------------------------------------
# SciPy CSR -> PyTorch CUDA CSR
# ---------------------------------------------------------------------

def scipy_to_torch_sparse_csr(matrix, device):
    """
    Convert a SciPy CSR matrix into a PyTorch sparse CSR tensor
    resident on the CUDA device.
    """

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

    sparse_matrix = torch.sparse_csr_tensor(
        crow_indices,
        col_indices,
        values,
        size=matrix.shape,
        device=device,
        dtype=torch.float32,
    )

    return sparse_matrix


# ---------------------------------------------------------------------
# GPU matrix conversion
# ---------------------------------------------------------------------

def build_gpu_matrices(connectome):
    print("=" * 70)
    print("Converting FAFB NT MATRICES to GPU SPARSE CSR")
    print("=" * 70)

    device = torch.device(DEVICE)

    gpu_matrices = {}

    free_before, total = cuda_memory()

    print(
        f"GPU before conversion: "
        f"{free_before:.3f} GB free / {total:.3f} GB total"
    )

    print()

    for nt in connectome.NT_TYPES:

        matrix = connectome.matrices[nt]

        print(
            f"Converting {nt:<5} "
            f"({matrix.nnz:,} edges)..."
        )

        start = time.perf_counter()

        gpu_matrix = scipy_to_torch_sparse_csr(
            matrix,
            device,
        )

        torch.cuda.synchronize()

        elapsed = time.perf_counter() - start

        gpu_matrices[nt] = gpu_matrix

        allocated = gb(
            torch.cuda.memory_allocated()
        )

        print(
            f"  [PASS] {nt} GPU sparse CSR"
        )

        print(
            f"         shape: {tuple(gpu_matrix.shape)}"
        )

        print(
            f"         edges: {matrix.nnz:,}"
        )

        print(
            f"         conversion: {elapsed:.3f} s"
        )

        print(
            f"         GPU allocated: {allocated:.3f} GB"
        )

    free_after, _ = cuda_memory()

    print()

    print(
        f"GPU after conversion: "
        f"{free_after:.3f} GB free"
    )

    print()

    return gpu_matrices


# ---------------------------------------------------------------------
# Controlled spike vector
# ---------------------------------------------------------------------

def create_test_spikes(num_neurons):
    """
    Deterministic sparse spike vector.

    Multiple source neurons are used so the GPU operation exercises
    multiple sparse columns.
    """

    spikes = np.zeros(
        num_neurons,
        dtype=np.float32,
    )

    sources = [
        0,
        1,
        10,
        100,
        1000,
        5000,
        10000,
        50000,
        100000,
    ]

    for idx in sources:

        if idx < num_neurons:
            spikes[idx] = 1.0

    return spikes


# ---------------------------------------------------------------------
# CPU/GPU correctness
# ---------------------------------------------------------------------

def test_cpu_gpu_correctness(
    connectome,
    gpu_matrices,
):
    print("=" * 70)
    print("CPU vs GPU PROPAGATION CORRECTNESS")
    print("=" * 70)

    num_neurons = len(connectome.neuron_ids)

    spike_np = create_test_spikes(
        num_neurons
    )

    spike_cpu = spike_np

    spike_gpu = torch.tensor(
        spike_np,
        dtype=torch.float32,
        device=DEVICE,
    )

    all_passed = True

    for nt in connectome.NT_TYPES:

        print(
            f"Testing {nt:<5} propagation..."
        )

        cpu_result = cpu_propagate(
            connectome.matrices[nt],
            spike_cpu,
        )

        torch.cuda.synchronize()

        gpu_result = torch.sparse.mm(
            gpu_matrices[nt],
            spike_gpu.reshape(-1, 1),
        ).reshape(-1)

        torch.cuda.synchronize()

        gpu_np = (
            gpu_result
            .detach()
            .cpu()
            .numpy()
        )

        max_abs_error = np.max(
            np.abs(
                cpu_result.astype(
                    np.float32
                )
                - gpu_np
            )
        )

        if np.allclose(
            cpu_result,
            gpu_np,
            rtol=RTOL,
            atol=ATOL,
        ):

            print(
                f"  [PASS] {nt} CPU/GPU results match"
            )

            print(
                f"         max absolute error: "
                f"{max_abs_error:.8f}"
            )

        else:

            print(
                f"  [FAIL] {nt} CPU/GPU mismatch"
            )

            print(
                f"         max absolute error: "
                f"{max_abs_error:.8f}"
            )

            all_passed = False

    print()

    assert all_passed, (
        "One or more NT matrices produced "
        "CPU/GPU propagation mismatch."
    )

    print(
        "[PASS] All NT-specific CPU/GPU propagation "
        "results match"
    )

    print()


# ---------------------------------------------------------------------
# GPU benchmark
# ---------------------------------------------------------------------

def benchmark_gpu(
    connectome,
    gpu_matrices,
):
    print("=" * 70)
    print("GPU SPARSE PROPAGATION BENCHMARK")
    print("=" * 70)

    num_neurons = len(connectome.neuron_ids)

    spike_np = create_test_spikes(
        num_neurons
    )

    spike_gpu = torch.tensor(
        spike_np,
        dtype=torch.float32,
        device=DEVICE,
    )

    # Warm-up.
    for nt in connectome.NT_TYPES:

        _ = torch.sparse.mm(
            gpu_matrices[nt],
            spike_gpu.reshape(-1, 1),
        )

    torch.cuda.synchronize()

    print(
        "Warm-up complete."
    )

    print(
        f"Benchmark iterations: "
        f"{NUM_ITERATIONS}"
    )

    print()

    timings = {}

    for nt in connectome.NT_TYPES:

        matrix = gpu_matrices[nt]

        torch.cuda.synchronize()

        start = time.perf_counter()

        for _ in range(NUM_ITERATIONS):

            result = torch.sparse.mm(
                matrix,
                spike_gpu.reshape(-1, 1),
            )

        torch.cuda.synchronize()

        elapsed = time.perf_counter() - start

        avg_ms = (
            elapsed
            / NUM_ITERATIONS
            * 1000.0
        )

        timings[nt] = avg_ms

        print(
            f"{nt:<5}: "
            f"{avg_ms:.4f} ms/propagation"
        )

    print()

    total_time = sum(
        timings.values()
    )

    print(
        f"All six NT matrices combined: "
        f"{total_time:.4f} ms/iteration"
    )

    print()

    return timings


# ---------------------------------------------------------------------
# CPU benchmark
# ---------------------------------------------------------------------

def benchmark_cpu(connectome):
    print("=" * 70)
    print("CPU SPARSE PROPAGATION BENCHMARK")
    print("=" * 70)

    num_neurons = len(connectome.neuron_ids)

    spike_np = create_test_spikes(
        num_neurons
    )

    timings = {}

    for nt in connectome.NT_TYPES:

        matrix = connectome.matrices[nt]

        # Warm-up.
        _ = matrix @ spike_np

        start = time.perf_counter()

        for _ in range(NUM_ITERATIONS):

            result = matrix @ spike_np

        elapsed = time.perf_counter() - start

        avg_ms = (
            elapsed
            / NUM_ITERATIONS
            * 1000.0
        )

        timings[nt] = avg_ms

        print(
            f"{nt:<5}: "
            f"{avg_ms:.4f} ms/propagation"
        )

    print()

    total_time = sum(
        timings.values()
    )

    print(
        f"All six NT matrices combined: "
        f"{total_time:.4f} ms/iteration"
    )

    print()

    return timings


# ---------------------------------------------------------------------
# Deterministic replay
# ---------------------------------------------------------------------

def test_deterministic_replay(
    connectome,
    gpu_matrices,
):
    print("=" * 70)
    print("GPU DETERMINISTIC REPLAY")
    print("=" * 70)

    num_neurons = len(connectome.neuron_ids)

    spike_np = create_test_spikes(
        num_neurons
    )

    spike_gpu = torch.tensor(
        spike_np,
        dtype=torch.float32,
        device=DEVICE,
    )

    results_a = {}
    results_b = {}

    for nt in connectome.NT_TYPES:

        matrix = gpu_matrices[nt]

        result_a = torch.sparse.mm(
            matrix,
            spike_gpu.reshape(-1, 1),
        )

        result_b = torch.sparse.mm(
            matrix,
            spike_gpu.reshape(-1, 1),
        )

        torch.cuda.synchronize()

        results_a[nt] = (
            result_a
            .detach()
            .cpu()
        )

        results_b[nt] = (
            result_b
            .detach()
            .cpu()
        )

    for nt in connectome.NT_TYPES:

        if torch.equal(
            results_a[nt],
            results_b[nt],
        ):

            print(
                f"[PASS] {nt} deterministic"
            )

        else:

            print(
                f"[FAIL] {nt} nondeterministic"
            )

            raise AssertionError(
                f"{nt} GPU propagation is nondeterministic."
            )

    print()

    print(
        "[PASS] GPU sparse propagation is deterministic"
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

    free, total = cuda_memory()

    peak = gb(
        torch.cuda.max_memory_allocated()
    )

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
        f"Free VRAM:         {free:.3f} GB"
    )

    print(
        f"Total VRAM:        {total:.3f} GB"
    )

    print()


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():

    if not torch.cuda.is_available():

        print(
            "[FAIL] CUDA is not available."
        )

        raise SystemExit(1)

    print("=" * 70)
    print("STAGE 6M-2 - GPU SPARSE FLYWIRE PROPAGATION")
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

    connectome = build_connectome()

    matrix_stats(
        connectome
    )

    gpu_matrices = build_gpu_matrices(
        connectome
    )

    test_cpu_gpu_correctness(
        connectome,
        gpu_matrices,
    )

    print(
        "Running CPU benchmark..."
    )

    cpu_timings = benchmark_cpu(
        connectome
    )

    print(
        "Running GPU benchmark..."
    )

    gpu_timings = benchmark_gpu(
        connectome,
        gpu_matrices,
    )

    print("=" * 70)
    print("CPU vs GPU SPEED SUMMARY")
    print("=" * 70)

    for nt in connectome.NT_TYPES:

        cpu_ms = cpu_timings[nt]

        gpu_ms = gpu_timings[nt]

        if gpu_ms > 0:

            speedup = (
                cpu_ms / gpu_ms
            )

        else:

            speedup = float("inf")

        print(
            f"{nt:<5}: "
            f"CPU {cpu_ms:.4f} ms | "
            f"GPU {gpu_ms:.4f} ms | "
            f"speedup {speedup:.2f}x"
        )

    cpu_total = sum(
        cpu_timings.values()
    )

    gpu_total = sum(
        gpu_timings.values()
    )

    print()

    print(
        f"All NT CPU: "
        f"{cpu_total:.4f} ms"
    )

    print(
        f"All NT GPU: "
        f"{gpu_total:.4f} ms"
    )

    if gpu_total > 0:

        print(
            f"Overall propagation speedup: "
            f"{cpu_total / gpu_total:.2f}x"
        )

    print()

    test_deterministic_replay(
        connectome,
        gpu_matrices,
    )

    memory_report()

    cleanup_cuda()

    print("=" * 70)
    print(
        "STAGE 6M-2 GPU SPARSE PROPAGATION TEST: PASS"
    )
    print("=" * 70)

    print()

    print(
        "LOCKED STAGE 6M-2 ARCHITECTURE:"
    )

    print(
        f"  FAFB neurons:                    "
        f"{len(connectome.neuron_ids):,}"
    )

    print(
        "  GPU sparse representation:       PyTorch CSR"
    )

    print(
        "  GPU device:                      CUDA"
    )

    print(
        "  NT matrices tested:              6"
    )

    print(
        "  CPU/GPU numerical agreement:     YES"
    )

    print(
        "  GPU deterministic replay:        YES"
    )

    print(
        "  100-brain system modified:       NO"
    )

    print(
        "  Locked stages modified:          NO"
    )

    print()

    print(
        "STAGE 6M-2 COMPLETE"
    )


if __name__ == "__main__":
    main()