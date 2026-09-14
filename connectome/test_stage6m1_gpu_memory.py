"""
connectome/test_stage6m1_gpu_memory.py

STAGE 6M-1
GPU CAPABILITY + CONTROLLED VRAM MEMORY BENCHMARK

Purpose
-------
Establish the CUDA/GPU baseline before moving the FlyWire connectome
simulation onto the RTX GPU.

This stage DOES NOT modify:
    - Stage 2 neuron model
    - Stage 3 connectome
    - Stage 4 synaptic model
    - Stage 5 100-brain architecture
    - Stage 6A-6L

It only measures:
    - CUDA availability
    - GPU identity
    - VRAM capacity
    - PyTorch CUDA version
    - controlled FP32 allocation
    - controlled multi-brain state allocation

The benchmark intentionally stops well below the physical VRAM limit.
"""

import gc
import sys
import time

import torch


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

# Keep a safety margin on the 8 GB-class GPU.
# We will NOT attempt to consume the entire VRAM.
VRAM_BUDGET_GB = 5.0

# Current project architecture.
NEURONS_PER_BRAIN = 139_144
NUM_BRAINS = 100

# We will test several brain-batch sizes.
BATCH_SIZES = [1, 4, 8, 16, 32, 64, 100]


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def bytes_to_gb(value):
    return value / (1024 ** 3)


def cleanup():
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def gpu_memory():
    if not torch.cuda.is_available():
        return 0, 0

    free_bytes, total_bytes = torch.cuda.mem_get_info()

    return (
        bytes_to_gb(free_bytes),
        bytes_to_gb(total_bytes),
    )


# ---------------------------------------------------------------------
# CUDA information
# ---------------------------------------------------------------------

def print_gpu_information():
    print("=" * 70)
    print("STAGE 6M-1 - GPU CAPABILITY + VRAM MEMORY BENCHMARK")
    print("=" * 70)
    print()

    print(f"Python:              {sys.version.split()[0]}")
    print(f"PyTorch:             {torch.__version__}")
    print(f"CUDA available:      {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        print()
        print("[FAIL] CUDA is not available.")
        print("       Check the PyTorch CUDA installation before continuing.")
        return False

    device = torch.device("cuda:0")

    print(f"CUDA device count:   {torch.cuda.device_count()}")
    print(f"GPU name:            {torch.cuda.get_device_name(0)}")
    print(f"CUDA version:        {torch.version.cuda}")

    props = torch.cuda.get_device_properties(0)

    print(f"Compute capability:  {props.major}.{props.minor}")
    print(f"Physical VRAM:       {bytes_to_gb(props.total_memory):.2f} GB")

    free_gb, total_gb = gpu_memory()

    print(f"Currently free:      {free_gb:.2f} GB")
    print(f"Currently total:     {total_gb:.2f} GB")

    print()
    print(f"Configured safe VRAM budget: {VRAM_BUDGET_GB:.2f} GB")
    print()

    return True


# ---------------------------------------------------------------------
# Basic CUDA computation
# ---------------------------------------------------------------------

def test_cuda_compute():
    print("Testing basic CUDA computation...")

    device = torch.device("cuda:0")

    a = torch.ones(10_000_000, device=device, dtype=torch.float32)
    b = torch.full_like(a, 2.0)

    torch.cuda.synchronize()

    start = time.perf_counter()

    c = a * b + 1.0

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    expected = 3.0

    actual = c[0].item()

    assert actual == expected

    print(f"[PASS] CUDA tensor computation")
    print(f"       10,000,000 FP32 elements")
    print(f"       Result: {actual:.1f}")
    print(f"       Kernel time: {elapsed * 1000:.3f} ms")

    del a, b, c
    cleanup()

    print()


# ---------------------------------------------------------------------
# Single-brain state
# ---------------------------------------------------------------------

def test_single_brain_state():
    print("Testing one FlyWire-brain state on GPU...")

    device = torch.device("cuda:0")

    v = torch.zeros(
        NEURONS_PER_BRAIN,
        device=device,
        dtype=torch.float32,
    )

    spikes = torch.zeros(
        NEURONS_PER_BRAIN,
        device=device,
        dtype=torch.float32,
    )

    refractory = torch.zeros(
        NEURONS_PER_BRAIN,
        device=device,
        dtype=torch.int16,
    )

    torch.cuda.synchronize()

    memory_allocated = bytes_to_gb(torch.cuda.memory_allocated())

    print(f"[PASS] Single-brain GPU state allocated")
    print(f"       Neurons: {NEURONS_PER_BRAIN:,}")
    print(f"       Current GPU allocation: {memory_allocated:.4f} GB")

    del v, spikes, refractory
    cleanup()

    print()


# ---------------------------------------------------------------------
# Batched brain states
# ---------------------------------------------------------------------

def test_batched_brain_states():
    print("Testing batched FlyWire-brain state allocation...")
    print()

    device = torch.device("cuda:0")

    successful = []

    for batch_size in BATCH_SIZES:

        cleanup()

        print(
            f"Testing {batch_size:>3} brain(s) "
            f"= {batch_size * NEURONS_PER_BRAIN:,} neurons..."
        )

        try:
            start = time.perf_counter()

            # Membrane voltage.
            v = torch.zeros(
                (batch_size, NEURONS_PER_BRAIN),
                device=device,
                dtype=torch.float32,
            )

            # Spike state.
            spikes = torch.zeros(
                (batch_size, NEURONS_PER_BRAIN),
                device=device,
                dtype=torch.float32,
            )

            # Refractory counter.
            refractory = torch.zeros(
                (batch_size, NEURONS_PER_BRAIN),
                device=device,
                dtype=torch.int16,
            )

            # Force actual allocation.
            v += 0.001
            spikes += 0.0
            refractory += 0

            torch.cuda.synchronize()

            elapsed = time.perf_counter() - start

            allocated_gb = bytes_to_gb(
                torch.cuda.memory_allocated()
            )

            peak_gb = bytes_to_gb(
                torch.cuda.max_memory_allocated()
            )

            neurons = batch_size * NEURONS_PER_BRAIN

            if allocated_gb <= VRAM_BUDGET_GB:
                print(
                    f"  [PASS] {neurons:,} neurons "
                    f"allocated in {elapsed:.3f} s"
                )
                print(
                    f"         Current allocation: "
                    f"{allocated_gb:.3f} GB"
                )
                print(
                    f"         Peak allocation:    "
                    f"{peak_gb:.3f} GB"
                )

                successful.append(batch_size)

            else:
                print(
                    f"  [LIMIT] Allocation reached "
                    f"{allocated_gb:.3f} GB "
                    f"> budget {VRAM_BUDGET_GB:.2f} GB"
                )

            del v, spikes, refractory
            cleanup()

        except RuntimeError as exc:

            message = str(exc)

            if "out of memory" in message.lower():

                print(
                    f"  [VRAM LIMIT] {batch_size} brains "
                    f"does not fit within available VRAM."
                )

                cleanup()
                break

            raise

    print()
    print(
        "[RESULT] Largest tested batch within configured "
        "VRAM budget:"
    )

    if successful:
        largest = max(successful)

        print(
            f"         {largest} brains"
        )

        print(
            f"         {largest * NEURONS_PER_BRAIN:,} neurons"
        )
    else:
        print("         No tested batch fit the configured budget.")

    print()

    return successful


# ---------------------------------------------------------------------
# Controlled large state
# ---------------------------------------------------------------------

def test_controlled_large_tensor():
    print("Testing controlled large FP32 tensor...")

    device = torch.device("cuda:0")

    # Do NOT automatically use the entire VRAM.
    # Allocate a maximum of roughly the configured budget.
    target_elements = int(
        (VRAM_BUDGET_GB * (1024 ** 3)) / 4
    )

    # Stay below the requested budget.
    target_elements = int(target_elements * 0.80)

    print(
        f"Target allocation: "
        f"{bytes_to_gb(target_elements * 4):.2f} GB"
    )

    try:
        start = time.perf_counter()

        tensor = torch.zeros(
            target_elements,
            device=device,
            dtype=torch.float32,
        )

        tensor += 1.0

        torch.cuda.synchronize()

        elapsed = time.perf_counter() - start

        allocated = bytes_to_gb(
            torch.cuda.memory_allocated()
        )

        print("[PASS] Controlled large tensor allocated")
        print(f"       Elements: {target_elements:,}")
        print(f"       Allocation: {allocated:.3f} GB")
        print(f"       Initialization: {elapsed:.3f} s")

        del tensor
        cleanup()

    except RuntimeError as exc:

        if "out of memory" in str(exc).lower():
            print("[FAIL] Unexpected CUDA out-of-memory condition.")
            cleanup()
            return False

        raise

    print()

    return True


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():

    if not print_gpu_information():
        raise SystemExit(1)

    test_cuda_compute()

    test_single_brain_state()

    successful = test_batched_brain_states()

    if not test_controlled_large_tensor():
        raise SystemExit(1)

    print("=" * 70)
    print("STAGE 6M-1 GPU MEMORY SUMMARY")
    print("=" * 70)

    if successful:

        largest = max(successful)

        print(
            f"Largest tested in-budget batch: "
            f"{largest} brains"
        )

        print(
            f"Corresponding neurons: "
            f"{largest * NEURONS_PER_BRAIN:,}"
        )

    print(
        f"Configured VRAM budget: "
        f"{VRAM_BUDGET_GB:.2f} GB"
    )

    print()
    print("[PASS] CUDA capability and controlled VRAM tests complete.")
    print()
    print("STAGE 6M-1 COMPLETE")


if __name__ == "__main__":
    main()