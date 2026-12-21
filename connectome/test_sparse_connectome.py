import time
from pathlib import Path

import numpy as np

if __package__:
    from .sparse_connectome import SparseFlyWireConnectome
else:
    from sparse_connectome import SparseFlyWireConnectome


ROOT = Path(__file__).resolve().parents[1]

CONNECTIONS = (
    ROOT
    / "data"
    / "flywire_test"
    / "connections_princeton.download"
)


def main():

    print("=" * 70)
    print("STAGE 3B — SPARSE CONNECTOME BENCHMARK")
    print("=" * 70)
    print()

    connectome = SparseFlyWireConnectome(CONNECTIONS)

    connectome.build()

    matrix = connectome.matrix
    n = matrix.shape[0]

    assert n == 138584
    assert matrix.nnz <= 5342446
    assert matrix.nnz > 0

    print("Validation: PASS")
    print()

    print("Testing neural activity propagation...")

    rng = np.random.default_rng(42)

    activity = rng.random(
        n,
        dtype=np.float32,
    )

    # Warm-up
    matrix @ activity

    iterations = 10

    start = time.perf_counter()

    for _ in range(iterations):
        output = matrix @ activity

    elapsed = time.perf_counter() - start

    average = elapsed / iterations

    print()
    print("PROPAGATION BENCHMARK")
    print("-" * 70)
    print(f"Neurons:              {n:,}")
    print(f"Edges:                {matrix.nnz:,}")
    print(f"Iterations:           {iterations}")
    print(f"Total time:           {elapsed:.4f} seconds")
    print(f"Average propagation:  {average * 1000:.3f} ms")
    print()

    assert output.shape == (n,)
    assert output.dtype == np.float32

    print("Output shape/type: PASS")

    print()
    print("=" * 70)
    print("STAGE 3B SPARSE CONNECTOME TEST: PASS")
    print("=" * 70)


if __name__ == "__main__":
    main()
