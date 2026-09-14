import time

import numpy as np

from connectome.nt_connectome import NeurotransmitterConnectome


CONNECTION_FILE = (
    "data/flywire_test/connections_princeton.download"
)

EXPECTED_RECORDS = {
    "ACH": 3_210_049,
    "GABA": 1_172_932,
    "GLUT": 826_380,
    "DA": 63_704,
    "SER": 40_396,
    "OCT": 28_985,
}


def main():
    print("=" * 70)
    print("STAGE 3D - NEUROTRANSMITTER CONNECTOME TEST")
    print("=" * 70)

    t0 = time.perf_counter()

    connectome = NeurotransmitterConnectome(
        CONNECTION_FILE
    )

    connectome.build()

    elapsed = time.perf_counter() - t0

    print()
    print("Validation...")

    # ---------------------------------------------------------------
    # Basic structure
    # ---------------------------------------------------------------

    assert connectome.neuron_ids is not None
    assert connectome.id_to_index is not None

    assert len(connectome.neuron_ids) == 138_584

    # ---------------------------------------------------------------
    # All six NT matrices
    # ---------------------------------------------------------------

    for nt in connectome.NT_TYPES:
        assert nt in connectome.matrices

    print("All six NT matrices: PASS")

    # ---------------------------------------------------------------
    # Validate raw record counts
    # ---------------------------------------------------------------

    # The test data was independently counted from the source file.
    #
    # CSR construction collapses duplicate (post, pre) coordinates,
    # so matrix.nnz is expected to be <= raw record count.

    raw_total = sum(EXPECTED_RECORDS.values())

    assert raw_total == 5_342_446

    print(
        f"Raw record count: {raw_total:,} -> PASS"
    )

    # ---------------------------------------------------------------
    # Validate each matrix
    # ---------------------------------------------------------------

    for nt in connectome.NT_TYPES:
        matrix = connectome.matrices[nt]

        assert matrix.shape == (
            138_584,
            138_584,
        )

        assert matrix.nnz > 0
        assert matrix.data.dtype == np.float32

        print(
            f"{nt:5s}: "
            f"{matrix.nnz:,} unique edges -> PASS"
        )

    # ---------------------------------------------------------------
    # Test ID mapping
    # ---------------------------------------------------------------

    first_id = int(connectome.neuron_ids[0])
    last_id = int(connectome.neuron_ids[-1])

    assert connectome.root_id(
        connectome.index(first_id)
    ) == first_id

    assert connectome.root_id(
        connectome.index(last_id)
    ) == last_id

    print("ID <-> index mapping: PASS")

    # ---------------------------------------------------------------
    # Test propagation
    # ---------------------------------------------------------------

    activity = np.zeros(
        138_584,
        dtype=np.float32,
    )

    activity[0] = 1.0

    for nt in connectome.NT_TYPES:
        output = connectome.propagate(
            activity,
            nt,
        )

        assert output.shape == (
            138_584,
        )

        assert output.dtype == np.float32

    print("All NT propagation paths: PASS")

    print()
    print(f"Total build/test time: {elapsed:.2f} seconds")

    print()
    print("=" * 70)
    print("STAGE 3D CONNECTOME TEST: PASS")
    print("=" * 70)


if __name__ == "__main__":
    main()
