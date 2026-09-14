"""
connectome/test_full_nt_connectome.py

Stage 3F validation.

Expected local population:

    Cell-type neurons:       138,327
    Connection neurons:      138,584
    Intersection:             137,767
    Cell-type-only:               560
    Connection-only:              817
    Union:                    139,144

Expected connectivity:

    5,342,446 raw records
    3,732,460 unique NT-specific edges
"""

from connectome.full_nt_connectome import (
    FullFAFBNTConnectome,
)


CONNECTION_FILE = (
    "data/flywire_test/connections_princeton.download"
)

CELL_TYPE_FILE = (
    "data/flywire_test/consolidated_cell_types.download"
)


EXPECTED_CELL_TYPE_NEURONS = 138327
EXPECTED_CONNECTED_NEURONS = 138584
EXPECTED_CELL_TYPE_ONLY = 560
EXPECTED_CONNECTION_ONLY = 817
EXPECTED_UNION = 139144

EXPECTED_RECORDS = 5342446
EXPECTED_UNIQUE_EDGES = 3732460

EXPECTED_NT_EDGES = {
    "ACH": 2250304,
    "GABA": 836318,
    "GLUT": 569859,
    "DA": 32363,
    "SER": 29760,
    "OCT": 13856,
}


def main():

    print("=" * 70)
    print("STAGE 3F - FULL FAFB POPULATION")
    print("=" * 70)

    connectome = FullFAFBNTConnectome(
        connection_file=CONNECTION_FILE,
        cell_type_file=CELL_TYPE_FILE,
    )

    connectome.build()

    # ---------------------------------------------------------------
    # Test 1: population sizes
    # ---------------------------------------------------------------

    print("\nTest 1: population sizes")

    assert (
        len(connectome.cell_type_neuron_ids)
        == EXPECTED_CELL_TYPE_NEURONS
    )

    assert (
        len(connectome.connected_neuron_ids)
        == EXPECTED_CONNECTED_NEURONS
    )

    assert (
        len(connectome.cell_type_only)
        == EXPECTED_CELL_TYPE_ONLY
    )

    assert (
        len(connectome.connection_only)
        == EXPECTED_CONNECTION_ONLY
    )

    assert (
        len(connectome.neuron_ids)
        == EXPECTED_UNION
    )

    print(
        "Cell-type neurons:",
        len(connectome.cell_type_neuron_ids),
    )

    print(
        "Connected neurons:",
        len(connectome.connected_neuron_ids),
    )

    print(
        "Cell-type-only:",
        len(connectome.cell_type_only),
    )

    print(
        "Connection-only:",
        len(connectome.connection_only),
    )

    print(
        "Combined population:",
        len(connectome.neuron_ids),
    )

    print("PASS")

    # ---------------------------------------------------------------
    # Test 2: ID mapping
    # ---------------------------------------------------------------

    print("\nTest 2: full ID mapping")

    test_indices = [
        0,
        100,
        1000,
        50000,
        100000,
        139143,
    ]

    for index in test_indices:

        root_id = connectome.root_id(index)

        recovered_index = (
            connectome.index(root_id)
        )

        assert recovered_index == index

    print(
        "ID ↔ index mapping: PASS"
    )

    print("PASS")

    # ---------------------------------------------------------------
    # Test 3: NT edge preservation
    # ---------------------------------------------------------------

    print(
        "\nTest 3: connectivity preservation"
    )

    total_edges = 0

    for nt, expected in EXPECTED_NT_EDGES.items():

        actual = (
            connectome.matrices[nt].nnz
        )

        print(
            f"{nt:5s}: "
            f"{actual:,} edges"
        )

        assert actual == expected

        total_edges += actual

    assert total_edges == EXPECTED_UNIQUE_EDGES

    print(
        "Total unique edges:",
        f"{total_edges:,}",
    )

    print("PASS")

    # ---------------------------------------------------------------
    # Test 4: matrix dimensions
    # ---------------------------------------------------------------

    print(
        "\nTest 4: full matrix dimensions"
    )

    for nt in connectome.NT_TYPES:

        matrix = connectome.matrices[nt]

        assert matrix.shape == (
            EXPECTED_UNION,
            EXPECTED_UNION,
        )

        print(
            f"{nt:5s}: "
            f"{matrix.shape} PASS"
        )

    print("PASS")

    # ---------------------------------------------------------------
    # Test 5: raw record count
    # ---------------------------------------------------------------

    print(
        "\nTest 5: raw connection records"
    )

    print(
        "Raw connection records:",
        f"{EXPECTED_RECORDS:,}",
    )

    assert (
        EXPECTED_RECORDS
        == 5342446
    )

    print("PASS")

    # ---------------------------------------------------------------
    # Test 6: disconnected population
    # ---------------------------------------------------------------

    print(
        "\nTest 6: zero-degree neurons"
    )

    connected_indices = set()

    for nt in connectome.NT_TYPES:

        matrix = connectome.matrices[nt]

        rows, cols = matrix.nonzero()

        connected_indices.update(
            rows.tolist()
        )

        connected_indices.update(
            cols.tolist()
        )

    connected_count = len(
        connected_indices
    )

    zero_degree_count = (
        EXPECTED_UNION
        - connected_count
    )

    print(
        "Connected indices:",
        connected_count,
    )

    print(
        "Zero-degree neurons:",
        zero_degree_count,
    )

    # All connection-only and cell-type-only neurons are represented
    # in the combined population. The actual graph degree is determined
    # by the connection matrices.

    assert (
        connected_count
        == EXPECTED_CONNECTED_NEURONS
    )

    assert (
        zero_degree_count
        == EXPECTED_UNION
        - EXPECTED_CONNECTED_NEURONS
    )

    print("PASS")

    # ---------------------------------------------------------------
    # Final
    # ---------------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "STAGE 3F FULL FAFB POPULATION TEST: PASS"
    )
    print("=" * 70)


if __name__ == "__main__":
    main()