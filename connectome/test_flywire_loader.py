from pathlib import Path

if __package__:
    from .flywire_loader import FlyWireConnectome
else:
    from flywire_loader import FlyWireConnectome


ROOT = Path(__file__).resolve().parents[1]

CONNECTIONS = (
    ROOT
    / "data"
    / "flywire_test"
    / "connections_princeton.download"
)

CELL_TYPES = (
    ROOT
    / "data"
    / "flywire_test"
    / "consolidated_cell_types.download"
)


def main():
    print("=" * 70)
    print("STAGE 3 — FLYWIRE CONNECTOME LOADER TEST")
    print("=" * 70)
    print()

    assert CONNECTIONS.exists(), CONNECTIONS
    assert CELL_TYPES.exists(), CELL_TYPES

    connectome = FlyWireConnectome()

    print("Loading cell types...")
    connectome.load_cell_types(CELL_TYPES)

    print("Loading connections...")
    connectome.load_connections(CONNECTIONS)

    print()
    print("CONNECTOME SUMMARY")
    print("-" * 70)

    summary = connectome.summary()

    for key, value in summary.items():
        print(f"{key:25}: {value:,}")

    print()

    assert connectome.num_neurons == 138584
    assert connectome.num_connections == 5342446
    assert connectome.total_synapses == 50666648

    print("Basic count validation: PASS")

    first_id = connectome.neuron_ids[0]

    assert connectome.index(first_id) == 0
    assert connectome.root_id(0) == first_id

    print("ID ↔ index mapping: PASS")

    outgoing = connectome.outgoing(first_id)

    print(
        f"Outgoing connections for first neuron: "
        f"{len(outgoing):,}"
    )

    print()
    print("=" * 70)
    print("STAGE 3 CONNECTOME LOADER TEST: PASS")
    print("=" * 70)


if __name__ == "__main__":
    main()
