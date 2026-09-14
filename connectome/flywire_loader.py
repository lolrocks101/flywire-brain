import csv
import gzip
from pathlib import Path
from typing import Dict, List, Tuple


Connection = Tuple[int, int, int, str]


class FlyWireConnectome:
    """
    Loader for the FlyWire FAFB v783 Princeton connection dataset.

    Each connection is represented as:

        pre_root_id
        post_root_id
        syn_count
        nt_type

    Neuropil is retained as metadata.
    """

    def __init__(self):
        self.neuron_ids: List[int] = []
        self.id_to_index: Dict[int, int] = {}
        self.connections: List[Connection] = []

        self.primary_types: Dict[int, str] = {}
        self.additional_types: Dict[int, str] = {}

    def load_cell_types(self, path: str | Path) -> None:
        """Load FAFB consolidated cell-type annotations."""

        path = Path(path)

        with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)

            for row in reader:
                root_id = int(row["root_id"])

                self.primary_types[root_id] = row["primary_type"]

                additional = row.get("additional_type(s)", "")
                self.additional_types[root_id] = additional

    def load_connections(self, path: str | Path) -> None:
        """Load FAFB Princeton connections."""

        path = Path(path)

        neuron_set = set()
        connections = []

        with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)

            required = {
                "pre_root_id",
                "post_root_id",
                "neuropil",
                "syn_count",
                "nt_type",
            }

            missing = required - set(reader.fieldnames or [])

            if missing:
                raise ValueError(
                    f"Missing required columns: {sorted(missing)}"
                )

            for row in reader:
                pre = int(row["pre_root_id"])
                post = int(row["post_root_id"])
                syn_count = int(row["syn_count"])
                nt_type = row["nt_type"]

                neuron_set.add(pre)
                neuron_set.add(post)

                connections.append(
                    (
                        pre,
                        post,
                        syn_count,
                        nt_type,
                    )
                )

        self.neuron_ids = sorted(neuron_set)

        self.id_to_index = {
            root_id: index
            for index, root_id in enumerate(self.neuron_ids)
        }

        self.connections = connections

    @property
    def num_neurons(self) -> int:
        return len(self.neuron_ids)

    @property
    def num_connections(self) -> int:
        return len(self.connections)

    @property
    def total_synapses(self) -> int:
        return sum(c[2] for c in self.connections)

    def index(self, root_id: int) -> int:
        return self.id_to_index[root_id]

    def root_id(self, index: int) -> int:
        return self.neuron_ids[index]

    def outgoing(self, root_id: int) -> List[Connection]:
        return [
            c for c in self.connections
            if c[0] == root_id
        ]

    def incoming(self, root_id: int) -> List[Connection]:
        return [
            c for c in self.connections
            if c[1] == root_id
        ]

    def summary(self) -> dict:
        return {
            "neurons": self.num_neurons,
            "connections": self.num_connections,
            "total_synapses": self.total_synapses,
            "cell_type_annotations": len(self.primary_types),
        }