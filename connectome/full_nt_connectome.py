import csv
import gzip
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from connectome.nt_connectome import NeurotransmitterConnectome


class FullFAFBNTConnectome(NeurotransmitterConnectome):
    """
    Stage 3F - Full local FAFB population.

    The authoritative local neuron population is the UNION of:

        1. consolidated_cell_types.download
        2. connections_princeton.download

    For the currently downloaded FAFB v783 products:

        Cell-type neurons:       138,327
        Connection neurons:      138,584
        Intersection:             137,767
        Cell-type-only:               560
        Connection-only:              817
        Union:                    139,144

    Connectivity is preserved exactly from the Stage 3D dataset.

    Matrix convention:

        matrix[post, pre] = synapse count
    """

    def __init__(self, connection_file, cell_type_file):
        super().__init__(connection_file)

        self.cell_type_file = Path(cell_type_file)

        self.primary_types = {}
        self.additional_types = {}

        self.cell_type_neuron_ids = set()
        self.connected_neuron_ids = set()

        self.cell_type_only = set()
        self.connection_only = set()

    def _load_cell_types(self):
        """
        Load neuron IDs and annotations from the consolidated
        cell-type dataset.
        """

        print("Reading FAFB cell-type population...")

        neuron_ids = set()

        with gzip.open(
            self.cell_type_file,
            "rt",
            encoding="utf-8",
            newline="",
        ) as f:

            reader = csv.DictReader(f)

            required = {
                "root_id",
                "primary_type",
                "additional_type(s)",
            }

            missing = required - set(
                reader.fieldnames or []
            )

            if missing:
                raise ValueError(
                    f"Missing required cell-type columns: "
                    f"{sorted(missing)}"
                )

            for row in reader:

                root_id = int(row["root_id"])

                neuron_ids.add(root_id)

                self.primary_types[root_id] = (
                    row["primary_type"]
                )

                self.additional_types[root_id] = (
                    row.get(
                        "additional_type(s)",
                        "",
                    )
                )

        self.cell_type_neuron_ids = neuron_ids

        print(
            f"Cell-type neurons: "
            f"{len(neuron_ids):,}"
        )

        print(
            f"Cell-type annotations: "
            f"{len(self.primary_types):,}"
        )

    def _load_connections(self):
        """
        Load all Princeton connection records.

        Returns:

            records:
                list of
                (pre_root_id, post_root_id, syn_count, nt_type)

            connected_neurons:
                set of all neurons appearing in connections
        """

        print()
        print("Reading FlyWire connections...")

        records = []
        connected_neurons = set()

        with gzip.open(
            self.connection_file,
            "rt",
            encoding="utf-8",
            newline="",
        ) as f:

            reader = csv.DictReader(f)

            required = {
                "pre_root_id",
                "post_root_id",
                "neuropil",
                "syn_count",
                "nt_type",
            }

            missing = required - set(
                reader.fieldnames or []
            )

            if missing:
                raise ValueError(
                    f"Missing required connection columns: "
                    f"{sorted(missing)}"
                )

            for row in reader:

                pre = int(row["pre_root_id"])
                post = int(row["post_root_id"])
                syn_count = int(row["syn_count"])
                nt_type = row["nt_type"]

                records.append(
                    (
                        pre,
                        post,
                        syn_count,
                        nt_type,
                    )
                )

                connected_neurons.add(pre)
                connected_neurons.add(post)

        self.connected_neuron_ids = connected_neurons

        print(
            f"Connection records: "
            f"{len(records):,}"
        )

        print(
            f"Connected neurons: "
            f"{len(connected_neurons):,}"
        )

        return records

    def _build_full_population(self):
        """
        Construct the complete local neuron population as the union
        of cell-type IDs and connection IDs.
        """

        print()
        print("Combining neuron populations...")

        self.cell_type_only = (
            self.cell_type_neuron_ids
            - self.connected_neuron_ids
        )

        self.connection_only = (
            self.connected_neuron_ids
            - self.cell_type_neuron_ids
        )

        all_neurons = (
            self.cell_type_neuron_ids
            | self.connected_neuron_ids
        )

        self.neuron_ids = np.array(
            sorted(all_neurons),
            dtype=np.int64,
        )

        self.id_to_index = {
            root_id: index
            for index, root_id in enumerate(
                self.neuron_ids
            )
        }

        print(
            f"Cell-type-only neurons: "
            f"{len(self.cell_type_only):,}"
        )

        print(
            f"Connection-only neurons: "
            f"{len(self.connection_only):,}"
        )

        print(
            f"Combined population: "
            f"{len(self.neuron_ids):,}"
        )

    def _build_matrices(self, records):
        """
        Build one sparse CSR matrix for each neurotransmitter.

        Connectivity is identical to Stage 3D. The only difference is
        that the matrices now have the full union population as their
        dimensions.
        """

        print()
        print(
            "Building full-population "
            "neurotransmitter matrices..."
        )

        buckets = {
            nt: ([], [], [])
            for nt in self.NT_TYPES
        }

        for pre, post, syn_count, nt_type in records:

            if pre not in self.id_to_index:
                raise ValueError(
                    f"Pre neuron {pre} missing from "
                    "combined population."
                )

            if post not in self.id_to_index:
                raise ValueError(
                    f"Post neuron {post} missing from "
                    "combined population."
                )

            if nt_type not in buckets:
                raise ValueError(
                    f"Unexpected neurotransmitter type: "
                    f"{nt_type}"
                )

            pre_idx = self.id_to_index[pre]
            post_idx = self.id_to_index[post]

            buckets[nt_type][0].append(
                post_idx
            )

            buckets[nt_type][1].append(
                pre_idx
            )

            buckets[nt_type][2].append(
                syn_count
            )

        n = len(self.neuron_ids)

        self.matrices = {}

        for nt in self.NT_TYPES:

            print(
                f"  {nt}: building CSR..."
            )

            posts, pres, weights = buckets[nt]

            self.matrices[nt] = csr_matrix(
                (
                    np.asarray(
                        weights,
                        dtype=np.float32,
                    ),
                    (
                        np.asarray(
                            posts,
                            dtype=np.int32,
                        ),
                        np.asarray(
                            pres,
                            dtype=np.int32,
                        ),
                    ),
                ),
                shape=(n, n),
                dtype=np.float32,
            )

            print(
                f"      records: "
                f"{len(weights):,}"
            )

            print(
                f"      unique edges: "
                f"{self.matrices[nt].nnz:,}"
            )

    def build(self):
        """
        Build the complete local FAFB population and NT-specific
        sparse connectivity.
        """

        start = time.perf_counter()

        # -----------------------------------------------------------
        # Step 1: cell-type population
        # -----------------------------------------------------------

        self._load_cell_types()

        # -----------------------------------------------------------
        # Step 2: connection population + records
        # -----------------------------------------------------------

        records = self._load_connections()

        # -----------------------------------------------------------
        # Step 3: union population
        # -----------------------------------------------------------

        self._build_full_population()

        # -----------------------------------------------------------
        # Step 4: NT matrices
        # -----------------------------------------------------------

        self._build_matrices(records)

        # -----------------------------------------------------------
        # Validation
        # -----------------------------------------------------------

        total_edges = sum(
            matrix.nnz
            for matrix in self.matrices.values()
        )

        elapsed = (
            time.perf_counter() - start
        )

        print()
        print("=" * 70)
        print(
            "FULL FAFB NT CONNECTOME COMPLETE"
        )
        print("=" * 70)

        print(
            f"Full population:      "
            f"{len(self.neuron_ids):,}"
        )

        print(
            f"Cell-type neurons:    "
            f"{len(self.cell_type_neuron_ids):,}"
        )

        print(
            f"Connected neurons:    "
            f"{len(self.connected_neuron_ids):,}"
        )

        print(
            f"Cell-type-only:       "
            f"{len(self.cell_type_only):,}"
        )

        print(
            f"Connection-only:      "
            f"{len(self.connection_only):,}"
        )

        print(
            f"Unique NT edges:      "
            f"{total_edges:,}"
        )

        for nt in self.NT_TYPES:

            matrix = self.matrices[nt]

            memory_mb = (
                matrix.data.nbytes
                + matrix.indices.nbytes
                + matrix.indptr.nbytes
            ) / 1024**2

            print(
                f"{nt:5s}: "
                f"{matrix.nnz:>10,} edges | "
                f"{memory_mb:>7.2f} MB"
            )

        print(
            f"Build time:           "
            f"{elapsed:.2f} seconds"
        )

        print()

        return self