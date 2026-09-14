import csv
import gzip
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix


class NeurotransmitterConnectome:
    """
    FlyWire FAFB v783 connectivity separated by neurotransmitter.

    Matrix convention:

        matrix[post, pre] = synapse count

    Separate matrices are maintained for each NT type.
    """

    NT_TYPES = (
        "ACH",
        "GABA",
        "GLUT",
        "DA",
        "SER",
        "OCT",
    )

    def __init__(self, connection_file):
        self.connection_file = Path(connection_file)

        self.neuron_ids = None
        self.id_to_index = None
        self.matrices = {}

    def build(self):
        start = time.perf_counter()

        print("Reading FlyWire connections...")

        records = []
        neuron_ids = set()

        with gzip.open(
            self.connection_file,
            "rt",
            encoding="utf-8",
            newline="",
        ) as f:

            reader = csv.DictReader(f)

            for row in reader:
                pre = int(row["pre_root_id"])
                post = int(row["post_root_id"])
                syn_count = int(row["syn_count"])
                nt_type = row["nt_type"]

                records.append(
                    (pre, post, syn_count, nt_type)
                )

                neuron_ids.add(pre)
                neuron_ids.add(post)

        print(f"Connection records: {len(records):,}")
        print(f"Unique neurons:     {len(neuron_ids):,}")

        print()
        print("Creating neuron index...")

        self.neuron_ids = np.array(
            sorted(neuron_ids),
            dtype=np.int64,
        )

        self.id_to_index = {
            root_id: index
            for index, root_id in enumerate(self.neuron_ids)
        }

        # -----------------------------------------------------------
        # Build separate CSR matrices
        # -----------------------------------------------------------

        print()
        print("Building neurotransmitter matrices...")

        buckets = {
            nt: ([], [], [])
            for nt in self.NT_TYPES
        }

        for pre, post, syn_count, nt_type in records:
            pre_idx = self.id_to_index[pre]
            post_idx = self.id_to_index[post]

            if nt_type not in buckets:
                raise ValueError(
                    f"Unexpected neurotransmitter type: {nt_type}"
                )

            buckets[nt_type][0].append(post_idx)
            buckets[nt_type][1].append(pre_idx)
            buckets[nt_type][2].append(syn_count)

        n = len(self.neuron_ids)

        for nt in self.NT_TYPES:
            print(f"  {nt}: building CSR...")

            posts, pres, weights = buckets[nt]

            self.matrices[nt] = csr_matrix(
                (
                    np.asarray(weights, dtype=np.float32),
                    (
                        np.asarray(posts, dtype=np.int32),
                        np.asarray(pres, dtype=np.int32),
                    ),
                ),
                shape=(n, n),
                dtype=np.float32,
            )

            print(
                f"      records: {len(weights):,}"
            )
            print(
                f"      unique edges: "
                f"{self.matrices[nt].nnz:,}"
            )

        elapsed = time.perf_counter() - start

        print()
        print("=" * 70)
        print("NEUROTRANSMITTER CONNECTOME COMPLETE")
        print("=" * 70)
        print(f"Neurons: {n:,}")

        total_edges = sum(
            matrix.nnz
            for matrix in self.matrices.values()
        )

        print(
            f"Sum of NT-specific unique edges: "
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

        print(f"Build time: {elapsed:.2f} seconds")
        print()

        return self

    def index(self, root_id):
        return self.id_to_index[root_id]

    def root_id(self, index):
        return int(self.neuron_ids[index])

    def propagate(self, activity, nt_type):
        """
        Propagate activity through one neurotransmitter channel.
        """

        if nt_type not in self.matrices:
            raise KeyError(
                f"Unknown neurotransmitter: {nt_type}"
            )

        return self.matrices[nt_type] @ activity
