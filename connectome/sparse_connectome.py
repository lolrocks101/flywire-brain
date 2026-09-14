import csv
import gzip
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix


class SparseFlyWireConnectome:
    """
    Compact sparse representation of the FlyWire FAFB v783
    Princeton connectivity dataset.

    Matrix convention:

        matrix[post, pre] = syn_count

    Therefore:

        activity_post = matrix @ activity_pre
    """

    def __init__(self, connection_file):
        self.connection_file = Path(connection_file)

        self.neuron_ids = None
        self.id_to_index = None
        self.matrix = None

    def build(self):
        start = time.perf_counter()

        print("Reading FlyWire connections...")

        pre_ids = []
        post_ids = []
        weights = []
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

                pre_ids.append(pre)
                post_ids.append(post)
                weights.append(syn_count)

                neuron_ids.add(pre)
                neuron_ids.add(post)

        print(f"Connections read: {len(weights):,}")
        print(f"Unique neurons:    {len(neuron_ids):,}")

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

        print("Converting root IDs to integer indices...")

        pre_indices = np.fromiter(
            (self.id_to_index[x] for x in pre_ids),
            dtype=np.int32,
            count=len(pre_ids),
        )

        post_indices = np.fromiter(
            (self.id_to_index[x] for x in post_ids),
            dtype=np.int32,
            count=len(post_ids),
        )

        weights = np.asarray(
            weights,
            dtype=np.float32,
        )

        print("Building CSR matrix...")

        self.matrix = csr_matrix(
            (
                weights,
                (post_indices, pre_indices),
            ),
            shape=(
                len(self.neuron_ids),
                len(self.neuron_ids),
            ),
            dtype=np.float32,
        )

        elapsed = time.perf_counter() - start

        print()
        print("=" * 70)
        print("SPARSE CONNECTOME COMPLETE")
        print("=" * 70)
        print(f"Neurons:             {self.matrix.shape[0]:,}")
        print(f"Matrix shape:        {self.matrix.shape}")
        print(f"Non-zero edges:      {self.matrix.nnz:,}")
        print(f"Stored data values:  {len(self.matrix.data):,}")
        print(f"Build time:          {elapsed:.2f} seconds")
        print(
            f"Matrix memory:       "
            f"{self.matrix.data.nbytes / 1024**2:.2f} MB data"
        )
        print(
            f"Index memory:        "
            f"{self.matrix.indices.nbytes / 1024**2:.2f} MB indices"
        )
        print(
            f"Pointer memory:      "
            f"{self.matrix.indptr.nbytes / 1024**2:.2f} MB indptr"
        )
        print()

        return self

    def index(self, root_id):
        return self.id_to_index[root_id]

    def root_id(self, index):
        return int(self.neuron_ids[index])

    def propagate(self, activity):
        """
        Propagate presynaptic activity through the connectome.

        activity:
            1-D NumPy array containing one value per neuron.
        """
        if self.matrix is None:
            raise RuntimeError("Call build() first.")

        return self.matrix @ activity