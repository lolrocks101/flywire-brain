"""
connectome/graph.py
Stage 1 - Sparse graph representation of the connectome.

Builds:
  - a contiguous integer index for every neuron (root_id -> 0..N-1), since
    FlyWire root_ids are 18-digit numbers unsuitable as dense tensor indices
  - edge_index: (2, E) LongTensor of (source_idx, target_idx) pairs
  - edge_weight: (E,) FloatTensor

Deliberately NOT a dense N x N adjacency matrix: at N ~ 139,000 neurons, a
dense float32 matrix would need ~139,000^2 x 4 bytes ~= 77 GB, far beyond
this laptop's 32 GB RAM / 8 GB VRAM. The sparse form for the real FAFB v783
filtered connectome (~5.3M edges) is roughly 2*E*8 + E*4 bytes ~= 150 MB -
about 500x smaller. All downstream simulation operates on these sparse
structures.

Lookups use pandas' vectorized Series.reindex rather than Python-level loops,
since the real connections table has several million rows.
"""
import numpy as np
import pandas as pd
import torch


class NeuronIndex:
    """Bidirectional mapping between FlyWire root_id and a compact 0..N-1 index."""

    def __init__(self, root_ids):
        root_ids = np.unique(np.asarray(root_ids, dtype=np.int64))
        self.root_ids = root_ids                                   # idx -> root_id
        self._id_to_idx = pd.Series(np.arange(len(root_ids), dtype=np.int64),
                                     index=root_ids)

    def __len__(self):
        return len(self.root_ids)

    def to_idx(self, root_id_array):
        """Vectorized root_id -> compact index. Raises if any id is unknown."""
        result = self._id_to_idx.reindex(np.asarray(root_id_array, dtype=np.int64))
        if result.isna().any():
            missing = result[result.isna()].index.unique().tolist()[:5]
            raise KeyError(f"root_ids not found in index, e.g. {missing}")
        return result.to_numpy(dtype=np.int64)

    def to_idx_safe(self, root_id_array):
        """Same, but unknown ids map to -1 instead of raising."""
        result = self._id_to_idx.reindex(np.asarray(root_id_array, dtype=np.int64))
        return result.fillna(-1).to_numpy(dtype=np.int64)


def build_neuron_index(*root_id_series):
    """Union of root_ids across however many source columns/tables
    (classification.root_id, cell_types.root_id, neurons.root_id,
    connections.pre_root_id, connections.post_root_id, ...) into one
    NeuronIndex covering every neuron referenced anywhere."""
    arrays = [np.asarray(s, dtype=np.int64) for s in root_id_series]
    all_ids = np.unique(np.concatenate(arrays))
    return NeuronIndex(all_ids)


def build_edge_index(connections_df, neuron_index, weight_col="syn_count"):
    """
    connections_df: DataFrame with pre_root_id, post_root_id, and a weight
    column (default syn_count - raw synapse counts, unsigned).

    Returns:
        edge_index  (2, E) LongTensor
        edge_weight (E,)   FloatTensor
        dropped     int - number of rows skipped because pre or post root_id
                     wasn't present in neuron_index (logged, not silently
                     discarded without a count)
    """
    src = neuron_index.to_idx_safe(connections_df["pre_root_id"].to_numpy())
    dst = neuron_index.to_idx_safe(connections_df["post_root_id"].to_numpy())
    valid = (src >= 0) & (dst >= 0)
    dropped = int((~valid).sum())
    if dropped:
        print(f"[graph] {dropped} of {len(valid)} connection rows dropped "
              f"(endpoint root_id not present in neuron_index).")

    edge_index = torch.from_numpy(np.stack([src[valid], dst[valid]], axis=0))
    edge_weight = torch.from_numpy(
        connections_df[weight_col].to_numpy()[valid].astype(np.float32)
    )
    return edge_index, edge_weight, dropped


def to_sparse_adjacency(edge_index, edge_weight, num_nodes):
    """torch.sparse_coo_tensor adjacency (num_nodes x num_nodes). Intended for
    small subgraphs / sanity checks and for algorithms that need an actual
    sparse-matrix object - NOT a substitute for scatter-based simulation on
    the full ~139k-neuron graph."""
    return torch.sparse_coo_tensor(
        edge_index, edge_weight, size=(num_nodes, num_nodes),
        check_invariants=True,
    ).coalesce()
