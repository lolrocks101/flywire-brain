"""
Publication benchmark topology null models for the FlyWire FAFB v783
connectome.

Structural topology:
    One directed edge per unique pre -> post neuron pair.
    Neurotransmitter channels are collapsed for topology analysis.

Null models:
    FlyWire
        Original structural topology.

    Naive random
        Same number of directed edges, randomized endpoints.

    Degree-preserved
        Exact same in-degree and out-degree sequence as FlyWire,
        with neuron-to-neuron partners randomized by directed
        double-edge swaps.

Important:
    This module does NOT claim that the null graphs are biologically
    realistic. They are controlled statistical null models.

The implementation is independent of the neural simulator so that
topology construction can be validated before expensive experiments.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix


@dataclass(frozen=True)
class StructuralGraph:
    """
    Directed structural graph.

    Edges are stored as:

        sources[k] = pre-neuron index
        targets[k] = post-neuron index

    Therefore:

        sources[k] -> targets[k]
    """

    num_nodes: int
    sources: np.ndarray
    targets: np.ndarray

    def __post_init__(self) -> None:
        if self.sources.dtype != np.int32:
            raise TypeError(
                "sources must have dtype np.int32"
            )

        if self.targets.dtype != np.int32:
            raise TypeError(
                "targets must have dtype np.int32"
            )

        if self.sources.ndim != 1:
            raise ValueError(
                "sources must be one-dimensional"
            )

        if self.targets.ndim != 1:
            raise ValueError(
                "targets must be one-dimensional"
            )

        if len(self.sources) != len(self.targets):
            raise ValueError(
                "sources and targets must have equal length"
            )

        if self.num_nodes < 0:
            raise ValueError(
                "num_nodes must be non-negative"
            )

        if len(self.sources):
            if int(self.sources.min()) < 0:
                raise ValueError(
                    "source index below zero"
                )

            if int(self.targets.min()) < 0:
                raise ValueError(
                    "target index below zero"
                )

            if int(self.sources.max()) >= self.num_nodes:
                raise ValueError(
                    "source index outside node range"
                )

            if int(self.targets.max()) >= self.num_nodes:
                raise ValueError(
                    "target index outside node range"
                )

    @property
    def num_edges(self) -> int:
        return len(self.sources)

    def copy(self) -> "StructuralGraph":
        return StructuralGraph(
            num_nodes=self.num_nodes,
            sources=self.sources.copy(),
            targets=self.targets.copy(),
        )


def structural_union_from_nt_matrices(
    matrices: dict[str, csr_matrix],
) -> StructuralGraph:
    """
    Construct one structural edge for every unique pre -> post pair
    appearing in any neurotransmitter matrix.

    NT matrices use:

        matrix[post, pre]

    StructuralGraph uses:

        source=pre
        target=post
    """

    if not matrices:
        raise ValueError(
            "No neurotransmitter matrices were supplied"
        )

    shapes = {
        matrix.shape
        for matrix in matrices.values()
    }

    if len(shapes) != 1:
        raise ValueError(
            "All NT matrices must have identical shapes"
        )

    shape = next(iter(shapes))

    if shape[0] != shape[1]:
        raise ValueError(
            "Connectivity matrices must be square"
        )

    n = shape[0]

    encoded_parts: list[np.ndarray] = []

    for matrix in matrices.values():
        matrix = matrix.tocsr()

        rows, cols = matrix.nonzero()

        if len(rows) == 0:
            continue

        encoded = (
            cols.astype(np.int64) * np.int64(n)
            + rows.astype(np.int64)
        )

        encoded_parts.append(encoded)

    if not encoded_parts:
        return StructuralGraph(
            num_nodes=n,
            sources=np.empty(
                0,
                dtype=np.int32,
            ),
            targets=np.empty(
                0,
                dtype=np.int32,
            ),
        )

    encoded_all = np.concatenate(
        encoded_parts
    )

    encoded_unique = np.unique(
        encoded_all
    )

    sources = (
        encoded_unique // np.int64(n)
    ).astype(np.int32)

    targets = (
        encoded_unique % np.int64(n)
    ).astype(np.int32)

    return StructuralGraph(
        num_nodes=n,
        sources=sources,
        targets=targets,
    )


def graph_to_csr(
    graph: StructuralGraph,
    dtype=np.float32,
) -> csr_matrix:
    """
    Convert a structural graph into a binary CSR adjacency matrix.

    Convention:

        matrix[post, pre] = 1
    """

    data = np.ones(
        graph.num_edges,
        dtype=dtype,
    )

    return csr_matrix(
        (
            data,
            (
                graph.targets,
                graph.sources,
            ),
        ),
        shape=(
            graph.num_nodes,
            graph.num_nodes,
        ),
        dtype=dtype,
    )


def degree_sequence(
    graph: StructuralGraph,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return exact directed degree sequences.

    Returns
    -------
    in_degree, out_degree
        Both arrays have length num_nodes.
    """

    in_degree = np.bincount(
        graph.targets,
        minlength=graph.num_nodes,
    )

    out_degree = np.bincount(
        graph.sources,
        minlength=graph.num_nodes,
    )

    return (
        in_degree.astype(np.int64),
        out_degree.astype(np.int64),
    )


def count_self_loops(
    graph: StructuralGraph,
) -> int:
    """Return the number of self-loop edges."""

    return int(
        np.count_nonzero(
            graph.sources == graph.targets
        )
    )


def count_duplicate_edges(
    graph: StructuralGraph,
) -> int:
    """
    Count duplicate directed pairs.

    A structural graph should contain at most one edge per
    pre -> post pair.
    """

    if graph.num_edges <= 1:
        return 0

    n = np.int64(graph.num_nodes)

    encoded = (
        graph.sources.astype(np.int64) * n
        + graph.targets.astype(np.int64)
    )

    unique_count = np.unique(
        encoded
    ).size

    return int(
        graph.num_edges - unique_count
    )


def validate_structural_graph(
    graph: StructuralGraph,
) -> dict[str, object]:
    """
    Compute structural integrity metrics.

    Connectivity is deliberately not enforced here.
    """

    in_degree, out_degree = degree_sequence(
        graph
    )

    return {
        "num_nodes": graph.num_nodes,
        "num_edges": graph.num_edges,
        "self_loops": count_self_loops(
            graph
        ),
        "duplicate_edges": count_duplicate_edges(
            graph
        ),
        "in_degree_sum": int(
            in_degree.sum()
        ),
        "out_degree_sum": int(
            out_degree.sum()
        ),
        "in_degree_min": int(
            in_degree.min()
        )
        if len(in_degree)
        else 0,
        "in_degree_max": int(
            in_degree.max()
        )
        if len(in_degree)
        else 0,
        "out_degree_min": int(
            out_degree.min()
        )
        if len(out_degree)
        else 0,
        "out_degree_max": int(
            out_degree.max()
        )
        if len(out_degree)
        else 0,
    }


def build_naive_random(
    reference: StructuralGraph,
    seed: int,
) -> StructuralGraph:
    """
    Build a naive random directed graph.

    Preserved:
        - number of neurons
        - number of edges

    Not preserved:
        - degree sequence
        - motifs
        - communities
        - reciprocity
        - clustering
        - hubs

    Self-loops and duplicate edges are rejected.
    """

    rng = np.random.default_rng(seed)

    n = reference.num_nodes
    m = reference.num_edges

    if n < 2 and m:
        raise ValueError(
            "At least two neurons are required for non-empty "
            "loop-free directed topology"
        )

    possible = n * (n - 1)

    if m > possible:
        raise ValueError(
            "Reference contains more loop-free directed edges "
            "than possible"
        )

    if m > possible // 3:
        raise ValueError(
            "Naive random rejection sampler is unsuitable for this "
            "edge density"
        )

    selected = set()

    sources = np.empty(
        m,
        dtype=np.int32,
    )

    targets = np.empty(
        m,
        dtype=np.int32,
    )

    filled = 0

    while filled < m:

        remaining = m - filled

        batch_size = max(
            1024,
            min(
                remaining * 2,
                1_000_000,
            ),
        )

        batch_sources = rng.integers(
            0,
            n,
            size=batch_size,
            dtype=np.int32,
        )

        batch_targets = rng.integers(
            0,
            n,
            size=batch_size,
            dtype=np.int32,
        )

        for source, target in zip(
            batch_sources,
            batch_targets,
        ):

            source_i = int(source)
            target_i = int(target)

            if source_i == target_i:
                continue

            pair = (
                source_i,
                target_i,
            )

            if pair in selected:
                continue

            selected.add(pair)

            sources[filled] = source_i
            targets[filled] = target_i

            filled += 1

            if filled == m:
                break

    return StructuralGraph(
        num_nodes=n,
        sources=sources,
        targets=targets,
    )


def _encode_edges(
    sources: np.ndarray,
    targets: np.ndarray,
    num_nodes: int,
) -> np.ndarray:
    """
    Encode directed edges into compact int64 IDs.

    Encoding:

        edge_id = source * num_nodes + target

    For the FlyWire population this fits safely inside int64.
    """

    return (
        sources.astype(np.int64) * np.int64(num_nodes)
        + targets.astype(np.int64)
    )


def degree_preserved_double_edge_swap(
    reference: StructuralGraph,
    seed: int,
    swap_factor: float = 10.0,
    max_attempt_factor: float = 100.0,
) -> StructuralGraph:
    """
    Degree-preserving directed double-edge rewiring.

    Given:

        A -> B
        C -> D

    propose:

        A -> D
        C -> B

    Accepted swaps preserve exactly:

        - out-degree of every neuron
        - in-degree of every neuron
        - number of edges

    The implementation uses int64 edge IDs instead of Python
    (source, target) tuples for substantially lower memory overhead.

    Parameters
    ----------
    reference:
        Original structural graph.

    seed:
        Deterministic RNG seed.

    swap_factor:
        Requested accepted swaps as a multiple of edge count.

    max_attempt_factor:
        Maximum proposal attempts as a multiple of edge count.

    Notes
    -----
    A requested number of swaps is not by itself a guarantee of
    statistical independence. Mixing diagnostics must be evaluated
    separately.
    """

    if reference.num_edges < 2:
        return reference.copy()

    if swap_factor <= 0:
        raise ValueError(
            "swap_factor must be positive"
        )

    if max_attempt_factor <= 0:
        raise ValueError(
            "max_attempt_factor must be positive"
        )

    n = reference.num_nodes

    sources = reference.sources.copy()
    targets = reference.targets.copy()

    edge_ids = _encode_edges(
        sources,
        targets,
        n,
    )

    edge_id_set = set(
        edge_ids.tolist()
    )

    m = reference.num_edges

    requested_swaps = int(
        np.ceil(
            swap_factor * m
        )
    )

    max_attempts = int(
        np.ceil(
            max_attempt_factor * m
        )
    )

    rng = np.random.default_rng(
        seed
    )

    accepted = 0
    attempts = 0

    while (
        accepted < requested_swaps
        and attempts < max_attempts
    ):

        attempts += 1

        pair = rng.integers(
            0,
            m,
            size=2,
        )

        i = int(pair[0])
        j = int(pair[1])

        if i == j:
            continue

        a = int(sources[i])
        b = int(targets[i])

        c = int(sources[j])
        d = int(targets[j])

        if a == c:
            continue

        if b == d:
            continue

        new_target_i = d
        new_target_j = b

        if a == new_target_i:
            continue

        if c == new_target_j:
            continue

        old_id_i = int(
            edge_ids[i]
        )

        old_id_j = int(
            edge_ids[j]
        )

        new_id_i = (
            np.int64(a) * np.int64(n)
            + np.int64(new_target_i)
        )

        new_id_j = (
            np.int64(c) * np.int64(n)
            + np.int64(new_target_j)
        )

        if new_id_i == old_id_i:
            continue

        if new_id_j == old_id_j:
            continue

        if new_id_i in edge_id_set:
            continue

        if new_id_j in edge_id_set:
            continue

        edge_id_set.remove(
            old_id_i
        )

        edge_id_set.remove(
            old_id_j
        )

        edge_id_set.add(
            int(new_id_i)
        )

        edge_id_set.add(
            int(new_id_j)
        )

        targets[i] = new_target_i
        targets[j] = new_target_j

        edge_ids[i] = new_id_i
        edge_ids[j] = new_id_j

        accepted += 1

    return StructuralGraph(
        num_nodes=n,
        sources=sources,
        targets=targets,
    )


def compare_degree_sequences(
    reference: StructuralGraph,
    candidate: StructuralGraph,
) -> dict[str, int]:
    """
    Compare exact directed degree sequences.
    """

    if reference.num_nodes != candidate.num_nodes:
        raise ValueError(
            "Graphs have different node counts"
        )

    ref_in, ref_out = degree_sequence(
        reference
    )

    cand_in, cand_out = degree_sequence(
        candidate
    )

    in_diff = np.abs(
        ref_in - cand_in
    )

    out_diff = np.abs(
        ref_out - cand_out
    )

    return {
        "in_mismatched_neurons": int(
            np.count_nonzero(
                in_diff
            )
        ),
        "out_mismatched_neurons": int(
            np.count_nonzero(
                out_diff
            )
        ),
        "max_in_degree_difference": int(
            in_diff.max()
        )
        if len(in_diff)
        else 0,
        "max_out_degree_difference": int(
            out_diff.max()
        )
        if len(out_diff)
        else 0,
    }


def graphs_are_identical(
    first: StructuralGraph,
    second: StructuralGraph,
) -> bool:
    """
    Exact graph equality independent of edge-array ordering.
    """

    if first.num_nodes != second.num_nodes:
        return False

    if first.num_edges != second.num_edges:
        return False

    first_ids = _encode_edges(
        first.sources,
        first.targets,
        first.num_nodes,
    )

    second_ids = _encode_edges(
        second.sources,
        second.targets,
        second.num_nodes,
    )

    return np.array_equal(
        np.sort(first_ids),
        np.sort(second_ids),
    )