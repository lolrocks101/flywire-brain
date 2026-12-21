"""
test_stage1.py
Stage 1 test - run against your REAL downloaded FlyWire files in data/raw/.

Loads all four tables, builds the sparse connectome graph, computes signed
(excitatory/inhibitory) weights, aligns per-neuron metadata, and saves the
processed result to data/processed/ so later stages don't need to re-parse
the raw CSVs every time.

Run:
    python test_stage1.py
"""
import os
import time
import torch

from connectome import loader, graph, preprocessing


def main(raw_dir="data/raw"):
    os.makedirs("data/processed", exist_ok=True)

    print("=" * 70)
    print("LOADING RAW TABLES")
    print("=" * 70)
    t0 = time.perf_counter()
    tables = loader.load_all(raw_dir)
    t1 = time.perf_counter()
    for name, df in tables.items():
        print(f"  {name:15s} {df.shape[0]:>10,} rows   columns={list(df.columns)}")
    print(f"  [{t1-t0:.2f}s]")

    print()
    print("=" * 70)
    print("BUILDING NEURON INDEX (union of all sources)")
    print("=" * 70)
    neuron_index = graph.build_neuron_index(
        tables["classification"]["root_id"],
        tables["cell_types"]["root_id"],
        tables["neurons"]["root_id"],
        tables["connections"]["pre_root_id"],
        tables["connections"]["post_root_id"],
    )
    t2 = time.perf_counter()
    print(f"  {len(neuron_index):,} unique neurons total   [{t2-t1:.2f}s]")

    print()
    print("=" * 70)
    print("BUILDING SPARSE EDGE STRUCTURE")
    print("=" * 70)
    edge_index, edge_weight_raw, dropped = graph.build_edge_index(
        tables["connections"], neuron_index
    )
    t3 = time.perf_counter()
    print(f"  edges kept: {edge_index.shape[1]:,}   dropped: {dropped}   [{t3-t2:.2f}s]")

    dense_equiv_gb = (len(neuron_index) ** 2 * 4) / 1e9
    sparse_mb = (edge_index.numel() * 8 + edge_weight_raw.numel() * 4) / 1e6
    print(f"  dense N x N equivalent would need: {dense_equiv_gb:.1f} GB")
    print(f"  actual sparse footprint:            {sparse_mb:.1f} MB")

    print()
    print("=" * 70)
    print("SIGNED (EXCITATORY/INHIBITORY) WEIGHTS")
    print("=" * 70)
    signed = preprocessing.signed_weight(tables["connections"])
    t4 = time.perf_counter()
    n_exc = int((signed > 0).sum())
    n_inh = int((signed < 0).sum())
    n_zero = int((signed == 0).sum())
    print(f"  excitatory (ACH):        {n_exc:,}")
    print(f"  inhibitory (GABA/GLUT):  {n_inh:,}")
    print(f"  excluded (DA/SER/OCT/unknown): {n_zero:,}   [{t4-t3:.2f}s]")

    print()
    print("=" * 70)
    print("NEURON METADATA ALIGNMENT")
    print("=" * 70)
    meta = preprocessing.build_neuron_metadata(
        neuron_index, tables["classification"], tables["cell_types"], tables["neurons"]
    )
    t5 = time.perf_counter()
    print(f"  aligned metadata shape: {meta.shape}   [{t5-t4:.2f}s]")
    n_no_super_class = int(meta["super_class"].isna().sum())
    print(f"  neurons with no super_class annotation (connections-only, no "
          f"classification row): {n_no_super_class:,}")
    print()
    print("  super_class distribution (preview for later sensory/motor "
          "population selection):")
    print(meta["super_class"].value_counts(dropna=False).to_string())

    print()
    print("=" * 70)
    print("SAVING PROCESSED ARTIFACTS")
    print("=" * 70)
    torch.save({
        "root_ids": torch.from_numpy(neuron_index.root_ids),
        "edge_index": edge_index,
        "edge_weight_raw": edge_weight_raw,
        "edge_weight_signed": torch.from_numpy(signed),
        "num_neurons": len(neuron_index),
        "num_edges": edge_index.shape[1],
    }, "data/processed/connectome_graph.pt")
    meta.to_parquet("data/processed/neuron_metadata.parquet")
    t6 = time.perf_counter()
    print(f"  data/processed/connectome_graph.pt")
    print(f"  data/processed/neuron_metadata.parquet")
    print(f"  [{t6-t5:.2f}s]")

    print()
    print("=" * 70)
    print(f"STAGE 1 COMPLETE - total time {t6-t0:.2f}s")
    print("=" * 70)


if __name__ == "__main__":
    main()
