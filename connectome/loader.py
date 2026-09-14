"""
connectome/loader.py
Stage 1 - Load raw FlyWire FAFB (v783) connectome export files from data/raw/
into pandas DataFrames.

Expected files, as actually downloaded from codex.flywire.ai (FAFB dataset,
snapshot v783), with columns confirmed against the real files - not assumed:

    classification.csv.gz
        root_id, flow, super_class, class, sub_class, hemilineage, side, nerve
    connections_princeton.csv.gz   (synapse-count filtered/thresholded)
        pre_root_id, post_root_id, neuropil, syn_count, nt_type
    consolidated_cell_types.csv.gz
        root_id, primary_type, additional_type(s)
    neurons.csv.gz                 (per-neuron NT prediction + confidence)
        root_id, group, nt_type, nt_type_score, da_avg, ser_avg, gaba_avg,
        glut_avg, ach_avg, oct_avg
"""
import os
import pandas as pd


DEFAULT_FILENAMES = {
    "classification": "classification.csv.gz",
    "connections": "connections_princeton.csv.gz",
    "cell_types": "consolidated_cell_types.csv.gz",
    "neurons": "neurons.csv.gz",
}


def _load_csv(raw_dir, filename):
    path = os.path.join(raw_dir, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Expected FlyWire export not found: {path}\n"
            f"Download it from codex.flywire.ai (FAFB dataset) and place it "
            f"in {raw_dir}/"
        )
    return pd.read_csv(path)


def load_classification(raw_dir="data/raw", filename=None):
    """root_id -> flow / super_class / class / sub_class / hemilineage / side / nerve"""
    return _load_csv(raw_dir, filename or DEFAULT_FILENAMES["classification"])


def load_connections(raw_dir="data/raw", filename=None):
    """pre_root_id, post_root_id, neuropil, syn_count, nt_type (per connection)"""
    return _load_csv(raw_dir, filename or DEFAULT_FILENAMES["connections"])


def load_cell_types(raw_dir="data/raw", filename=None):
    """root_id -> primary_type / additional_type(s)"""
    return _load_csv(raw_dir, filename or DEFAULT_FILENAMES["cell_types"])


def load_neuron_nt_predictions(raw_dir="data/raw", filename=None):
    """root_id -> group, nt_type, nt_type_score, + per-transmitter avg scores"""
    return _load_csv(raw_dir, filename or DEFAULT_FILENAMES["neurons"])


def load_all(raw_dir="data/raw"):
    """Convenience: load all four tables into a dict of DataFrames."""
    return {
        "classification": load_classification(raw_dir),
        "connections": load_connections(raw_dir),
        "cell_types": load_cell_types(raw_dir),
        "neurons": load_neuron_nt_predictions(raw_dir),
    }


if __name__ == "__main__":
    tables = load_all()
    for name, df in tables.items():
        print(f"{name}: {df.shape[0]:,} rows, columns={list(df.columns)}")
