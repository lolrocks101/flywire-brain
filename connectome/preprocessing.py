"""
connectome/preprocessing.py
Stage 1 - Converts raw FlyWire tables into the computational representation
used by brain/.

=== WHAT IS RETAINED FROM THE BIOLOGICAL DATA ===
  - Real connectivity: which of the ~139,255 identified FAFB v783 neurons
    synapse onto which others (connections_princeton.csv.gz - already
    synapse-count filtered/thresholded by FlyWire/Princeton, not by us).
  - Real synapse counts per connection (used as an unsigned weight magnitude).
  - Real predicted neurotransmitter identity, per connection AND per neuron
    (nt_type / nt_type_score / per-transmitter average scores).
  - Real anatomical/developmental annotation per neuron (super_class, class,
    sub_class, hemilineage, side, nerve, cell type).

=== WHAT IS AN ENGINEERING SIMPLIFICATION (documented here, not silent) ===
  - EXCITATORY/INHIBITORY SIGN. FlyWire provides a *predicted* transmitter
    per connection, not a validated postsynaptic receptor identity. We map
    predicted transmitter -> one global +1/-1 sign:
        ACH  (acetylcholine) -> +1  well-established fast excitatory role
        GABA                 -> -1  well-established fast inhibitory role
        GLUT (glutamate)     -> -1  Drosophila CNS glutamate is predominantly
                                     INHIBITORY via GluCl-alpha channels -
                                     the OPPOSITE of vertebrate CNS. Receptor
                                     subtype is not modeled; this is a single
                                     global simplification, not a biological
                                     certainty for every synapse.
        DA / SER / OCT        -> 0  dopamine/serotonin/octopamine are
          (dopamine/serotonin/      neuromodulators acting through slower
           octopamine)              metabotropic pathways in real biology.
                                     Representing them as fast +/-1 synaptic
                                     current would be fabricated precision we
                                     are deliberately avoiding. Kept as edge
                                     metadata only for now.
    This is applied identically everywhere a given transmitter occurs; it
    does NOT vary by target neuron or receptor subtype the way real biology
    does.
  - SYNAPSE COUNT AS WEIGHT MAGNITUDE. Raw (optionally log1p-scaled) synapse
    count stands in for connection strength. Real synaptic efficacy depends
    on receptor density, release probability, etc. - none of which is in
    this dataset.
  - NO ANATOMICAL CONDUCTION DELAYS. This connectivity-only export has no
    axon-length/morphology information (that's in the 13 GB skeleton files,
    deliberately excluded per the hardware budget in README.md). Any delay
    used later is a configurable engineering parameter, not derived from
    biology.
  - POINT NEURONS. Each reconstructed neuron becomes ONE Stage-2 LIF unit,
    not a compartmental/dendritic model.
"""
import numpy as np
import pandas as pd

NT_SIGN = {
    "ACH": 1.0,
    "GABA": -1.0,
    "GLUT": -1.0,
    "DA": 0.0,
    "SER": 0.0,
    "OCT": 0.0,
}


def signed_weight(connections_df, weight_col="syn_count", nt_col="nt_type",
                   nt_sign_map=None, log_scale=True):
    """
    Returns a numpy float32 array: sign(nt_type) * f(syn_count), where f is
    log1p if log_scale else identity.

    Unrecognized/NaN nt_type values get sign 0 (excluded from fast current
    injection) AND are reported by name/count - never silently guessed.
    """
    nt_sign_map = nt_sign_map or NT_SIGN
    nt = connections_df[nt_col].astype(str).str.upper()
    sign = nt.map(nt_sign_map)

    unknown_mask = sign.isna()
    n_unknown = int(unknown_mask.sum())
    if n_unknown:
        unknown_vals = nt[unknown_mask].unique().tolist()
        print(f"[preprocessing] {n_unknown} connections have unrecognized "
              f"nt_type values {unknown_vals} - sign set to 0 (excluded), "
              f"not guessed.")
    sign = sign.fillna(0.0).to_numpy(dtype=np.float32)

    magnitude = connections_df[weight_col].to_numpy(dtype=np.float32)
    if log_scale:
        magnitude = np.log1p(magnitude)

    return sign * magnitude


def build_neuron_metadata(neuron_index, classification_df, cell_types_df, neurons_df):
    """
    Aligns classification / cell_types / neurons tables onto neuron_index's
    order, producing one metadata DataFrame indexed 0..N-1 (row i corresponds
    to neuron_index.root_ids[i]). A neuron present in one table but missing
    from another gets NaN in those columns - never fabricated.
    """
    base = pd.DataFrame({"root_id": neuron_index.root_ids})
    merged = base.merge(classification_df, on="root_id", how="left")
    merged = merged.merge(cell_types_df, on="root_id", how="left")
    merged = merged.merge(
        neurons_df.drop(columns=["nt_type"], errors="ignore"),
        on="root_id", how="left",
    )
    assert len(merged) == len(neuron_index), (
        "Merge changed row count - a join key was probably duplicated "
        "upstream; investigate before trusting this metadata."
    )
    return merged
