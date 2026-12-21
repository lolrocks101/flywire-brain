import gzip

import pandas as pd
import torch

from connectome import test_synapse, test_synaptic_state
from connectome.loader import DEFAULT_FILENAMES
from main import main


def test_stage2():
    assert main(["stage2"]) == 0


def test_synaptic_dynamics():
    test_synapse.main()


def test_transmitter_channels():
    test_synaptic_state.main()


def test_incomplete_data(tmp_path, capsys):
    (tmp_path / ".gitkeep").touch()
    (tmp_path / "neurons.csv.gz").write_bytes(b"invalid")
    assert main(["check-data", "--data-dir", str(tmp_path)]) == 2
    output = capsys.readouterr().out
    for name in DEFAULT_FILENAMES.values():
        assert name in output


def test_stage1(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    a = 720575940000000001
    b = a + 1
    tables = {
        "classification": f"root_id,super_class\n{b},motor\n{a},sensory\n",
        "connections": f"pre_root_id,post_root_id,syn_count,nt_type\n{a},{b},3,ACH\n{b},{a},2,GABA\n",
        "cell_types": f"root_id,primary_type\n{a},A\n",
        "neurons": f"root_id,nt_type\n{b},GABA\n",
    }
    for key, content in tables.items():
        with gzip.open(DEFAULT_FILENAMES[key], "wt") as stream:
            stream.write(content)
    assert main(["check-data", "--data-dir", "."]) == 0
    assert main(["stage1", "--data-dir", "."]) == 0
    graph = torch.load("data/processed/connectome_graph.pt", weights_only=True)
    assert graph["root_ids"].tolist() == [a, b]
    assert graph["edge_index"].tolist() == [[0, 1], [1, 0]]
    torch.testing.assert_close(graph["edge_weight_signed"],
                               torch.tensor([1., -1.]) * torch.log1p(torch.tensor([3., 2.])))
    meta = pd.read_parquet("data/processed/neuron_metadata.parquet")
    assert meta["super_class"].tolist() == ["sensory", "motor"]
