import pytest
import torch
from scipy import sparse

from experiments.stage9 import COPIES, Memory, make_network, readouts, restore, simulate


def test_reward_reverses_credit_and_only_routed_changes_routes():
    local = torch.ones(1, 8, COPIES)
    pair = torch.zeros(1, 8, COPIES, COPIES)
    pair[:, :, 0, 1] = 1
    positive, negative, routed, frozen = [Memory(8) for _ in range(4)]
    for memory, sign, mode in [(positive, 1, "Reward"), (negative, -1, "Reward"),
                               (routed, 1, "Routed"), (frozen, 1, "Frozen")]:
        memory.update(local, pair, torch.tensor([float(sign)]), mode)
    assert torch.all(frozen.internal == 1) and torch.all(frozen.links == 20)
    assert torch.all(negative.internal < 1) and torch.all(positive.internal > 1)
    assert torch.all(negative.links[:, 0, 1] < 20)
    assert torch.all(positive.links[:, 0, 1] > 20)
    torch.testing.assert_close(positive.routes(), frozen.routes())
    assert routed.routes()[0, 1] > routed.routes()[0, 2]
    assert not routed.routes().diagonal().any()
    torch.testing.assert_close(routed.routes().sum(1), torch.ones(COPIES))


def test_persistence_and_trial_isolation(tmp_path):
    net = make_network(sparse.eye(2048, k=1, format="csr"), 17, device="cpu")
    x = torch.tensor([[1., 1., -1.], [-1., 1., -1.]])
    memory = Memory()
    original, local, pair = simulate(net, memory, x, True, (3,))
    memory.update(local, pair, torch.ones(2), "Routed")
    learned = simulate(net, memory, x, lengths=(3,))
    assert not torch.equal(original, learned)
    torch.testing.assert_close(learned[:, :1], simulate(net, memory, x[:1], lengths=(3,)))
    path = tmp_path / "memory.pt"
    torch.save(dict(seed=17, hashes={}, memory=memory.state_dict(),
                    heads=readouts("cpu").state_dict(), mean=torch.zeros(1),
                    std=torch.ones(1)), path)
    restored, _ = restore(path, 17, {}, "cpu")
    torch.testing.assert_close(learned, simulate(net, restored, x, lengths=(3,)))
    with pytest.raises(ValueError):
        restore(path, 29, {}, "cpu")


def test_reject_graph_outside_exact_accumulation_range():
    with pytest.raises(ValueError, match="bound"):
        make_network(sparse.eye(1024, format="csr") * 100000, 17, device="cpu")


def test_paired_report():
    from experiments.stage9 import LENGTHS, MODES, SEEDS
    from experiments.stage9_report import summarize

    rows = [dict(mode=m, seed=s, accuracy=[[0.75, 0.5]] * 3)
            for s in SEEDS for m in MODES]
    report = dict(runs=rows, lengths=LENGTHS, tasks=["recall", "xor"])
    scores = summarize(report)
    assert scores.shape == (4, 3, 3, 2)
    assert (scores[..., 0] == 75).all()
    rows.pop()
    with pytest.raises(ValueError):
        summarize(report)
