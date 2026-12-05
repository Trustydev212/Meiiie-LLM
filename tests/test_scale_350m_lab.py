import pytest
import torch

from meiiie.config import MeiiieConfig
from meiiie.model import MeiiieV2
from meiiie.scale_350m_lab import ActGRASelector, grow_depth_preserving, growth_groups, synthetic_rows


@pytest.mark.parametrize(("attnres", "depth", "buckets"), [(True, 8, 64), (True, 6, 256), (False, 7, 64)])
def test_growth_survives_reload_decode_and_first_update(attnres, depth, buckets):
    torch.manual_seed(102)
    cfg = MeiiieConfig(vocab_size=64, d_model=32, n_heads=4, n_kv_heads=2, n_layers=4,
                       ffn_hidden=64, attnres_block_size=2, use_attnres=attnres,
                       engram_dim=16, engram_buckets=64, max_seq_len=16)
    source = MeiiieV2(cfg).eval()
    with torch.no_grad():
        for p in source.parameters():  # Exercise nonzero Canon, Engram and depth queries.
            p.add_(torch.randn_like(p) * .02)
    x = torch.tensor([[4, 9, 3, 11, 10, 26]])
    grown = grow_depth_preserving(source, depth, engram_buckets=buckets)
    restored = MeiiieV2(grown.cfg).eval()
    restored.load_state_dict(grown.state_dict())
    assert grown.embed.weight is grown.lm_head.weight
    assert grown.embed.weight.data_ptr() != source.embed.weight.data_ptr()
    with torch.no_grad():
        assert torch.equal(source(x)["logits"], restored(x)["logits"])
        a, ac = source.forward_step(x[:, :4])
        b, bc = restored.forward_step(x[:, :4])
        assert torch.equal(a, b)
        assert torch.equal(source.forward_step(x[:, 4:], ac)[0], restored.forward_step(x[:, 4:], bc)[0])
    grown.train()
    grown.checkpoint_blocks = True
    loss = grown(x[:, :-1], targets=x[:, 1:])["loss"]
    loss.backward()
    for i, old in enumerate(growth_groups(cfg, depth)[1]):
        if old is None:
            for p in (grown.layers[i].attn.o_proj.weight, grown.layers[i].mlp.down_proj.weight):
                assert torch.isfinite(p.grad).all() and p.grad.norm() > 0
    torch.optim.SGD(grown.parameters(), lr=.001).step()
    assert grown(x[:, :-1], targets=x[:, 1:])["loss"].item() < loss.item()


def test_selector_backpropagates_selected_average_only():
    x = torch.tensor(1., requires_grad=True)
    losses = [x * v for v in (2., 5., 3., 5.)]
    indices = ActGRASelector().select(losses)
    assert indices == [1, 3]
    (sum(losses[i] for i in indices) / len(indices)).backward()
    assert x.grad.item() == 5.
    with pytest.raises(ValueError, match="Nonfinite"):
        ActGRASelector().select([x * float("nan")])


def test_synthetic_split_is_disjoint_even_with_same_seed():
    train, evaluation = (synthetic_rows(40, 17, held_out) for held_out in (False, True))
    assert not set(map(tuple, train.tolist())).intersection(map(tuple, evaluation.tolist()))
