"""CPU contract tests for bounded loss memory, grouped decoding and training."""
import copy
import json
import sys
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer, models

from meiiie import kaggle_train_60m as trainer, post_train as stage
from meiiie.config import MeiiieConfig
from meiiie.model import MeiiieV2, chunked_cross_entropy_and_z_loss


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def tiny(vocab=97):
    torch.manual_seed(31)
    return MeiiieV2(MeiiieConfig(d_model=32, vocab_size=vocab, n_heads=4, n_kv_heads=2,
                                 n_layers=3, ffn_hidden=64, engram_buckets=31, engram_dim=8,
                                 max_seq_len=128, attnres_block_size=2))


def difference(a, b):
    return (a.detach() - b.detach()).abs().max().item()


@pytest.mark.parametrize("cap,z,ignored", [(3., .013, True), (0., 0., False), (30., .0001, False)])
def test_chunked_dense(cap, z, ignored):
    torch.manual_seed(72)
    h = torch.randn(7, 13, 32, requires_grad=True)
    w = torch.randn(127, 32, requires_grad=True)
    labels = torch.randint(127, h.shape[:2])
    if ignored:
        labels[::2, ::3] = -100
    dense = F.linear(h, w).float()
    if cap:
        dense = cap * (dense / cap).tanh()
    valid = labels != -100
    reference = (F.cross_entropy(dense.flatten(0, 1), labels.flatten()),
                 z * dense[valid].logsumexp(-1).square().mean())
    expected = torch.autograd.grad(sum(reference), (h, w))
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: (saved.append(t.shape), t)[1], lambda t: t):
        actual = chunked_cross_entropy_and_z_loss(h, w, labels, cap, z, chunk_tokens=9)
    assert not any(len(shape) == 2 and shape[-1] == 127 for shape in saved)
    gradients = torch.autograd.grad(sum(actual), (h, w))
    errors = [difference(a, b) for a, b in zip((*actual, *gradients), (*reference, *expected))]
    print("CE/z/dHidden/dWeight", errors)
    assert max(errors) < 1e-5
    assert torch.count_nonzero(gradients[0][~valid]) == 0


def test_all_ignored_backward_and_block_recompute():
    m = tiny()
    x = torch.randint(3, 97, (2, 8))
    for labels in (torch.full_like(x, -100), x.roll(1, 1)):
        dense = m(x, labels, respect_doc_boundaries=False, return_logits=True)
        m.zero_grad(set_to_none=True)
        dense["loss"].backward()
        expected = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
        for every in (1, 2):
            m.zero_grad(set_to_none=True)
            m.checkpoint_blocks = True
            m.checkpoint_every = every
            out = m(x, labels, return_logits=False, chunk_tokens=3, respect_doc_boundaries=False)
            out["loss"].backward()
            assert difference(out["loss"], dense["loss"]) < 1e-5
            for n, p in m.named_parameters():
                if n in expected:
                    assert difference(p.grad, expected[n]) < 1e-5, (every, n)
        m.checkpoint_blocks = False
        m.checkpoint_every = 1


@torch.no_grad()
def test_grouped_cache_matches_serial_every_logit_and_seeded_stops():
    m = tiny().eval()
    prompt = torch.tensor([[8, 13, 9, 15]])
    batch = prompt.expand(8, -1)
    cache = None
    serial = [None] * 8
    errors = []
    for i in range(6):
        scores, cache = m.forward_step(batch, cache, respect_doc_boundaries=False, last_token_only=True)
        single = []
        for j in range(8):
            logits, serial[j] = m.forward_step(batch[j:j+1], serial[j], respect_doc_boundaries=False,
                                                last_token_only=True)
            single.append(logits)
        errors.append(difference(scores, torch.cat(single)))
        batch = torch.randint(4, 97, (8, 1))
    assert max(errors) < 1e-4
    print("G=8 max logit diff", max(errors))
    for temp in (0., 1.):
        opts = dict(max_new_tokens=8, eos_token_id=-1, temperature=temp, top_p=1.)
        seeds = list(range(8))
        result = m.generate_kv_batch(prompt, 8, row_seeds=seeds, **opts)
        for j in range(8):
            assert torch.equal(result[j:j+1], m.generate(prompt, row_seeds=[j], **opts))
    stop = result[0, prompt.size(1)].item()
    opts.update(eos_token_id=stop)
    stops = m.generate_kv_batch(prompt, 8, row_seeds=seeds, **opts)
    polled = m.generate_kv_batch(prompt, 8, row_seeds=seeds, stop_check_interval=8, **opts)
    assert torch.equal(polled[:, :stops.size(1)], stops)
    assert (polled[:, stops.size(1):] == stop).all()
    assert (stops[0, prompt.size(1):] == stop).all()
    assert (stops[:, prompt.size(1)] != stop).any()
    for j in range(8):
        one = m.generate(prompt, row_seeds=[j], **opts)
        assert torch.equal(stops[j:j+1, :one.size(1)], one)
        assert (stops[j, one.size(1):] == stop).all()


@pytest.mark.parametrize("stage_name", ["sft", "simpo"])
def test_padding_preserves_loss_and_every_parameter_gradient(stage_name):
    pairs = [([7, 8, 9, 10, 3], [0, 1, 1, 1]), ([7, 5, 3], [0, 1])]
    rejected = [([7, 8, 25, 26, 3], [0, 1, 1, 1]), ([7, 11, 3], [0, 1])]
    m = tiny()
    result = []
    for limit in (None, 96):
        a, b = [stage._collate_masked(p, 0, torch.device("cpu"), max_len=limit) for p in (pairs, rejected)]
        if limit:
            assert a[0].size(1) == 64
            for inp, tgt, mask in (a, b):
                pad = tgt == -100
                inp[pad] = 84
                tgt[pad] = 62
                assert not mask[pad].any()
        m.zero_grad(set_to_none=True)
        loss = (stage.sft_loss(m, *a) if stage_name == "sft" else
                stage.simpo_loss(m, *a, *b, stop_token_ids=(3,))[0])
        loss.backward()
        result.append((loss.detach(), [p.grad.clone() for p in m.parameters() if p.grad is not None]))
    (l0, g0), (l1, g1) = result
    errors = [difference(l0, l1), max(difference(a, b) for a, b in zip(g0, g1, strict=True))]
    print(stage_name, "loss/parameter gradient", errors)
    assert max(errors) < 1e-5


@pytest.mark.parametrize("dtype", ["uint16", "uint32"])
def test_vectorized_packed_windows_wrap_exactly(tmp_path, dtype):
    from meiiie.train import MemmapPackedDataset

    path = tmp_path / "stream.bin"
    tokens = (np.arange(70) + 69001).astype(dtype)
    tokens.tofile(path)
    ds = MemmapPackedDataset(path, seq_len=8, dtype=dtype)
    for step in (0, 1, 2, 100000000000000000000):
        x, y = ds.sample_batch(step, 11, torch.device("cpu"))
        expected = []
        for i in range(11):
            start = ((step * 11 + i) * ds.stride % ds.num_blocks) * 8
            expected.append(tokens[start:start + 9])
        packed = torch.tensor(np.stack(expected).astype(np.int64))
        assert torch.equal(x, packed[:, :-1]) and torch.equal(y, packed[:, 1:])
        assert x.untyped_storage().data_ptr() == y.untyped_storage().data_ptr()


def test_pretrain_two_updates(tmp_path, monkeypatch):
    model = tiny()
    monkeypatch.setattr(trainer, "get_preset", lambda *a, **kw: model.cfg)
    monkeypatch.setattr(trainer, "setup_distributed", lambda: (0, 1, 0, torch.device("cpu")))
    losses = []

    def make_policy(config):
        policy = MeiiieV2(config)
        policy.register_forward_hook(lambda module, args, out: losses.append(out["loss"].item()))
        return policy

    monkeypatch.setattr(trainer, "MeiiieV2", make_policy)
    data = tmp_path / "tokens.bin"
    np.tile(np.array([7, 8, 9, 10], dtype=np.uint16), 256).tofile(data)
    args = ["trainer", "--train-bin", str(data), "--output-dir", str(tmp_path), "--seq-len", "64",
            "--micro-batch", "65", "--grad-accum", "2", "--max-steps", "2", "--log-interval", "1",
            "--warmup-steps", "0", "--anneal-bin", str(data), "--checkpoint-blocks"]
    monkeypatch.setattr(sys, "argv", args)
    trainer.main()
    steps = [json.loads(s) for s in (tmp_path / "train_metrics.jsonl").read_text().splitlines()]
    assert len(steps) == 2 and steps[1]["skip"] == 0 and steps[1]["ce"] < steps[0]["ce"]
    ckpt = torch.load(tmp_path / "latest.pt", weights_only=False)
    assert len(losses) == 4 and sum(losses[2:]) < sum(losses[:2])
    print("pretrain CE + z", losses[0], losses[-1])
    assert (ckpt["train_cursor"], ckpt["anneal_cursor"]) == (1, 3)
    assert ckpt["step"] == 2 and all(t.isfinite().all() for t in ckpt["model"].values())


def test_two_posttraining_updates():
    dev = torch.device("cpu")
    row = dict(task_type="math", prompt="1+1?", spec=dict(answer=2))
    vocab = ["<pad>", "<unk>", "<|end|>", "<eos>", stage.rlvr_prompt_text(row), "2", "7", "x"]
    tok = Tokenizer(models.WordLevel({t: i for i, t in enumerate(vocab)}, unk_token="<unk>"))
    options = dict(device=dev, steps=2, batch_size=2, lr=0.002, max_len=64)
    model = tiny(len(vocab))
    report = stage.run_sft_stage(model, tok, [dict(prompt_text="x", assistant="2")]*2, [],
                                 grad_accum=2, neftune_alpha=0, **options)
    assert report["last_loss"] < report["first_loss"]
    simpo = copy.deepcopy(model)
    values = []
    compute = stage.simpo_loss
    def capture(*args, **kwargs):
        out = compute(*args, **kwargs)
        values.append(out[0].item())
        return out
    with patch.object(stage, "simpo_loss", side_effect=capture):
        stage.run_simpo_stage(simpo, tok, [dict(prompt_text="x", chosen="2", rejected="7")]*2, **options)
    assert values[1] < values[0]
    policy = tiny(len(vocab))
    # Equip the toy policy with two equally plausible, verifier-distinguishable answers.
    # Both answers are single tokens, so the held-fixed comparison matches the rollout task.
    hidden = []
    with torch.no_grad(), policy.final_norm.register_forward_hook(lambda mod, args, out: hidden.append(out)):
        policy(torch.tensor([[4]]), respect_doc_boundaries=False)
        policy.embed.weight[5:7].copy_(hidden[0][0, 0] * 0.3)

    def fixed_objective():
        inp = torch.tensor([[4], [4]])
        tgt = torch.tensor([[5], [6]])
        rewards = torch.tensor([stage.rlvr_reward(row, "2"), stage.rlvr_reward(row, "7")])
        return stage.grpo_loss(policy, inp, tgt, torch.ones_like(inp), rewards)[0].item()
    torch.manual_seed(2)
    before = fixed_objective()
    result = stage.run_grpo(policy, tok, [row], dev, steps=2, group_size=8,
                            max_new_tokens=1, lr=0.002, kl_coef=.02)
    after = fixed_objective()
    print("SimPO", values, "GRPO fixed objective", before, after)
    assert result["skipped_zero_adv"] == 0 and after < before
    for m in (model, simpo, policy):
        assert all(p.grad.isfinite().all() for p in m.parameters() if p.grad is not None)
