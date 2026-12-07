"""Unit tests for EngramV2 (Multi-Order, Multi-Head Hash, QK-Norm Gate, CPU Offload, Step Parity)."""

from __future__ import annotations

import torch

from meiiie.engram_v2 import EngramV2, EngramV2Config


def test_engram_v2_identity_at_init_and_finite_backward() -> None:
    torch.manual_seed(42)
    cfg = EngramV2Config(d_model=64, buckets=256, mem_dim=48, orders=(2, 3, 4), num_hash_heads=2, gate_dim=32)
    mod = EngramV2(cfg)
    h = torch.randn(2, 12, 64, requires_grad=True)
    ids = torch.randint(0, 1000, (2, 12))
    out = mod(h, ids)
    # Zero-initialized v_proj means exact residual identity at step 0
    assert torch.allclose(out, h, atol=1e-6)

    # Perturb v_proj so gradients flow cleanly through q, k, v, and table weights
    with torch.no_grad():
        mod.v_proj.weight.normal_(std=0.05)
    out2 = mod(h, ids)
    loss = out2.pow(2).mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert h.grad is not None and torch.isfinite(h.grad).all()
    assert mod.table.weight.grad is not None and mod.table.weight.grad.abs().sum() > 0
    assert mod.q_proj.weight.grad is not None and mod.q_proj.weight.grad.abs().sum() > 0
    assert mod.k_proj.weight.grad is not None and mod.k_proj.weight.grad.abs().sum() > 0


def test_engram_v2_doc_boundary_isolation() -> None:
    torch.manual_seed(7)
    cfg = EngramV2Config(d_model=32, buckets=128, mem_dim=24, orders=(2, 3, 4), num_hash_heads=2, gate_dim=16)
    mod = EngramV2(cfg)
    with torch.no_grad():
        mod.v_proj.weight.normal_(std=0.1)

    # Doc 0 = tokens [0..3], Doc 1 = tokens [4..7]. Mutating Doc 0 MUST NOT alter Doc 1 output!
    h = torch.randn(1, 8, 32)
    doc_ids = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]])
    ids_a = torch.tensor([[10, 20, 30, 40, 50, 60, 70, 80]])
    ids_b = torch.tensor([[99, 88, 77, 66, 50, 60, 70, 80]])

    out_a = mod(h, ids_a, doc_ids=doc_ids)
    out_b = mod(h, ids_b, doc_ids=doc_ids)
    assert torch.allclose(out_a[:, 4:], out_b[:, 4:], atol=1e-6)
    # Token 4 is start of Doc 1 -> no valid 2/3/4-gram -> exact identity h[:, 4]
    assert torch.allclose(out_a[:, 4], h[:, 4], atol=1e-6)


def test_engram_v2_incremental_forward_step_exact_parity() -> None:
    torch.manual_seed(123)
    cfg = EngramV2Config(d_model=48, buckets=256, mem_dim=48, orders=(2, 3, 4), num_hash_heads=2, gate_dim=24)
    mod = EngramV2(cfg).eval()
    with torch.no_grad():
        mod.v_proj.weight.normal_(std=0.08)

    h = torch.randn(2, 10, 48)
    ids = torch.randint(5, 500, (2, 10))
    doc_ids = torch.tensor([[0, 0, 0, 0, 0, 1, 1, 1, 1, 1], [0, 0, 1, 1, 1, 1, 2, 2, 2, 2]])
    full_out = mod(h, ids, doc_ids=doc_ids)

    # Prefill first 4 tokens, then decode 1 token at a time
    hist_ids = None
    hist_docs = None
    chunks = []
    out_pre, hist_ids, hist_docs = mod.forward_step(
        h[:, :4], ids[:, :4], hist_ids, hist_docs, doc_ids[:, :4]
    )
    chunks.append(out_pre)
    for t in range(4, 10):
        out_t, hist_ids, hist_docs = mod.forward_step(
            h[:, t : t + 1], ids[:, t : t + 1], hist_ids, hist_docs, doc_ids[:, t : t + 1]
        )
        chunks.append(out_t)
    step_out = torch.cat(chunks, dim=1)
    max_diff = (full_out - step_out).abs().max().item()
    assert max_diff < 1e-5, f"forward_step diverged from forward(): max_diff={max_diff}"


def test_engram_v2_cpu_offload_exact_parity() -> None:
    torch.manual_seed(99)
    cfg_mem = EngramV2Config(d_model=32, buckets=512, mem_dim=24, orders=(2, 3), num_hash_heads=2, cpu_offload=False)
    cfg_cpu = EngramV2Config(d_model=32, buckets=512, mem_dim=24, orders=(2, 3), num_hash_heads=2, cpu_offload=True)
    m1 = EngramV2(cfg_mem).eval()
    m2 = EngramV2(cfg_cpu).eval()
    m2.load_state_dict(m1.state_dict())
    with torch.no_grad():
        m1.v_proj.weight.normal_(std=0.05)
        m2.v_proj.weight.copy_(m1.v_proj.weight)
    h = torch.randn(2, 9, 32)
    ids = torch.randint(1, 300, (2, 9))
    assert torch.allclose(m1(h, ids), m2(h, ids), atol=1e-6)


def test_engram_v2_reduces_loss_on_vietnamese_4gram_idiom_task() -> None:
    """Prove EngramV2 learns 4-gram idiomatic lookup and drops synthetic loss cleanly."""
    torch.manual_seed(2026)
    vocab, d_model = 64, 32
    emb = torch.nn.Embedding(vocab, d_model)
    engram = EngramV2(
        EngramV2Config(d_model=d_model, buckets=256, mem_dim=48, orders=(2, 3, 4), num_hash_heads=2, gate_dim=16)
    )
    head = torch.nn.Linear(d_model, vocab, bias=False)
    opt = torch.optim.AdamW(list(emb.parameters()) + list(engram.parameters()) + list(head.parameters()), lr=3e-2)

    # Synthetic 4-gram sequences where next token depends strictly on exact 3/4-gram history
    seqs = torch.tensor(
        [
            [1, 2, 3, 4, 10, 11, 12, 13],
            [1, 2, 3, 5, 20, 21, 22, 23],
            [9, 8, 7, 4, 30, 31, 32, 33],
            [9, 8, 7, 5, 40, 41, 42, 43],
        ]
    )
    x, y = seqs[:, :-1], seqs[:, 1:]

    losses = []
    for _ in range(40):
        opt.zero_grad()
        h = engram(emb(x), x)
        logits = head(h)
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, vocab), y.reshape(-1))
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
        losses.append(loss.item())

    assert losses[-1] < losses[0] * 0.25, f"EngramV2 failed to drop synthetic loss: {losses[0]:.4f} -> {losses[-1]:.4f}"
