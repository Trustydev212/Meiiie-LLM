"""Unit tests for Best-Fit Decreasing sequence packing (Meiiie-1B v4 / xllm adoption)."""

from __future__ import annotations

import random

from meiiie.best_fit_packing import best_fit_pack_sequences, packing_efficiency


def test_best_fit_packing_preserves_every_token_and_doc_boundaries() -> None:
    rng = random.Random(2026)
    docs = [[rng.randint(10, 30000) for _ in range(rng.randint(120, 2600))] for _ in range(250)]
    packed = best_fit_pack_sequences(docs, seq_len=4096, eos_id=1, pad_id=0)

    eff = packing_efficiency(packed)
    assert eff >= 0.985, f"Expected >98.5% packing efficiency, got {eff:.4f}"

    # Verify exact token count preservation & valid cu_seqlens
    expected_tokens = sum(len(d) + 1 for d in docs)  # +1 for eos_id
    actual_real_tokens = sum(len(p.tokens) - p.pad_tokens for p in packed)
    assert actual_real_tokens == expected_tokens

    for p in packed:
        assert len(p.tokens) == 4096
        cu = p.cu_seqlens
        assert cu[0] == 0
        assert cu[-1] == 4096 - p.pad_tokens
        for start, end in zip(cu[:-1], cu[1:]):
            assert end > start
            assert p.tokens[end - 1] == 1  # every non-truncated doc ends with EOS


def test_best_fit_packing_handles_oversized_documents() -> None:
    long_doc = list(range(10, 9010))  # 9000 tokens -> splits into 4096 + 4096 + 809 (with EOS)
    packed = best_fit_pack_sequences([long_doc], seq_len=4096, eos_id=2, pad_id=0)
    assert len(packed) == 3
    assert packed[0].pad_tokens == 0
    assert packed[1].pad_tokens == 0
    assert packed[2].cu_seqlens == (0, 809)
    assert packed[2].tokens[808] == 2
