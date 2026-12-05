from collections import Counter

import torch

from meiiie.compression_lab import (
    ARMS, FORMS, QUESTION, bigram_occupancy, fact_records, fact_tokens, lookahead_views,
    prose_step,
)
from meiiie.config import MeiiieConfig
from meiiie.model import MeiiieV2


def test_distinct_engram_rows_exclude_duplicates_and_document_boundaries():
    stats = bigram_occupancy([16, 16, 3, 16, 17, 3, 16, 16], 32, (8, 16))
    assert stats == {"bigrams": 3, "distinct_bigrams": 2, "occupied": {8: 1, 16: 2}}


def test_lookahead_alignment_and_gradients_including_last_position():
    rows = torch.tensor([[4, 5, 6, 7], [10, 11, 12, 13]])
    x, y, z = lookahead_views(rows)
    assert x.tolist() == [[4, 5], [10, 11]]
    assert y.tolist() == [[5, 6], [11, 12]]
    assert z.tolist() == [[6, 7], [12, 13]]
    torch.manual_seed(12)
    model = MeiiieV2(MeiiieConfig(vocab_size=16, n_layers=2, d_model=16, n_heads=2,
                                  n_kv_heads=1, ffn_hidden=32, engram_dim=8,
                                  engram_buckets=32, max_seq_len=4))
    adapter = torch.nn.Linear(16, 16, bias=False)
    optimizer = torch.optim.AdamW([*model.parameters(), *adapter.parameters()], lr=.002)
    hidden = []
    with model.final_norm.register_forward_hook(lambda module, inputs, out: hidden.append(out)) as hook:
        arm = model, adapter, hook, hidden, optimizer
        initial = prose_step(arm, x, y, z)
        grads = [p.grad for p in (adapter.weight, model.embed.weight, model.layers[0].attn.o_proj.weight)]
        assert all(g.isfinite().all() and g.norm() > 0 for g in grads)
        assert prose_step(arm, x, y, z) < initial
        assert not hidden


def test_fact_exposures_equal_budget_and_unseen_prompt():
    baseline, gold = fact_records("once", 41)
    for arm in ARMS:
        records, answers = fact_records(arm, 41)
        assert answers == gold and len(set(answers[:20])) == 20
        assert len(records) == len(baseline) == 960
        assert [f for _, f in records] == [f for _, f in baseline]
        assert len({len(fact_tokens(a)) for a in answers}) == 1
        for i in range(20):
            forms = Counter(f for subject, f in records if subject == i)
            expected = {"once": {0: 1}, "repeat": {0: 4}, "diverse": dict.fromkeys(range(4), 1)}
            assert forms == expected[arm]
            assert all(QUESTION.format(i) != form.format(i) for form in FORMS)
