import unicodedata
from dataclasses import replace
from unittest.mock import patch

import pytest
import torch
from torch.nn.functional import normalize

from meiiie.config import MeiiieConfig
from meiiie.fact_edit_layer import (FactBank, FactRecord, generate_with_fact_bank, last_user_text,
                                    normalized_span, prefill)
from meiiie.model import MeiiieV2
from research.bench_fact_edit import ADVERSARIAL


class Tokens:
    markers = {"<|user|>": 4, "<|assistant|>": 5, "<|end|>": 7}

    def token_to_id(self, token):
        return self.markers[token]

    def decode(self, ids, **kwargs):
        return " ".join({8: "Huế", 9: "mưa", 10: "khi nào"}[i] for i in ids)


@pytest.fixture
def chat():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(17)
        cfg = MeiiieConfig(vocab_size=64, d_model=32, n_heads=4, n_kv_heads=2,
                           n_layers=2, ffn_hidden=64, engram_buckets=64, engram_dim=16,
                           max_seq_len=32)
        model = MeiiieV2(cfg).eval()
        ids = torch.tensor([[11, 4, 8, 10, 7, 5]])
        expected, cache = model.forward_step(ids, last_token_only=True, respect_doc_boundaries=False)
        logits, actual_cache, h = prefill(model, ids)
        assert torch.equal(logits, expected)
        for a, b in zip(cache.layers, actual_cache.layers):
            assert torch.equal(a.key, b.key) and torch.equal(a.value, b.value)
        record = FactRecord("timeline/hue", ["huế"], normalize(h, dim=1), [20, 30, 7],
                            "Huế", "NQ 175", "2026-12-02")
        yield model, ids, FactBank([record], .90, .005)
    finally:
        torch.set_num_threads(threads)


def test_spans_and_boundary(chat):
    _, _, bank = chat
    assert bank.candidates(unicodedata.normalize("NFD", "Tại (HUẾ), khi nào?"))
    assert not bank.candidates("xhuế") and not bank.candidates("Huếch")
    assert normalized_span("BẮC–KẠN") == "bắc kạn"
    bank.records[0].query_cues = ["khi nào"]
    assert not bank.candidates("Mưa ở Huế") and bank.candidates("Huế, khi nào?")
    assert last_user_text([4, 8, 7, 5, 9, 7, 4, 9, 7, 5], Tokens()) == "mưa"
    assert last_user_text([4, 8, 7, 5, 9, 7, 5], Tokens()) == ""


def test_hit_includes_stop_respects_budget_and_reports_evidence(chat):
    model, ids, bank = chat
    for budget, tail in [(1, [20]), (3, [20, 30, 7]), (8, [20, 30, 7])]:
        output, trace = generate_with_fact_bank(model, ids, Tokens(), bank, max_new_tokens=budget)
        assert output.tolist() == [ids[0].tolist() + tail]
        assert trace["triggered"] and trace["complete"] == (budget >= 3)
        assert trace["cosine"] == pytest.approx(1) and trace["evidence"] == "NQ 175"
    output, trace = generate_with_fact_bank(model, ids, Tokens(), bank, stop_token_ids=[20])
    assert output[0, ids.size(1):].tolist() == [20] and not trace["complete"]


@pytest.mark.parametrize("case", ["off", "subject", "cosine", "margin", "nonchat"])
def test_abstention_has_bit_exact_logits_sampling_and_one_prefill(chat, case):
    model, ids, bank = chat
    record = bank.records[0]
    if case == "off":
        bank = None
    elif case == "subject":
        record.subject_aliases = ["bắc kạn"]
    elif case == "cosine":
        record.key_vecs.neg_()
    elif case == "margin":
        bank.records.append(replace(record, fact_id="other"))
    else:
        ids = ids[:, :-1]
    options = dict(max_new_tokens=8, temperature=.7, repetition_penalty=1.15, eos_token_id=-1)
    step = model.forward_step
    captures = []

    def observed(*args, **kwargs):
        result = step(*args, **kwargs)
        captures.append(result[0].clone())
        return result

    with patch.object(model, "forward_step", side_effect=observed):
        torch.manual_seed(112)
        expected = model.generate(ids, **options)
        before, captures = captures, []
        torch.manual_seed(112)
        actual, trace = generate_with_fact_bank(model, ids, Tokens(), bank, **options)
    assert not trace["triggered"] and torch.equal(actual, expected)
    assert len(before) == len(captures) == 8
    assert all(torch.equal(a, b) for a, b in zip(before, captures))


def test_margin_competes_only_across_distinct_records(chat):
    _, _, bank = chat
    r = bank.records[0]
    r.key_vecs = r.key_vecs.repeat(2, 1)
    ranked = bank.rank(r.key_vecs[0], [r])
    assert bank.select(ranked)[0] is r
    assert bank.select([(r, .89)])[0] is None
    assert bank.select([(r, .9)])[0] is r
    assert bank.select([(r, .95), (replace(r, fact_id="other"), .947)])[0] is None


@pytest.fixture(scope="module")
def deployed():
    from meiiie.build_fact_bank_vn import BANK, CHECKPOINT, TOKENIZER, _load_model, Tokenizer

    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        yield (_load_model(CHECKPOINT, torch.device("cpu"))[0], Tokenizer.from_file(str(TOKENIZER)),
               FactBank.load(BANK, CHECKPOINT, TOKENIZER))
    finally:
        torch.set_num_threads(threads)


@pytest.mark.parametrize("prompt", ADVERSARIAL)
def test_deep1_real_checkpoint_abstains(deployed, prompt):
    from meiiie.build_fact_bank_vn import prompt_ids

    model, tok, bank = deployed
    ids = prompt_ids(tok, prompt)
    options = dict(max_new_tokens=2, temperature=0.)
    actual, trace = generate_with_fact_bank(model, ids, tok, bank, **options)
    assert not trace["triggered"] and torch.equal(actual, model.generate(ids, **options))


@pytest.mark.parametrize(("prompt", "fid"), [
    ("Kon Tum ghép vào đâu", "merger/Quảng Ngãi"),
    ("Bac Kan cu nhap vao tinh nao", "merger/Thái Nguyên"),
    ("trung tâm điều hành của tỉnh Gia Lai", "center/Gia Lai"),
])
def test_short_geography_requests(deployed, prompt, fid):
    from meiiie.build_fact_bank_vn import prompt_ids

    model, tok, bank = deployed
    output, trace = generate_with_fact_bank(model, prompt_ids(tok, prompt), tok, bank)
    record = next(r for r in bank.records if r.fact_id == fid)
    assert trace.get("fact_id") == fid and trace["complete"]
    assert output[0, -len(record.answer_ids):].tolist() == record.answer_ids


def test_years_transforms_and_folded_collisions(chat):
    _, _, bank = chat
    record = bank.records[0]
    assert not bank.candidates("Huế năm 1975?")  # Legacy record has no verified year.
    record.valid_years = [2025, 2026]
    record.query_cues = ["trụ sở"]
    for y in (1800, 1950, 1975, 2020, 2024, 2100):
        assert not bank.candidates(f"Trụ sở Huế năm {y}?")
    assert bank.candidates("Tru so Hue nam 2025?")
    assert bank.candidates("Năm 2024 còn tên cũ, đến năm 2025 trụ sở Huế ở đâu?")
    assert bank.candidates("So sánh trụ sở Huế trước năm 2024 và sau năm 2025?")
    assert not bank.candidates("Trụ sở Huế năm 2024 và năm 2025?")
    assert not bank.candidates("Trụ sở Huế trước năm 1950 và sau năm 1975?")
    for verb in ("dịch câu", "dịch sang", "translate", "viết thơ", "làm thơ", "đếm số từ",
                 "chuyển sang tiếng Anh", "sửa lỗi chính tả", "viết lại câu"):
        assert not bank.candidates(f"Bạn hãy {verb}: trụ sở Huế ở đâu?")
    bank.records.append(replace(record, fact_id="other", subject_aliases=["huề"]))
    assert not bank.candidates("Tru so Hue?")
    assert bank.candidates("Trụ sở Huế?") == [record]
