"""Release contracts, leakage canaries and genuine on-policy CPU updates."""
from collections import Counter
from hashlib import sha256
import json
import math
import random
import unicodedata

import pytest
import torch
from tokenizers import Tokenizer

from meiiie import build_rlvr_v2 as pack, post_train as stage
from meiiie.build_vn_deep_reasoning import MIDTRAIN
from meiiie.config import MeiiieConfig
from meiiie.dedup_audit import documents
from meiiie.model import MeiiieV2
from meiiie.rlvr_isolation import TOKENIZER, audit_inputs
from meiiie.verifiers_vn import verify_extractive_summary, verify_format_constraints, verify_state_tracking


@pytest.fixture(scope="module")
def rows():
    return pack.v1.read_rows(pack.DATA)


def test_release_and_train_lineage(rows):
    report = json.loads(pack.MANIFEST.read_text("utf8"))
    assert 2200 <= len(rows) == report["rows"] <= 2400
    assert sha256(pack.DATA.read_bytes()).hexdigest() == report["sha256"]
    assert len({stage.rlvr_prompt_text(r) for r in rows}) == report["distinct_policy_prompts"]
    assert pack.check_controls(rows) == report["tasks"] == Counter(r["task_type"] for r in rows)
    legacy = pack.v1.read_rows(pack.v1.DATA)
    excluded = {r["v1_line"] for r in report["v1_exclusions"]}
    retained = [r for i,r in enumerate(legacy, 1) if i not in excluded]
    for r in retained:
        if r["task_type"] == "luc_bat":
            r["spec"]["strict_prosody"] = True
        if r["task_type"] == "format" and r["spec"].get("exact_bullets") == 3:
            hour = r["reference"].splitlines()[-1].removeprefix("- Giờ bắt đầu: ")
            r["spec"]["required_keywords"].append(hour)
            assert stage.rlvr_reward(r, r["reference"].replace(hour, "nửa đêm")) < 0.5
    assert retained == rows[:report["v1_retained"]]
    sources = {}
    for name in pack.PACKS:
        for r in pack.train_rows(name):
            key = sha256(json.dumps(r["messages"], ensure_ascii=False).encode()).hexdigest()
            sources[name, key] = r
    for r in rows[len(retained):]:
        original = sources[r["source"], r["source_turns_sha256"]]
        assert original["split"] == "train" and r["family_id"] == original["family_id"]
        if r["source"] == pack.PACKS[0]:
            assert original["pillar"] == "A"
        if r["source"] == pack.PACKS[1]:
            assert original["domain"] in {"math", "chem", "computer"}
        if r["task_type"] == "state_tracking":
            ms = r["messages"]
            assert r["pillar"] in {"A", "B", "D"} and len(ms) >= 3
            assert ms == original["messages"][:len(ms)] and ms[-1]["role"] == "user"
            assert r["reference"] == original["messages"][len(ms)]["content"]
        if r["source"] == pack.PACKS[3]:
            assert original["pillar"] in {"A", "D"}


def test_release_isolation_and_positive_controls(rows):
    eval_row = pack.v1.read_rows(pack.v1.ASTRA / "eval_vn_multiturn_grounding_v1.jsonl")[0]
    question = eval_row["messages"][0]["content"]
    tok = Tokenizer.from_file(str(TOKENIZER))
    doc = next(ids for _,ids in documents(MIDTRAIN, tok.get_vocab_size()) if len(ids) > 50)
    canaries = [
        dict(task_type="format", prompt=question, spec={}, family_id=eval_row["family_id"]),
        dict(task_type="format", prompt="Dẫn lời. " + question + " Hết.", spec={}),
        dict(task_type="format", prompt=tok.decode(doc.tolist()), spec={}),
    ]
    hits, report = audit_inputs(rows + canaries)
    released = json.loads(pack.MANIFEST.read_text("utf8"))
    # Keep all historical pins. The two later holdouts carry their own pins.
    from meiiie.sft_v65_audit import PACKS
    expected = {k: v["sha256"] for k,v in released["references"].items()}
    for name in PACKS:
        manifest = json.loads((pack.v1.ASTRA / f"{name}.manifest.json").read_bytes())
        expected[f"assets/astra_curriculum/eval_{name}.jsonl"] = manifest["splits"]["eval"]["sha256"]
    actual = {k: v["sha256"] for k, v in report["references"].items()}
    # All historical pins (v2 + Night-2 PACKS) must remain unchanged, while newer SFT v7+ evals
    # are additionally audited for zero overlap above (strictly stronger than historical snapshot).
    assert expected.items() <= actual.items()
    assert set(hits) == set(range(len(rows), len(rows)+3))
    assert set(hits[len(rows)]) == {"family_id", "exact", "word8", "token8"}
    assert {"word8", "token8"} <= hits[len(rows)+1].keys()
    assert hits[len(rows)+2]["token8"][0].endswith("/midtrain_eval.bin")
    assert len(report["frozen_prompts"]) == 7 and sum(report["frozen_prompts"].values()) == 1158


def test_state_constraints():
    spec = dict(required_phrases=["Sa Thêu", "hạt điều"], forbidden_phrases=["Diệp Mơ"], max_sentences=1)
    assert verify_state_tracking(unicodedata.normalize("NFD", "SA   THÊU nhận hạt điều."), spec) == 1
    for bad in ("Sa Thêux nhận hạt điều.", "Sa Thêu nhận hạt.", "Sa Thêu đưa hạt điều cho Diệp Mơ.",
                "Sa Thêu nhận hạt điều. Mai nhận nữa.", "Chắc chắn rồi, Sa Thêu nhận hạt điều.",
                "Không phải Sa Thêu nhận hạt điều."):
        assert verify_state_tracking(bad, spec) < 0.5
    for bad in ("17,5", "-17", "1,17"):
        assert verify_state_tracking(bad, {"required_phrases": ["17"]}) < 0.5


def test_extraction_cannot_recombine_or_invent():
    source = "Cô Hà mang 1,5 kg mận đến Huế. Bác Hải chở 8 kg lê về Tam Kỳ. Vườn vừa hết bưởi."
    a, b, _ = source.split(". ")
    spec = dict(source_text=source, exact_bullets=2, max_words_per_bullet=12, forbidden_words=["bưởi"])
    gold = f"- {a}.\n- {b}."
    assert verify_extractive_summary(gold, spec) == 1
    for bad in (gold.replace("Huế", "Huế An"), gold.replace("Huế", "Tam Kỳ"), gold.replace("1,5", "5"),
                gold + "\n- Vườn vừa hết bưởi.", f"- {b}.\n- {a}.",
                f"- {a}.\n- Vườn vừa hết bưởi.", f"- {a}.\n- {a}."):
        assert verify_extractive_summary(bad, spec) < 0.5
    assert verify_extractive_summary(gold, {**spec, "max_words_per_bullet": 3}) < 0.5
    assert verify_extractive_summary(a + ".", dict(source_text=source, exact_sentences=1)) == 1
    assert verify_extractive_summary(a + ". " + b + ".", dict(source_text=source, exact_sentences=1)) < 0.5
    assert verify_extractive_summary("Sáng Mai có xe.", dict(source_text="Sáng mai có xe.", exact_sentences=1)) < 0.5


def test_per_item_limits_and_numbering():
    spec = {"exact_numbered_items": 2, "max_words_per_bullet": 2, "forbidden_words": ["nhé"]}
    assert verify_format_constraints("1. Đặt cân.\n2. Chỉnh kim.", spec) == 1
    for bad in ("1. Đặt cân.\n3. Chỉnh kim.", "1. Đặt cân.\n2. Chỉnh kim cân.", "1. Đặt nhé.\n2. Chỉnh kim."):
        assert verify_format_constraints(bad, spec) < 0.5


@pytest.mark.parametrize("tasks", [("luc_bat", "grounded"), ("math", "format"),
                                  ("state_tracking", "extractive_summary")])
def test_two_on_policy_cpu_steps(rows, tasks, monkeypatch):
    # Production samples one prompt per optimizer step. Select seeds, keeping
    # the complete release in the actual random sampler for all three runs.
    tok = Tokenizer.from_file(str(TOKENIZER))
    def encode(text):
        return tok.encode(text, add_special_tokens=False).ids
    limit = 15 if tasks[0] == "state_tracking" else 45
    for seed in range(10000):
        rng = random.Random(seed)
        selected = [rng.choice(rows), rng.choice(rows)]
        if tuple(r["task_type"] for r in selected) == tasks and max(len(encode(r["reference"])) for r in selected) <= limit:
            break
    else:
        pytest.fail("No seed visited the requested tasks")
    pairs = []
    completion_lengths = []
    for r in selected:
        text = stage.rlvr_prompt_text(r)
        prefix = encode(text)
        if "messages" in r:
            assert prefix.count(tok.token_to_id("<|user|>")) == (len(r["messages"])+1)//2
            assert all(m["content"] in text for m in r["messages"])
        stop = "<eos>" if r["task_type"] == "luc_bat" else "<|end|>"
        for value in (r["reference"], pack.corrupt(r)):
            completion = encode(value) + [tok.token_to_id(stop)]
            pairs.append((prefix + completion, [0] * (len(prefix)-1) + [1] * len(completion)))
            completion_lengths.append(len(completion))

    # Fit just these four TRAIN continuations so an on-policy group can sample
    # both outcomes in the unmodified 32K vocabulary, including long extracts.
    torch.manual_seed(12162)
    cfg = MeiiieConfig(vocab_size=tok.get_vocab_size(), d_model=32, n_layers=2, n_heads=4,
                       n_kv_heads=2, ffn_hidden=64, engram_buckets=31, engram_dim=8, max_seq_len=384)
    model = MeiiieV2(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=0.012, weight_decay=0)
    inp, targets, mask = stage._collate_masked(pairs, 0, torch.device("cpu"))
    for _ in range(100):
        opt.zero_grad()
        loss = -(stage.per_token_logp(model, inp, targets) * mask).sum() / mask.sum()
        loss.backward()
        opt.step()
        if loss.item() < 0.13:
            break
    before = model.embed.weight.detach().clone()
    gradients, losses = [], []
    model.embed.weight.register_hook(lambda g: gradients.append(float(g.norm())))
    compute = stage.grpo_loss

    def observe(*args, **kwargs):
        result = compute(*args, **kwargs)
        losses.append(result[0].item())
        return result

    monkeypatch.setattr(stage, "grpo_loss", observe)
    report = stage.run_grpo(model, tok, rows, torch.device("cpu"), steps=2, group_size=12,
                            max_new_tokens=max(completion_lengths)+3, lr=0.0005, kl_coef=0, seed=seed)
    assert report["skipped_zero_adv"] == 0 and set(report["per_task"]) == set(tasks)
    assert all(m["rollouts"] == 12 and 0 < m["pass_rate"] < 1 for m in report["per_task"].values())
    assert len(losses) == len(gradients) == 2 and all(map(math.isfinite, losses + gradients))
    assert min(gradients) > 0 and not torch.equal(before, model.embed.weight)
    print(dict(seed=seed, tasks=tasks, policy_losses=losses, embedding_grad_norms=gradients))
