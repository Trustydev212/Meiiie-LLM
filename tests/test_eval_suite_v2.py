"""CPU regressions for frozen task selection, likelihoods, and free-running chat."""

from collections import Counter
import json
from unittest.mock import patch

import pytest
import torch
from tokenizers import Tokenizer

from meiiie import eval_suite_v2 as suite
from meiiie.chat_format import format_messages_prompt, get_stop_token_ids
from meiiie.config import MeiiieConfig
from meiiie.model import MeiiieV2
from meiiie.verifiers_vn import verify_math_numeric


@pytest.fixture
def tiny():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        tok = Tokenizer.from_file(str(suite.DEFAULT_TOKENIZER))
        with torch.random.fork_rng():
            torch.manual_seed(17)
            cfg = MeiiieConfig(vocab_size=tok.get_vocab_size(), d_model=16, n_layers=1,
                               n_heads=2, n_kv_heads=1, ffn_hidden=32, max_seq_len=512,
                               engram_buckets=64, engram_dim=8)
            yield MeiiieV2(cfg).eval(), tok
    finally:
        torch.set_num_threads(threads)


@pytest.mark.parametrize("task,n", [("math", 120), ("vivid", 200), ("vmlu", 744),
                                    ("heldout", 25), ("multiturn", 10)])
def test_frozen_loaders(task, n):
    rows = suite.load_rows(task)
    assert len(rows) == len({r["id"] for r in rows}) == n
    if task == "math":
        subset = suite.load_rows(task, 60)
        assert len(subset) == 60
        assert set(Counter(r["source"] for r in subset).values()) == {7, 8}
        assert subset == suite.load_rows(task, 60)
        for row in rows:
            for user, ref in zip(row["messages"][::2], row["messages"][1::2]):
                assert verify_math_numeric(user["content"], ref["content"], ref["content"], row["family_id"])
    elif task in {"vivid", "vmlu"}:
        assert all(r["choices"]["ABCD".index(r["answer"])] for r in rows)
    else:
        assert all(r.get("prompt") or r.get("turns") for r in rows)


@torch.inference_mode()
def test_cloze_matches_token_by_token_reference(tiny):
    model, tok = tiny
    row = dict(id="idiom", category="test", answer="C", question="Đây là gì?",
               choices=["A. Lá", "B. Ếch ngồi đáy giếng", "C. Tình", "D. Ăn quả nhớ kẻ trồng cây"])
    result = suite.eval_vivid(model, tok, [row], "cpu")
    actual = result["results"][0]
    prefix = tok.encode("Câu hỏi: Đây là gì?\nĐáp án:", add_special_tokens=False).ids
    for choice in row["choices"]:
        letter, phrase = choice.split(".")
        ids = list(prefix)
        total = 0
        for token in tok.encode(phrase, add_special_tokens=False).ids:
            logits = model(torch.tensor([ids]), respect_doc_boundaries=False)["logits"][0, -1]
            total += logits.log_softmax(-1)[token].item()
            ids.append(token)
        assert actual["logp_per_byte"][letter] == pytest.approx(total / len(phrase.encode("utf-8")), abs=1e-5)
    assert result["choice_distribution"][actual["prediction"]] == 1
    assert sum(result["choice_distribution"].values()) == 1
    assert result["by_category"]["test"]["passed"] == int(actual["prediction"] == "C")
    swapped = suite.eval_vivid(model, tok, [row | {"answer": "B"}], "cpu")
    assert swapped["results"][0]["logp_per_byte"] == actual["logp_per_byte"]


def test_cached_greedy_matches_uncached(tiny):
    model, tok = tiny
    history = [dict(role="user", content="Xin chào")]
    x = torch.tensor([tok.encode(format_messages_prompt(history), add_special_tokens=False).ids])
    stops = get_stop_token_ids(tok)
    with patch.object(model, "forward_step", wraps=model.forward_step) as step:
        reply, n, stopped = suite.greedy_reply(model, tok, history, "cpu", 6)
        assert [call.args[0].shape[1] for call in step.call_args_list] == [x.shape[1]] + [1] * (n-1)
    ids = model.generate(x, max_new_tokens=6, stop_token_ids=stops, use_cache=False)[0, x.shape[1]:].tolist()
    assert n == len(ids)
    assert stopped == (ids[-1] in stops)
    assert reply == tok.decode(ids[:-1] if stopped else ids, skip_special_tokens=False).strip()


@pytest.mark.parametrize("stop", ["<eos>", "<|end|>"])
def test_native_stop_ends_reply_at_first_token(tiny, stop):
    model, tok = tiny
    def force_stop(module, inputs, logits):
        logits.fill_(-1)
        logits[..., tok.token_to_id(stop)] = 1
    hook = model.lm_head.register_forward_hook(force_stop)
    try:
        assert suite.greedy_reply(model, tok, [dict(role="user", content="Chào")], "cpu") == ("", 1, True)
    finally:
        hook.remove()


def test_native_chat_and_semantic_veto(tiny):
    model, tok = tiny
    row = dict(id="echo-probe", cat="reading_ground", mode="tho",
               prompt="Bạn vừa viết gì?", must_any=["viết"])
    def echo(x, **kwargs):
        expected = format_messages_prompt([dict(role="user", content=row["prompt"])])
        assert x.tolist() == [tok.encode(expected, add_special_tokens=False).ids]
        assert kwargs["use_cache"] and kwargs["repetition_penalty"] == 1 and kwargs["temperature"] == 0
        reply = tok.encode(row["prompt"], add_special_tokens=False).ids
        return torch.cat((x, torch.tensor([reply])), dim=1)
    with patch.object(model, "generate", side_effect=echo):
        result = suite.eval_harness_v1(model, tok, "cpu", probes=[row],
                                       repetition_penalty=1, native_chat_only=True)
    assert (result["passed"], result["strict_passed"]) == (1, 0)
    assert "prompt_echo" in result["results"][0]["semantic_reasons"]


def test_math_uses_own_history_and_final_turn(monkeypatch):
    row = next(r for r in suite.load_rows("math") if len(r["messages"]) == 4)
    prompts = []
    final = row["messages"][-1]["content"]
    def generate(model, tok, history, device):
        prompts.append(format_messages_prompt(history))
        return ("My first reply" if len(prompts) == 1 else final), 3, True

    monkeypatch.setattr(suite, "greedy_reply", generate)
    result = suite.eval_math(None, None, [row], "cpu")
    assert "My first reply" in prompts[1]
    assert row["messages"][1]["content"] not in prompts[1]
    assert final not in prompts[1]
    assert result["passed"] == 1 and result["all_turns_correct"]["passed"] == 0
    assert result["generated_tokens_including_stops"] == 6


@pytest.mark.parametrize("kind,reference,correct,wrong", [
    ("discount", "Được bớt 170 nghìn đồng.", "170000 đồng", "170 đồng"),
    ("rem", "Xếp được 18 vỉ đầy, còn lại 9 quả.", "18 vỉ đầy, còn lại 9 quả", "9"),
    ("share", "Còn lại 36 quả ổi. Mỗi khay được 12 quả ổi.", "12 quả ổi", "36 quả ổi"),
    ("clock", "Khi ấy là 14 giờ 18 phút.", "14 giờ 18 phút", "18 phút"),
    ("height", "Vân, Minh, Tâm.", "Vân, Minh, Tâm", "Tâm, Minh, Vân"),
    ("digits", "22", "22", "Có 22 quả."),
    ("yes_no", "Có", "có", "Có hoặc Không"),
    ("rect", "Diện tích bằng 195 cm².", "195 cm²", "195 cm"),
])
def test_whole_answer_grading(kind, reference, correct, wrong):
    family = f"math_logic_vn_v1/category/{kind}/scene"
    assert verify_math_numeric("?", correct, reference, family)
    for invalid in (wrong, " ", correct + " hoặc 999", "không phải " + correct):
        assert not verify_math_numeric("?", invalid, reference, family)


def test_cli_all_tasks(tmp_path, monkeypatch, tiny):
    model, tok = tiny
    checkpoint = tmp_path / "model.pt"
    torch.save({"config": model.cfg.to_dict(), "model": model.state_dict()}, checkpoint)
    for task in suite.FILES:
        row = suite.load_rows(task)[0]
        path = tmp_path / f"{task}.jsonl"
        path.write_text(json.dumps(row), encoding="utf-8")
        monkeypatch.setitem(suite.FILES, task, path)
    out = tmp_path / "report.json"
    suite.main(["--checkpoint", str(checkpoint), "--out", str(out), "--device", "cpu",
                "--tasks", "vivid,math,heldout,multiturn,vmlu"])
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["device"] == "cpu" and report["precision"] == "FP32"
    assert report["checkpoint_sha256_prefix"] == suite.file_hash(checkpoint)[:16]
    assert report["tokenizer_sha256"] == suite.file_hash(suite.DEFAULT_TOKENIZER)
    assert all(r["sample_count"] == 1 and r["wall_seconds"] > 0 for r in report["tasks"].values())
    for task in ("heldout", "multiturn"):
        r = report["tasks"][task]["results"][0]
        assert r["strict_passed"] == (r["passed"] and not r["semantic_reasons"])
    assert report["tasks"]["vmlu"]["n_questions"] == 1
