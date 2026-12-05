"""Release checks on the published v6.3 bytes and the gates that protect them."""
from collections import Counter, defaultdict
from hashlib import sha256
import json

import pytest
from tokenizers import Tokenizer

from meiiie import build_sft_v6 as sft
from meiiie.chat_format import encode_multiturn_sft


def test_shipped_bytes_sources_and_tokens():
    target = sft.ASSETS / "sft_v6"
    manifest = json.loads((target / "manifest.json").read_bytes())
    tokenizer = Tokenizer.from_file(str(sft.TOKENIZER))
    assert manifest["version"] == "sft_v6.5"
    assert (manifest["train"]["rows"], manifest["eval"]["rows"]) == (19645, 1683)
    assert len(manifest["frozen_prompt_counts"]) == 7
    assert sum(manifest["frozen_prompt_counts"].values()) == 1158
    assert manifest["vivid_audit"]["choices"] == 800
    assert manifest["vivid_audit"]["phrase_hits"] == 0
    rows = {}
    for split in sft.SPLITS:
        path = target / f"{split}_sft.jsonl"
        raw = path.read_bytes()
        assert sha256(raw).hexdigest() == manifest["sha256"][path.name]
        stats = manifest[split]
        for field in ("frozen_overlap_rows", "vietnamese_ai_slop_hits", "placeholder_hits", "dropped_rows"):
            assert stats[field] == 0
        by_source = defaultdict(sha256)
        counts, tokens = Counter(), Counter()
        lengths, rows[split] = [], []
        packs = defaultdict(list)
        for line in raw.splitlines(keepends=True):
            r = json.loads(line)
            rows[split].append(r)
            source = r["source"]
            by_source[source].update(line)
            counts[source] += 1
            ids, mask = encode_multiturn_sft(tokenizer, r["messages"], 768, r["domain_tag"])
            lengths.append(len(ids))
            tokens[source] += sum(mask)
            if source in sft.NEW_PACKS:
                packs[source].append({**r, "source": r["original_source"]})
        assert sum(counts.values()) == stats["rows"] == manifest["vivid_audit"]["rows_scanned"][path.name]
        assert sum(tokens.values()) == stats["supervised_tokens"]
        assert (sum(lengths), max(lengths)) == (stats["encoded_tokens"], stats["max_encoded_tokens"])
        assert stats["avg_encoded_tokens"] == sum(lengths) / len(lengths)
        assert set(by_source) == set(stats["sources"])
        for source, values in stats["sources"].items():
            assert (counts[source], tokens[source], by_source[source].hexdigest()) == (
                values["rows"], values["supervised_tokens"], values["sha256"])
        for source, expected in sft.NEW_PACKS.items():
            name = ("eval_" if split == "eval" else "") + source + ".jsonl"
            pack = sft.ASSETS / "astra_curriculum" / name
            assert sha256(pack.read_bytes()).hexdigest() == manifest["astra_input_sha256"][name]
            assert len(packs[source]) == expected[split]
            for r in packs[source]:
                del r["original_source"]
                if r.pop("_added_domain_tag", False):
                    r.pop("domain_tag", None)
            def canonical(r):
                return json.dumps(r, sort_keys=True, ensure_ascii=False)
            assert Counter(map(canonical, packs[source])) == Counter(map(canonical, sft.read_rows(pack)))
    assert sft.audit_isolation(rows) == manifest["isolation"]
    for r in rows["train"]:
        assert sft.legacy_quality_reject(r) is None
    for source, cap in sft.VIQUAD_TRAIN_CAPS.items():
        assert manifest["train"]["sources"][source]["rows"] == cap
    fixed, = [r for r in rows["train"] if r["messages"][0]["content"].startswith("Nếu bác bảo “bác nấu dư tay")]
    assert fixed["messages"][1]["content"].endswith("chưa phải lời chê món bác tặng.")
    for r in rows["train"]:
        if r["family_id"] == "lucbat_lb_0072":
            lines = r["messages"][1]["content"].splitlines()
            assert len(lines) == 4 and lines[0] == "Nhớ từng bản khói cùng sương"


def test_same_followup_with_different_context_and_answer_is_a_leak():
    def row(family, turns):
        return {"source": "curated_vn_chat", "family_id": family,
                "messages": [{"role": role, "content": text}
                             for role, text in zip(["user", "assistant"] * 2, turns)]}

    train = row("t", ["Nhắc việc ở sân.", "Phơi thóc.", "Sau đó?", "Thu thóc."])
    held = row("e", ["Nhắc việc ở bếp.", "Rửa rau.", "SAU ĐÓ!", "Đun nước."])
    rows = {"train": [train], "eval": [held]}
    with pytest.raises(AssertionError, match="normalized_user_prompt_overlap"):
        sft.audit_isolation(rows)
    sft.remove_legacy_prompt_overlap(rows)
    assert rows["train"][0]["messages"] == train["messages"][:2]
    assert rows["eval"] == [held]
    sft.audit_isolation(rows)


def test_vivid_clue_and_unlabelled_choice_and_frozen_turn_cores():
    hit, _ = sft.frozen_checker(include_vivid_cores=True)
    last = sft.read_rows(sft.ASSETS / "benchmarks/vivid_idioms_eval_v1.jsonl")[-1]
    for phrase in (last["choices"][-1][3:], last["question"].removeprefix(sft.vivid.STEM)):
        assert hit("Cụm được trích là “" + phrase + "”.")
    prompts, _ = sft.frozen_suite()
    assert all(hit(p) for p in prompts)


@pytest.mark.parametrize("turn,text", [(0, "[Dán đoạn văn ở đây]"), (1, "{tên người}"),
                                       (0, "Trong bối cảnh hiện nay, em đi đâu?"), (1, "rất xa " * 850)])
def test_split_rejects_damaged_turn(turn, text):
    messages = [{"role": "user", "content": "Em đi đâu?"}, {"role": "assistant", "content": "Em về nhà."}]
    messages[turn]["content"] = text
    row = {"family_id": "damaged", "source": "example", "domain_tag": "<|hoithoai|>", "messages": messages}
    with pytest.raises(AssertionError):
        sft.audit_split([row], lambda _: False, Tokenizer.from_file(str(sft.TOKENIZER)))
