"""Verify the released GD3 rows against the frozen suites and the source text."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import re

import numpy as np
import pyarrow.parquet as pq
import pytest
from tokenizers import Tokenizer

from meiiie import build_vn_literature_idioms as lit
from meiiie.data_clean import clean_document
from meiiie.literary_passages import DETAILS, NOISE
from meiiie.prosody import check_luc_bat


@pytest.fixture(scope="module")
def rows():
    return {s: lit.read_rows(lit.OUT / (prefix + lit.VERSION + ".jsonl"))
            for s, prefix in (("train", ""), ("eval", "eval_"))}


def test_shipped_chat_and_split(rows):
    tok = Tokenizer.from_file(str(lit.TOKENIZER))
    guard = lit.Guard(tok)
    manifest = json.loads((lit.OUT / f"manifest_{lit.VERSION}.json").read_bytes())
    report = lit.audit(rows, tok, guard)
    for split, batch in rows.items():
        assert manifest[split] == report[split]
        assert len(batch) == (1000 if split == "train" else 100)
        counts = Counter(r["source"] for r in batch)
        assert counts == ({"unused_parquet": 500, "viet_wiki_clean": 280, "VIVID": 220}
                          if split == "train" else {"unused_parquet": 50, "viet_wiki_clean": 28, "VIVID": 22})
        assert {r["task"] for r in batch} >= {
            "continuation", "prose_reading", "topic_sentence", "followup", "usage", "ca_dao"}
        for r in batch:
            turns = r["messages"]
            assert [m["role"] for m in turns] == ["user", "assistant"] * (2 if r["task"] == "followup" else 1)
            assert all(m["content"].strip() for m in turns)
    assert guard.counts["midtrain_eval_sha256"] == sha256(lit.BINARY.read_bytes()).hexdigest()

    def hit(text):
        return guard.reject(lit.dialogue("detail", "probe", "Đọc thử.", text))

    for row in lit.read_rows(lit.vivid.OUTPUT):
        for phrase in [row["question"], row["question"].removeprefix(lit.vivid.STEM), *row["choices"], *(c[3:] for c in row["choices"])]:
            assert hit(phrase)
            assert all(hit(fragment) for fragment in lit.grams(lit.FOLD(phrase), 3))
    for path in lit.FROZEN:
        strings = (s for row in lit.read_rows(lit.ASSETS / path) for s in lit.vivid._strings(row))
        phrase = next(s for s in strings if len(lit.words_key(s).split()) >= 8)
        assert hit(" ".join(lit.words_key(phrase).split()[:8]))
    assert all(hit(p) for p in lit.IDENTITY_EVAL_PROMPTS)
    ids = np.fromfile(lit.BINARY, dtype="<u2")
    for i in (17, len(ids)//2, len(ids)-8):
        assert ids[i:i+8].tobytes() in guard.token_eight
    assert lit.encode(lit.dialogue("detail", "probe", "Kể đi.", "cây bàng " * 1000), tok) is None


def test_prose_grounding(rows):
    pending = defaultdict(lambda: defaultdict(list))
    for batch in rows.values():
        for r in batch:
            if r["source"] == "unused_parquet":
                pending[r["shard"]][r["row"]].append(r)
    _, paths = lit.load_unused_shard_paths()
    assert set(pending) <= {p.name for p in paths}
    digests = set()
    for path in paths:
        lookup = pending.get(path.name)
        if not lookup:
            continue
        offset = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=2048, columns=["text", "domain"]):
            for pos in [pos for pos in lookup if offset <= pos < offset + len(batch)]:
                raw = batch.column(0)[pos-offset].as_py()
                doc = clean_document(raw, batch.column(1)[pos-offset].as_py(), drop_cn_webnovel=True)
                assert doc.kept and doc.split == "train"
                assert lit.stable_bucket(doc.doc_hash, 1000) >= 25
                for r in lookup.pop(pos):
                    passage = doc.text.splitlines()[r["paragraph"]]
                    assert passage in raw.replace("\r\n", "\n") or passage in lit.unicodedata.normalize("NFC", raw)
                    assert r["doc_key"] == doc.doc_hash
                    assert not NOISE.search(passage)
                    assert 250 <= len(passage) <= 700
                    ss = re.split(r"(?<=[.!?])\s+", passage)
                    assert 2 <= len(ss) <= 5
                    digest = sha256(passage.encode()).hexdigest()
                    assert r["passage_sha256"] == digest and digest not in digests
                    digests.add(digest)
                    q, a = (m["content"] for m in r["messages"])
                    if r["task"] == "continuation":
                        prefix = q.split("\n\n", 1)[1]
                        assert prefix + " " + a == passage
                        assert 2 <= len(re.split(r"(?<=[.!?])\s+", prefix)) <= 3
                        assert 1 <= len(re.split(r"(?<=[.!?])\s+", a)) <= 2
                    else:
                        assert q.startswith(passage) and a in ss
                        if r["task"] == "prose_reading":
                            assert any(pat.search(a) for _, pat in DETAILS)
            offset += len(batch)
            if not lookup:
                break
        assert not lookup


def test_wiki_and_idiom_grounding(rows):
    raw = lit.vivid.load_source()
    pending = defaultdict(lambda: defaultdict(list))
    titles = set((lit.CURATION / "wiki_titles.txt").read_text("utf-8-sig").splitlines())
    used_records = defaultdict(set)
    for batch in rows.values():
        for r in batch:
            if r["source"] == "viet_wiki_clean":
                assert r["title"] in titles
                pending[r["shard"]][r["page_id"]].append(r)
            for i in r.get("records", []):
                used_records[i].add(r["split"])
                if r["task"] == "ca_dao":
                    verse = r["messages"][0]["content"].split("\n\n")[0]
                    assert check_luc_bat(verse).compliant
                    assert " ".join(verse.split()) in " ".join(raw[i-1]["Meaning"].split())
                else:
                    assert raw[i-1]["Idiom_Proverb"].strip().rstrip(".") in r["messages"][0]["content"]
    assert all(len(splits) == 1 for splits in used_records.values())
    for shard, lookup in pending.items():
        for batch in pq.ParquetFile(lit.wiki_dir() / shard).iter_batches(columns=["page_id", "text"], batch_size=512):
            for idx, pid in enumerate(batch.column(0).to_pylist()):
                for r in lookup.pop(pid, []):
                    article = batch.column(1)[idx].as_py()
                    assert len(article.strip()) >= 4000
                    assert lit.stable_bucket(f"wiki:{pid}:{r['title']}") >= 25
                    assert all(m["content"] in article for m in r["messages"][1::2])
        assert not lookup


def test_rebuild_identical(tmp_path):
    manifest = lit.build(tmp_path)
    for name, digest in manifest["sha256"].items():
        assert sha256((tmp_path / name).read_bytes()).hexdigest() == digest
    for name in [*manifest["sha256"], f"manifest_{lit.VERSION}.json"]:
        assert (tmp_path / name).read_bytes() == (lit.OUT / name).read_bytes()

