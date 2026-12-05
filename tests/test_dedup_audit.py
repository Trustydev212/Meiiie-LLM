from array import array
import json
import math
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer

from meiiie import dedup_audit as audit
from meiiie import kaggle_train_60m as trainer
from meiiie import pack_midtrain as pack
from meiiie.config import MeiiieConfig
from meiiie.pack_midtrain import clean_shard_title, collect_wiki_docs, exclude_eval_content


def test_audit_both_splits_and_all_benchmark_schemas(tmp_path):
    tok = Tokenizer.from_file(str(audit.TOKENIZER))
    phrase = "một hai ba bốn năm sáu bảy tám"
    other = "con mèo con chó con gà con vịt"
    shared = "MỘT, HAI BA BỐN NĂM SÁU BẢY TÁM."
    fixtures = [
        {"question": other, "choices": [phrase]},
        {"prompt": phrase},
        {"turns": ["một hai ba bốn", "năm sáu bảy tám", other]},
        {"prompt": "quá ngắn"},
        {"question": phrase, "choices": ["A.", other, "C.", "D."]},
    ]
    benchmarks = tmp_path / "benchmarks"
    benchmarks.mkdir()
    for name, row in zip(audit.BENCHMARKS, fixtures):
        (benchmarks / name).write_text(json.dumps({"id": "item", **row}), encoding="utf-8")
    prompts = tmp_path / "eval_prompts"
    prompts.mkdir()
    (prompts / "vn_eval_v1.jsonl").write_text(json.dumps({"id": "vn", "prompt": phrase}), encoding="utf-8")
    for split, docs in (
        ("train", [("tanvan", shared), ("tho", "một hai ba bốn"), ("tho", "năm sáu bảy tám")]),
        ("eval", [("kienthuc", shared), ("hoithoai", other)]),
    ):
        ids = [i for tag, text in docs for i in
               [tok.token_to_id(f"<|{tag}|>"), *tok.encode(text).ids, 3]]
        np.asarray(ids, dtype="<u2").tofile(tmp_path / f"midtrain_{split}.bin")
    report = audit.audit(tmp_path, benchmarks)
    assert report["train_eval_exact_overlap"] == 1
    assert report["train_eval_exact_packed_overlap"] == 0
    tr, ev = report["train"], report["eval"]
    assert (tr["documents"], ev["documents"]) == (3, 2)
    assert tr["domain_documents"]["<|tho|>"] == 2
    lengths = sorted(1 + len(tok.encode(s).ids) for s in (shared, "một hai ba bốn", "năm sáu bảy tám"))
    assert tr["token_length"] == dict(p50=lengths[1], p90=lengths[2], p99=lengths[2], max=lengths[2])
    assert tr["packed_tokens"] == sum(lengths) + 3
    vmlu, harness, multi, blind, vivid = audit.BENCHMARKS
    matches = tr["benchmarks"][vmlu]["complete_field_matches"]
    assert matches == [dict(row_id="item", field="choices[0]", first_doc_token_offset=0)]
    assert tr["benchmarks"][harness]["documents_with_hit"] == 1
    assert tr["benchmarks"][multi]["rows_with_hit"] == 0
    assert ev["benchmarks"][multi]["complete_field_matches"][0]["field"] == "turns[2]"
    assert report["benchmark_index"][blind]["eligible_rows"] == 0
    assert ev["benchmarks"][blind]["distinct_matching_8grams"] == 0
    assert tr["benchmarks"]["vn_eval_v1.jsonl"]["matched_row_ids"] == ["vn"]
    assert report["benchmark_index"]["IDENTITY_EVAL_PROMPTS"]["distinct_8grams"] > 0
    assert report["benchmark_index"][vivid]["fields_seen"] == {"question": 1, "choices": 4}
    assert tr["benchmarks"][vivid]["complete_field_matches"][0]["field"] == "question"
    assert ev["benchmarks"][vivid]["complete_field_matches"][0]["field"] == "choices[1]"


def test_midtrain_title_cleaning_preserves_prose():
    body = "Cả làng xôn xao khi biết tin. Một bạn đọc dẫn nguồn Eva.vn.\nA | B"
    for title in ("Bé trai sinh non giờ ra sao? | Phụ Nữ & Gia Đình", "Tiết lộ gây sốc về các nhà lãnh đạo",
                  "Dân mạng dậy sóng vì clip", "Tin mới | Eva.vn", "Ngỡ ngàng trước nhan sắc",
                  "Ai ấn tượng hơn? - Đọc tin tuc tại Kenh14.vn", "Phim viễn tưởng | phim.soha.vn"):
        assert clean_shard_title(title + "\n" + body) is None
    assert clean_shard_title("Một sự kiện\n(Kienthuc.net.vn) - Bản tin") is None
    for title in ("Chấn động não", "Cửu Long cạn dòng biển Đông dậy sóng (kỳ 18)", "Tiếng lá xôn xao trong thơ Việt",
                  "Dậy sóng Bạch Đằng", "Báo chí trích dẫn Eva.vn như thế nào?", "A | B"):
        assert clean_shard_title(title + "\n" + body) == title + "\n" + body
    assert clean_shard_title("Trận Bạch Đằng | Nghiên Cứu Lịch Sử\n" + body) == "Trận Bạch Đằng\n" + body


def test_wiki_stub_counts_and_clean_body_length(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    leads = ["X là một loài cá biển", "Y từng là một thị xã", "Z là một xã thuộc huyện",
             "Vật thể thuộc vành đai chính", "Đây là một tiểu hành tinh", "Tên thiên thể"]
    titles = ["X", "Y", "Z", "A", "B", "(12345) C", "Ngắn", "Sân vận động", "Đủ"]
    bodies = [(s + ". ").ljust(2000, "a") for s in leads] + [
        "b" * 1999 + "   ", "Tên sân (, ) là " + "b" * 2000, "Bộ Nội vụ () còn gọi là " + "c" * 2000]
    pq.write_table(pa.table(dict(page_id=list(range(9)), title=titles, text=bodies, n_links=[5] * 9)),
                   tmp_path / "wiki.parquet")
    tok = Tokenizer.from_file(str(audit.TOKENIZER))
    index = audit.BenchmarkIndex(audit.ASSETS / "benchmarks")
    tr, ev, _, _, stats = collect_wiki_docs(tok, tmp_path, 10000, 10000, index)
    assert stats["wiki_stub_dropped"] == 6
    assert stats["wiki_short_dropped"] == 1
    assert stats["wiki_malformed_lead_dropped"] == 1
    assert len(tr + ev) == 1
    assert tok.decode((tr + ev)[0][1:-1].tolist()) == "Đủ\n\n" + bodies[-1].replace(" ()", "")


def test_shard_publication_metadata_and_prose():
    title = "Anh ở đây, vốn dĩ vẫn ở đây!"
    body = "Em thích anh. Thật đấy.\nBảy bảy bốn chín ngày, cô đi theo anh, chỉ để nói câu ấy."
    forum = f"{title} | Diễn Đàn Sinh Viên SPKT.NET\n{title}\nThảo luận trong 'TRUYỆN' bắt đầu bởi atula, 2011.\n{body}"
    assert pack.clean_shard_publication(clean_shard_title(forum)) == title + "\n" + body
    refrain = "Ngày xưa\nNgày xưa\n" + body
    assert pack.clean_shard_publication(refrain) == refrain
    date = "Saturday, 18 June 2011 00:08\n"
    assert pack.clean_shard_publication(date + title + "\n" + body) == title + "\n" + body
    assert pack.clean_shard_publication(date + "Hội thảo\nBài viết bị ngắt…\nTin khác") is None
    digest = "Đoan Trang\n" + ("27/03/2018 14:19\n(GDVN) - Một tin ngắn.\n" * 3)
    assert pack.clean_shard_publication(digest) is None
    chapter = "Truyện dài chương 12\nChương 12 (Cập nhật lúc: 08:35)\n"
    assert pack.clean_shard_publication(chapter + body) == chapter + body
    assert pack.clean_shard_publication(chapter + "Nét mặt ôn nhu, khóe môi khẽ cong.") is None
    assert pack.clean_shard_publication("Quyển 2 Chương 56\nQ.2 - Chương 56\nEditor: Lan\n" + body) is None
    assert pack.clean_shard_publication("Các chương trình MSc\nSo sánh 10 Các Chương trình MSc\n" + body) is None
    article = f"{title} - VnExpress Gia đình\nThứ hai, 14/12/2015 | 14:00 GMT+7\n{title}\n{body}"
    assert pack.clean_shard_publication(article) == title + "\n" + body


def test_shard_worker_filters_eval_and_scores_clean_titles(tmp_path, monkeypatch):
    import hashlib
    import pyarrow as pa
    import pyarrow.parquet as pq
    from meiiie.data_clean import stable_split

    body = ("Sương chưa tan hết trên mặt sông. Bà tôi đặt cái rổ tre xuống cạnh bậc cửa, "
            "rồi lặng lẽ nhìn sang bờ bên kia. Mãi sau này, khi đã rời quê đi học ở một thành phố khác, "
            "tôi mới hiểu vì sao buổi sáng hôm ấy vẫn trở về trong trí nhớ mỗi lần nghe tiếng mái chèo.")
    rows = []
    for split in ("train", "eval"):
        for quality in ("Giữ", "Loại"):
            for i in range(100000):
                raw = f"{quality} bài {i} | Nghiên Cứu Lịch Sử\n{body}"
                if stable_split(hashlib.sha256(raw.encode()).hexdigest()) == split:
                    rows.append(raw)
                    break
    rows.append("Đăng ký ngay\nDân mạng dậy sóng vì clip\n" + body)
    rows.append("Chính Lý – Wikipedia tiếng Việt\n" + body)
    assert len(rows) == 6
    path = tmp_path / "shard.parquet"
    pq.write_table(pa.table(dict(text=rows, domain=["Books_and_Literature"] * len(rows))), path)

    def scores(texts):
        assert all(" | " not in t for t in texts)
        return [SimpleNamespace(final_score=0.75 if t.startswith("Giữ") else 0.749) for t in texts]

    monkeypatch.setattr(pack.VietnameseQualityScorer, "load", lambda _: SimpleNamespace(score_batch=scores))
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    result = pack._worker_pack_unused_shard((str(path), 20000, 20000, 0.75, 2000))
    assert result["low_q"] == 2
    assert result["tabloid_drop"] == 1
    assert result["mirror_drop"] == 1
    assert len(result["train_docs"]) == len(result["eval_docs"]) == 1


def test_packer_continues_to_unused_shards_after_paragraph_exclusions(tmp_path, monkeypatch):
    tok = Tokenizer.from_file(str(audit.TOKENIZER))
    tag = tok.token_to_id("<|kienthuc|>")

    def encoded(text):
        return array("H", [tag, *tok.encode(text).ids, 3])

    shared = "mây trắng " * 20
    heldout = encoded("Eval\n" + shared)
    collision = encoded("Train\n" + shared)
    good = encoded("Văn học Việt Nam\n" + "Trên cánh đồng lúa buổi sớm, cò bay thẳng cánh. " * 10)
    monkeypatch.setattr(sys, "argv", ["pack", "--output-dir", str(tmp_path),
                                      "--total-tokens", str(len(collision)), "--eval-tokens", "10"])
    monkeypatch.setattr(pack, "load_unused_shard_paths", lambda: (list(range(9)), list(range(9))))
    monkeypatch.setattr(pack, "collect_wiki_docs", lambda *a, **kw: (
        [], [heldout], set(), {"heldout"}, {"wiki_train_tokens": 0, "wiki_eval_tokens": len(heldout)}))
    monkeypatch.setattr(pack, "collect_viquad_qa_docs", lambda *a, **kw: (
        [], set(), {"qa_train_tokens": 0}))
    batches = []

    def collect(paths, *args, **kwargs):
        doc = good if batches else collision
        batches.append(paths)
        return [doc], [], {str(paths)}, set(), dict(shards_read=len(paths), shard_train_tokens=len(doc),
                                                   shard_eval_tokens=0)

    monkeypatch.setattr(pack, "collect_unused_shard_docs", collect)
    pack.main()
    assert [len(b) for b in batches] == [6, 3]
    assert set(batches[0]).isdisjoint(batches[1])
    assert (tmp_path / "midtrain_train.bin").read_bytes() == good.tobytes()
    assert (tmp_path / "midtrain_eval.bin").read_bytes() == heldout.tobytes()


def test_full_document_partial_benchmark_phrase():
    index = audit.BenchmarkIndex(audit.ASSETS / "benchmarks")
    for suite in index.coverage:
        gram = next(g for g, refs in index.owners.items() if any(r[0] == suite for r in refs))
        assert index.overlaps("mây " * 110 + ", ".join(gram).upper())
    assert not index.overlaps("mây trắng trôi")


def test_paragraph_filter_uses_decoded_body_and_inclusive_threshold(tmp_path):
    tok = Tokenizer.from_file(str(audit.TOKENIZER))

    def pack(tag, text):
        return array("H", [tok.token_to_id(tag), *tok.encode(text).ids, 3])

    paragraph = "t" * 118 + " ế"
    short = paragraph[:-1].strip() + "ế"
    eval_doc = pack("<|tanvan|>", "đầu\n" + paragraph + "\n" + short)
    copy = pack("<|kienthuc|>", "khác\n" + "T" * 118 + "    E\u0302\u0301")
    safe = pack("<|kienthuc|>", "khác\n" + short)
    stats = {}
    assert exclude_eval_content(tok, [eval_doc], [("wiki", [copy, safe], stats)], 10000) == [safe]
    assert stats["wiki_eval_content_dropped"] == 1
    for split, docs in (("train", [copy, copy, safe]), ("eval", [eval_doc])):
        with (tmp_path / f"midtrain_{split}.bin").open("wb") as stream:
            for doc in docs:
                doc.tofile(stream)
    assert audit.audit(tmp_path)["train_eval_paragraph_overlap"] == dict(
        distinct=1, train_occurrences=2, eval_occurrences=1)


def test_documents_spanning_chunks_and_malformed_input(tmp_path):
    path = tmp_path / "packed.bin"
    np.array([9, 10, 11, 3, 3, 9, 3], dtype="<u2").tofile(path)
    assert [(off, ids.tolist()) for off, ids in audit.documents(path, 12, chunk_size=2)] == [
        (0, [9, 10, 11]), (4, []), (5, [9]),
    ]
    for raw, message in [(b"\x09", "uint16"), (b"\x09\0", "final EOS"), (b"\xff\0", "vocabulary")]:
        path.write_bytes(raw)
        with pytest.raises(ValueError, match=message):
            list(audit.documents(path, 12))


@pytest.mark.parametrize("enable", [False, True])
def test_trainer_masks_only_the_target_after_eos(tmp_path, monkeypatch, enable):
    # Exercise the CLI, real overlapping memmap views and the model's masked CE backward.
    path = tmp_path / "train.bin"
    np.array([10, 5, 20, 21, 5], dtype="<u2").tofile(path)
    args = ["trainer", "--train-bin", str(path), "--output-dir", str(tmp_path), "--seq-len", "4",
            "--micro-batch", "1", "--grad-accum", "1", "--max-steps", "1"]
    monkeypatch.setattr(sys, "argv", args + (["--mask-eos-targets"] if enable else []))
    monkeypatch.setattr(trainer, "setup_distributed", lambda: (0, 1, 0, torch.device("cpu")))
    cfg = MeiiieConfig(vocab_size=32, d_model=16, n_layers=2, n_heads=2, n_kv_heads=1,
                       ffn_hidden=32, max_seq_len=4, eos_token_id=5, engram_buckets=32)
    model = trainer.MeiiieV2(cfg)
    seen = []

    def capture(module, args, kwargs):
        x, y = args
        seen.append((x.tolist(), y.tolist(), kwargs["ignore_index_present"]))

    model.register_forward_pre_hook(capture, with_kwargs=True)
    monkeypatch.setattr(trainer, "get_preset", lambda *args, **kwargs: cfg)
    monkeypatch.setattr(trainer, "MeiiieV2", lambda config: model)
    trainer.main()
    assert seen == [([[10, 5, 20, 21]], [[5, -100 if enable else 20, 21, 5]], enable)]
    metrics = json.loads((tmp_path / "train_metrics.jsonl").read_text())
    assert metrics["skip"] == 0 and math.isfinite(metrics["ce"])
