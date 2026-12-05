import hashlib
import sqlite3
import zipfile

import pytest

from meiiie import pack_midtrain_1b as stage


def test_wordpress_and_chapter_regressions():
    text = ('Đọc lại "Bây Giờ Tháng Mấy"… | Hoàng Hải Thuỷ\nĐọc lại "Bây Giờ Tháng Mấy"…\n'
            'Posted on October 31, 2007 by hoanghaithuy Lúc "Mắt Em đẹp trời sao…" là lúc anh nhìn thấy Tình Yêu.')
    assert stage.prose_edges(text) == ('Đọc lại "Bây Giờ Tháng Mấy"…\n'
                                       'Lúc "Mắt Em đẹp trời sao…" là lúc anh nhìn thấy Tình Yêu.')
    assert stage.prose_edges("Chương 21: Hủy Hôn - Tên truyện\nChương 21: Hủy Hôn\nLời kể.") == (
        "Chương 21: Hủy Hôn\nLời kể.")
    assert stage.prose_edges("Chương 1\nChương 1\nLời kể.") == "Chương 1\nLời kể."


@pytest.mark.parametrize("meta", ["Đăng bởi Nguyễn An", "Posted by admin", "Chuyên mục: Văn học",
                                  "Lượt xem: 9.032", "Cập nhật lúc 13:05 02/12/2026"])
def test_only_boundary_metadata(meta):
    body = f"Người viết dẫn lại dòng chữ trên trang.\n{meta}\nCô gấp cuốn sổ."
    assert stage.prose_edges(f"{meta}\n{body}\n{meta}") == body


def test_stacked_metadata_and_ordinary_sentences():
    heading = "Trở lại bến sông"
    labels = "Đăng bởi An\nChuyên mục: Tản văn\nLượt xem: 103\nCập nhật lúc 10:25"
    sentence = "Đăng bởi ai cũng được là lời dặn của người biên tập."
    assert stage.prose_edges(f"{heading}\n{labels}\n{sentence}") == f"{heading}\n\n{sentence}"


def test_wiki_rules_apply_on_body_length_before_shortness():
    species = "Đây là một loài cá biển."
    assert stage.wiki_reason("Loài cá", species.ljust(2999, "x")) == "wiki_stub"
    assert stage.wiki_reason("Loài cá", species.ljust(3000, "x")) is None
    for title, lead in [("(48538) 1993 RF15", "Khám phá"), ("Thiên thể", "Đây là một tiểu hành tinh."),
                        ("Xã cũ", "An Khê từng là một xã thuộc huyện.")]:
        assert stage.wiki_reason(title, lead.ljust(6900, "x")) == "wiki_stub"
    assert stage.wiki_reason("Lịch sử", "x" * 1999) == "wiki_short"
    assert stage.wiki_reason("Lịch sử", "x" * 2000, 5) is None


def test_exact_whole_document_tail_and_caps():
    assert sum(dict(enumerate([8, 6, 5, 4]))[i] for i in stage.fit(enumerate([8, 6, 5, 4]), 11)) == 11
    with pytest.raises(ValueError, match="whole documents"):
        list(stage.fit(enumerate([8, 6]), 3))
    cap = stage.allocate(100_000, {g: 100_000 if g != "Wiki" else 1_000 for g in stage.CAPS})
    assert sum(cap.values()) == 100_000
    assert cap["Wiki"] == 1000 and cap["News"] <= 6000
    with pytest.raises(ValueError, match="capacity"):
        stage.allocate(100_000, {"News": 100_000})


def test_global_dedup_per_threshold_eval_priority(tmp_path):
    # A lower-quality eval paragraph reserves the train document only at 0.75.
    long = stage.paragraph_keys("văn chương " * 24)
    records = []
    for file, rows in [
        ("early", [("train", .99, b"a", long), ("train", .76, b"b", b"")]),
        ("late", [("eval", .77, b"e", long), ("train", .99, b"b", b"")]),
    ]:
        with sqlite3.connect(tmp_path / f"{file}.sqlite") as conn:
            conn.execute("create table candidates(domain,grp,split,q,n,key,packed,paras)")
            conn.executemany("insert into candidates values ('Books','Books',?,?,10,?,?,?)",
                             [(s, q, k, k, p) for s, q, k, p in rows])
        records.append(dict(file=file+".parquet", rows=len(rows), cases={},
                            drops={str(c): {"quality": sum(q < c for _, q, _, _ in rows)} for c in stage.CUTS}))
    with sqlite3.connect(":memory:") as db:
        db.execute("create table veto(file,rownum,reason)")
        for table in ("past", "old_doc", "old_para"):
            db.execute(f"create table {table}(key blob primary key)")
        low = stage.inventory(db, tmp_path, records, .75)
        assert low["dedup_detail"] == {"eval_paragraph": 1, "duplicate_doc": 1}
        high = stage.inventory(db, tmp_path, records, .78)
        assert high["dedup_detail"] == {}
        assert high["domain"] == [dict(name="Books", split="train", docs=2, tokens=20)]


@pytest.mark.parametrize(("text","why"), [
    ("Môn tiếng Việt - VietnamPlus Rao vặt\nTuyển giáo viên.", "classified"),
    ("Đại học\n100% học viên theo khóa học đều đạt kết quả như mong muốn.", "course_promotion"),
    ("Chương 751 Mưa tên đầy trời!\n" + "Họ vẫn đang đợi. " * 200 + "cường giả Lôi Kiếp.", "cn_webnovel"),
    ("[Thùy Chủ Trầm Phù] Đệ Tam Thập Bát Chương | CoDason", "cn_webnovel"),
    ("Tên truyện\nTài Khoản: 10 XU - ID: 4666\nGửi Tin Nhắn Đến tác giả", "forum_template"),
    ("Chương 12\nCảnh giới của người cầm bút. Có một tin rao vặt trên báo.", None),
    ("Tên truyện (594 chương) - Sắc Hiệp Viện\nMở đầu", "adult_serial"),
    ("Giáo trình giải phẫu\nCấu tạo dương vật và chức năng sinh lý.", None),
    ("CHUYÊN ĐỀ - Tài liệu\n6 75 0 Một bài nữa...\nTừ khóa: học tập", "document_listing"),
    ("Loạt manga nổi tiếng\nKhi nào Dòng sông Chap 111 sẽ phát hành?", "release_listing"),
])
def test_readback_driven_filters(text, why):
    assert stage.full_text_veto(text) == why


@pytest.mark.parametrize(("text","why"), [
    ("Chương 39 - Kiều Thê Như Vân\nChương 39 Đấu thơ\nCâu chuyện.", "serial_layout"),
    ("[Chương 6_Quyển 1] Tên truyện\nEditor: Minh\nBeta: An", "serial_layout"),
    ("Tên truyện | Chương 9\nChương trước Chương sau Chương 9", "serial_layout"),
    ("Bài bình luận\nLời kết.\nFiled under: Nghệ thuật | « Bài trước »", "publication_navigation"),
    ("Chương 1\nChương 1\nCơn gió làm những tàu lá khẽ chạm vào nhau.", None),
    ("Chương 2: Qua bến phà\nBà gánh cá lên chợ.", None),
    ("Nhà văn Mạc Ngôn giành Nobel Văn chương 2012\nLịch sử văn học.", None),
])
def test_literature_publishing_formats(text, why):
    assert stage.full_text_veto(text, "Books_and_Literature") == why


def test_zip_including_overhead_and_reassembly(tmp_path):
    path = tmp_path / "midtrain_train.bin"
    payload = bytes(range(256)) * 12
    path.write_bytes(payload)
    parts = stage.split_zips(tmp_path, limit=800)[path.name]
    restored = bytearray()
    assert len(parts) > 1
    for part in parts:
        archive = tmp_path / part["zip"]
        assert archive.stat().st_size <= 800
        assert hashlib.sha256(archive.read_bytes()).hexdigest() == part["sha256"]
        with zipfile.ZipFile(archive) as z:
            restored.extend(z.read(part["member"]))
    assert restored == payload


def test_pack_all_eval_keeps_real_bpe_and_whole_documents(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(stage.pilot.TOKENIZER_32K))
    rows = [dict(title=f"Đọc sách {i}", text=("Người đọc tìm lại nhịp điệu của câu văn. " * 60) + str(i),
                 page_id=i, n_links=8) for i in range(4)]
    source = tmp_path / "wiki.parquet"
    pq.write_table(pa.Table.from_pylist(rows), source, row_group_size=2)
    monkeypatch.setattr(stage, "sources", lambda: [(source, True)])
    monkeypatch.setattr(stage.pilot, "stable_bucket", lambda key: 0 if key.startswith("wiki:3:") else 100)
    monkeypatch.setattr(stage, "CAPS", {"Wiki": 100})
    monkeypatch.setattr(stage, "WEIGHTS", {"Wiki": 100})
    bodies = {}
    with sqlite3.connect(":memory:") as db:
        db.execute("create table eligible(key blob primary key,file,rownum,grp,domain,split,n)")
        for i in (1, 3):
            text, domain, split = stage.prepare(rows[i], True)
            bodies[split] = text
            size = len(tok.encode(text).ids)+2
            db.execute("insert into eligible values (?,0,?,?,?,?,?)",
                       (stage.body_key(text), i, "Wiki", domain, split, size))
        target = len(tok.encode(bodies["train"]).ids)+2
        report = stage.pack(db, tok, tmp_path, target, 0)
    for split, body in bodies.items():
        path = tmp_path / f"midtrain_{split}.bin"
        [(offset, ids)] = stage.documents(path, tok.get_vocab_size())
        assert offset == 0 and ids[0] == tok.token_to_id("<|kienthuc|>")
        assert tok.decode(ids[1:].tolist(), skip_special_tokens=False) == body
        assert report["outputs"][path.name]["tokens"] == len(ids)+1


def test_protects_raw_data_even_with_parent_traversal():
    with pytest.raises(ValueError, match="Read-only"):
        stage.safe_output(stage.ROOT / "runs/../data/forbidden")


def test_eval_plan_allows_next_threshold_to_replace_its_ledger():
    with sqlite3.connect(":memory:") as db:
        db.execute("create table eligible(key integer primary key,n integer,split text)")
        db.executemany("insert into eligible values (?,5,'eval')", [(i,) for i in range(20)])
        assert stage.plan_eval(db, 10) == {"docs": 2, "tokens": 10}
        assert stage.plan_eval(db, 0) == {"docs": 20, "tokens": 100}
        assert "shortfall" in stage.plan_eval(db, 101)
        db.execute("drop table eligible")


def test_quarantine_collapsed_wiki_tables_and_bibliography_dominated_articles():
    assert stage.wiki_layout_veto("Giải thưởng\n+NămGiải thưởngHạng mục2010Giải A2013Giải B2019Giải C") == "wiki_flat_table"
    assert stage.wiki_layout_veto('Tiểu sử\nDanh mục tác phẩm\n' + '"A History." University Press, 1990.\n' * 6) == "wiki_bibliography"
    assert stage.wiki_layout_veto('Giới thiệu tác giả. ' * 120 + '\nDanh mục tác phẩm\n"Chuyện cũ."') is None
    assert stage.wiki_layout_veto('Năm 2010, 2013 và 2019, chị đều nhận giải thưởng.') is None


def test_wiki_layout_pass_skips_empty_candidate_batch(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = tmp_path / "sparse.parquet"
    table = "+NămGiải thưởngHạng mục2010Giải A2013Giải B2019Giải C"
    pq.write_table(pa.table({"text": ["Tham khảo"] * 512 + [table]}), path)
    with sqlite3.connect(path.with_suffix(".sqlite")) as source:
        source.execute("create table candidates(rowid integer primary key)")
        source.execute("insert into candidates values (512)")
    monkeypatch.setattr(stage, "sources", lambda: [(path, True)])
    with sqlite3.connect(":memory:") as db:
        stage.index_vetoes(db, tmp_path, [{"file": path.name}])
        assert db.execute("select * from veto").fetchall() == [(0, 512, "wiki_flat_table")]


def test_scan_rejects_late_positive_controls_from_each_frozen_suite(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    from types import SimpleNamespace

    tok = Tokenizer.from_file(str(stage.pilot.TOKENIZER_32K))
    index = stage.BenchmarkIndex(stage.pilot.ASSETS / "benchmarks")
    stage.verify_frozen(index)
    monkeypatch.setattr(stage, "TOK", tok, raising=False)
    monkeypatch.setattr(stage, "BENCH", index, raising=False)
    monkeypatch.setattr(stage, "SCORER", SimpleNamespace(
        score_batch=lambda batch: [SimpleNamespace(final_score=.9) for _ in batch]), raising=False)
    clean = "Mùi hoa bưởi thoảng sau hàng giậu bên triền đồi. " * 70
    assert not index.overlaps(clean)
    rows = [dict(page_id=0, title="Vườn xưa", n_links=10, text=clean)]
    for suite in index.coverage:
        phrase = next(v for (name, _, field), v in index.fields.items() if name == suite
                      and ("vivid" not in name or field.startswith("choices")))
        rows.append(dict(page_id=len(rows), title="Chuyện làng", n_links=10, text=clean+"\n"+phrase))
    path = tmp_path / "controls.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    result = stage.scan((path, True, tmp_path, 0, "fixture"))
    assert result["rows"] == 8 and result["candidates"] == 1
    assert all(result["drops"][str(c)]["benchmark_8gram"] == 7 for c in stage.CUTS)
