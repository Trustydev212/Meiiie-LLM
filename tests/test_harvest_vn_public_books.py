import bz2
from collections import Counter, defaultdict
from itertools import islice
import json
from xml.sax.saxutils import escape

import pytest
from tokenizers import Tokenizer

from meiiie import harvest_vn_public_books as books


@pytest.fixture(scope="module")
def tokenizer():
    return Tokenizer.from_file(str(books.TOKENIZER))


def test_nested_markup_paragraphs_and_initial():
    raw = """{{đầu đề|tựa đề={{nhãn|{{con|x}}}}}}
{| class="wikitable"
| {{ô|mục lục}} || [[Hình:bìa.jpg|nhỏ|[[mục khác]]]]
|}
{{văn|{{drop cap|B}}ên [[lối đi|bờ giếng]], cô nghe lá rụng.<ref name="ghi">chữ và {{lời chú}}</ref>

— Mẹ có nghe thấy tiếng chuông ở ngoài sân không?
}}
[[Thể loại:Tản văn]]"""
    assert list(books.units(raw, 65)) == [
        "Bên bờ giếng, cô nghe lá rụng.\n\n— Mẹ có nghe thấy tiếng chuông ở ngoài sân không?"
    ]


@pytest.mark.parametrize("raw", [
    "* [[/Chương I|Chuyện kể về những người đi xa]]\n" * 45,
    "Cette histoire parle de deux personnes qui habitent dans une petite maison. " * 20,
    "山川異域風月同天" * 200,
    "Nắng chiếu trên  trải rộng của làng quê. " * 30,
    "Trên cánh đồng {{từ bị mất|tên người}} chậm rãi đi qua. " * 25,
    "<math>x_1 = a + b</math>\n" * 80,
    "{{đầu đề|tên sách còn dang dở\n" + "Chiều xuống ngoài bến sông. " * 40,
])
def test_no_stub_foreign_or_ocr(raw):
    assert list(books.units(raw, 500)) == []


def test_quote_attribution_is_local():
    raw = """==Trích dẫn==
===Tiếng Việt===
*'''1936''', [[w:Phan Bội Châu|Phan Bội Châu]], [[s:Năm mới 1936|''Năm mới 1936'']]
*:Năm cũ không ra sao!<br>Năm mới sẽ thế nào?<br>Trái đất quay hoài không biết mệt,
*::Tiếng Anh tương đương đi kèm: This line is not part of the quotation.
===Thiếu nguồn===
*'''1936''', Phan Bội Châu, [[s:Năm mới 1936|Năm mới 1936]]
*:Câu này không được đưa vào tập văn bản cuối cùng."""
    assert list(books.quotes(raw)) == [
        "Phan Bội Châu, Năm mới 1936\nNăm cũ không ra sao!\nNăm mới sẽ thế nào?\nTrái đất quay hoài không biết mệt,"
    ]


def test_drop_counts_exclude_end_of_page_flush():
    discarded = Counter()
    raw = "Mẹ đi ngang qua bến nước trước nhà.\n\nMẹ gọi  đang đứng trên bờ."
    assert list(books.units(raw, 20, discarded)) == ["Mẹ đi ngang qua bến nước trước nhà."]
    assert discarded == {"ocr_spacing": 1}


def test_distinct_overlap_gates(tokenizer):
    sc = books.Screen(tokenizer)
    sc.add("Mưa bay qua mái nhà xưa bên bến sông.")
    assert sc.reason("Mưa bay qua mái nhà xưa bên bến sông!") == "exact"
    assert sc.reason("MƯA bay qua mái nhà xưa bên bến chợ") == "word8"
    sc.add("lấm tấm mưa", vivid=True)
    assert sc.reason("Đôi vai lấm tấm mưa bụi.") == "vivid_word3"
    ids = tokenizer.encode("Nhành lan đong đưa theo gió ngay trước thềm.").ids
    sc.add("Một bản chép.", ids)
    assert sc.reason("Nhành lan đong đưa theo gió ngay trước thềm.") == "token8"


def test_stream_repeatable_mainspace_only(tmp_path):
    body = "Bên bờ sông, một người ngồi chờ con nước lên."
    def page(ns, redirect, i):
        return (f"<page><title>Chuyện ven sông</title><ns>{ns}</ns><id>{i}</id>{redirect}"
                f"<revision><id>{100+i}</id><text>{escape(body)}</text></revision></page>")
    path = tmp_path/"test.xml.bz2"
    path.write_bytes(bz2.compress(('<mediawiki xmlns="urn:test">' + page(0,"",1) +
                                   page(0,"<redirect/>",2) + page(2,"",3) + "</mediawiki>").encode()))
    for _ in range(2):
        stats = Counter()
        assert list(books.pages(path, stats)) == [books.Page("Chuyện ven sông","1","101",body)]
        assert stats == {"xml_pages":3,"non_mainspace":1,"redirect":1}


def test_deterministic_end_to_end_rebuild(tmp_path, monkeypatch, tokenizer):
    source = "viwikisource"
    inputs = tmp_path/"books"
    (inputs/"raw").mkdir(parents=True)
    (tmp_path/"astra_curriculum").mkdir()
    monkeypatch.setattr(books,"BOOKS",inputs)
    monkeypatch.setattr(books,"ASSETS",tmp_path)
    monkeypatch.setattr(books,"SOURCES",{source:("20261202",150)})
    name = source+"-20261202-pages-articles.xml.bz2"
    texts = [
        ("Thạch Lam","Đường ven đê","Buổi sớm, chị đi bộ ra bờ đê nhìn mặt nước. Một chiếc thuyền gỗ đang rời bến. Cậu em đứng trên mui, tay vẫy chiếc khăn màu đỏ cho đến khi con thuyền khuất sau rặng tre."),
        ("Khái Hưng","Phiên chợ quê","Trưa nay chợ vắng, bà cụ bán chè kê cái ghế ra dưới bóng cây. Bà mời cô bé gánh rau ngồi nghỉ, rót một bát nước chè tươi rồi lấy chiếc quạt nan quạt cho đứa cháu nhỏ."),
    ]
    data, readings = [], []
    for i,(author,title,excerpt) in enumerate(texts):
        raw = "{{đầu đề\n|tác giả = "+author+"\n}}\n"+excerpt
        data.append(f"<page><title>{title}</title><ns>0</ns><id>{i}</id><revision><id>{100+i}</id>"
                    f"<text>{escape(raw)}</text></revision></page>")
        q,a = [("Cậu em vẫy vật gì?","Một chiếc khăn đỏ."),("Bà cụ rót gì mời khách?","Một bát nước chè tươi.")][i]
        k = books.digest(f"{name}|{i}|{excerpt}")[:16]
        readings.append("\t".join((str(i),k,excerpt,q,a)))
    path = inputs/"raw"/name
    path.write_bytes(bz2.compress(('<mediawiki xmlns="urn:test">'+"".join(data)+"</mediawiki>").encode()))
    monkeypatch.setattr(books,"DUMP_SHA",{source:books.file_sha256(path)})
    authored = tmp_path/"readings.tsv"
    authored.write_text("\n".join(readings),encoding="utf8")
    monkeypatch.setattr(books,"READINGS",authored)
    snapshots = []
    for run in ("first","second"):
        stage = tmp_path/run
        stage.mkdir()
        sc = books.Screen(tokenizer)
        summary = books.harvest(stage,sc)
        batch,hold,works,authors = books.make_pack(stage,sc,authored,{"eval":{source:1},"train":{source:1}})
        books.finish(stage,summary,sc,batch,hold,works,authors)
        snapshots.append({p.name:p.read_bytes() for directory in (inputs,tmp_path/"astra_curriculum")
                          for p in directory.iterdir() if p.is_file()})
    assert len(snapshots[0]) == 5
    assert snapshots[0] == snapshots[1]


def test_published_pack_replays_against_revisions(tokenizer):
    pack = books.ASSETS/"astra_curriculum"
    todo = defaultdict(list)
    dimensions = {}
    for split, targets in books.QUOTAS.items():
        path = pack/(("" if split=="train" else "eval_")+books.VERSION+".jsonl")
        batch = list(books.rows(path))
        assert Counter(r["dump_source"].split("-")[0] for r in batch) == targets
        dimensions[split] = ({r["work"] for r in batch}, {r["author"] for r in batch if r["author"]})
        assert len({r["excerpt"] for r in batch}) == len(batch)
        for r in batch:
            e = r["excerpt"]
            assert 150 <= len(e) <= 900
            assert r["messages"][0]["content"] == e+"\n\n"+r["question"]
            encoded = books.encode_multiturn_sft(tokenizer,r["messages"],max_len=768)
            assert r["tokens"] == len(encoded[0]) <= 768 and encoded[0][-1] == tokenizer.token_to_id("<eos>")
            todo[r["dump_source"],r["page_id"]].append(r)
    for a,b in zip(dimensions["train"],dimensions["eval"]):
        assert a.isdisjoint(b)
    for src,(date,minimum) in list(books.SOURCES.items())[:2]:
        path = books.BOOKS/"raw"/f"{src}-{date}-pages-articles.xml.bz2"
        for p in books.pages(path,Counter()):
            wanted = todo.pop((path.name,p.page_id), [])
            if not wanted:
                continue
            extracted = list(books.units(p.raw,minimum))
            for r in wanted:
                passage = extracted[r["unit"]]
                assert (p.rev_id,p.title) == (r["rev_id"],r["title"])
                assert books.digest(passage) == r["document_sha256"]
                start = r["excerpt_start"]
                assert passage[start:start+len(r["excerpt"])] == r["excerpt"]
    assert not todo


def test_real_references_and_published_text(tokenizer):
    screen = books.references(tokenizer)
    first, second = (arr.tolist() for _, arr in islice(
        books.documents(books.MIDTRAIN, tokenizer.get_vocab_size()), 2))
    boundary = first[-7:] + [tokenizer.token_to_id("<eos>")] + second[:7]
    assert set(map(hash, books.grams(boundary))) <= screen.t8
    inv = screen.inventory
    assert sum(inv[k]["prompts"] for k in (*books.FROZEN,"IDENTITY_EVAL_PROMPTS")) == 1158
    assert inv["benchmarks/vivid_idioms_eval_v1.jsonl"]["choices"] == 800
    assert inv["benchmarks/vmlu_valid.jsonl"]["choices"] == 2949
    vivid = set()
    for r in books.rows(books.ASSETS/"benchmarks/vivid_idioms_eval_v1.jsonl"):
        for field in (r["question"],*r["choices"]):
            w = books.words(field)
            vivid.update(tuple(w[i:i+3]) for i in range(len(w)-2))
    def independently_clean(text):
        w = books.words(text)
        return all(tuple(w[i:i+3]) not in vivid for i in range(len(w)-2))

    pack = books.ASSETS/"astra_curriculum"
    holdout = books.Screen(tokenizer)
    for split in ("eval_", ""):
        for r in books.rows(pack/(split+books.VERSION+".jsonl")):
            packed = books.encode_multiturn_sft(tokenizer,r["messages"],max_len=768)[0]
            assert screen.t8.isdisjoint(map(hash,books.grams(packed)))
            if split:
                holdout.t8.update(map(hash,books.grams(packed)))
            else:
                assert holdout.t8.isdisjoint(map(hash,books.grams(packed)))
            turns = [m["content"] for m in r["messages"]]
            for s in (r["excerpt"],r["question"],*turns," ".join(turns)):
                assert screen.reason(s) is None and independently_clean(s)
                if split:
                    holdout.add(s)
                else:
                    assert holdout.reason(s) is None
    manifest = json.loads((books.BOOKS/"manifest_public_books_v1.json").read_bytes())
    for src in books.SOURCES:
        path = books.BOOKS/books.corpus_name(src)
        info = manifest["sources"][src]
        assert books.file_sha256(path) == info["output_sha256"]
        docs = tokens = 0
        for r in books.rows(path):
            ids = tokenizer.encode(r["text"],add_special_tokens=False).ids
            assert len(r["text"]) >= books.SOURCES[src][1] and independently_clean(r["text"])
            assert screen.reason(r["text"],ids) is None and holdout.reason(r["text"],ids) is None
            assert r["tokens"] == len(ids)
            docs += 1
            tokens += len(ids)
        assert (docs,tokens) == (info["counts"]["train_documents"],info["counts"]["train_tokens"])
