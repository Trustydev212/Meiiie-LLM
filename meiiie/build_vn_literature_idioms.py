"""Build GD3 from reviewed prose passages, Vietnamese classics and pinned VIVID records (CPU only)."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unicodedata

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from meiiie import build_vivid_bench as vivid
from meiiie.curriculum_references import pre_v63
from meiiie.build_multitask_rlvr import VIQUAD, VIQUAD_SPLITS
from meiiie.build_sft_v6 import ASSETS, ASTRA_COUNTS, TOKENIZER, FROZEN, IDENTITY_EVAL_PROMPTS, read_rows
from meiiie.build_wiki_fact_qa import CACHE, OUT, NOISE, clean_lead, words_key
from meiiie.chat_format import encode_multiturn_sft
from meiiie.eval_vn import vietnamese_ai_slop_hits
from meiiie.pack_midtrain import stable_bucket, load_unused_shard_paths, QUALITY_FILTER_PATH
from meiiie.quality_filter import VietnameseQualityScorer
from meiiie.literary_passages import iter_candidates
from meiiie.prosody import check_luc_bat

VERSION = "vn_literature_idioms_v1"
CURATION = ASSETS / "literature_sources"
ROOT = ASSETS.parent
BINARY = ROOT / "runs/midtrain_pilot_v1/midtrain_eval.bin"
FOLD = vivid._key


def grams(key, size):
    parts = key.split()
    return (" ".join(parts[i:i + size]) for i in range(len(parts) - size + 1))


def dialogue(task, family, *turns, **source):
    return dict(task=task, family_id=family, split=split_for(family),
                domain_tag="<|vanhoc|>" if task in {"style", "ca_dao", "continuation", "prose_reading", "topic_sentence"} else "<|hoithoai|>",
                messages=[dict(role=("user", "assistant")[i % 2], content=t) for i, t in enumerate(turns)],
                **source)


def split_for(family):
    if family.startswith("prose:"):
        family = "wiki:" + family.removeprefix("prose:")
    threshold = 260 if family.startswith(("usage:", "ca_dao:")) else 140
    return "eval" if stable_bucket(family) < threshold else "train"


def joined(row):
    return " ".join(m["content"] for m in row["messages"])


def token_windows(ids):
    data = np.asarray(ids, dtype="<u2").tobytes()
    return (data[i:i + 16] for i in range(0, len(data) - 15, 2))


class Guard:
    def __init__(self, tok):
        self.eight = set()
        self.token_eight = set()
        self.tok = tok
        self.short = set()
        self.phrases = defaultdict(set)
        self.counts = {}
        for path, expected in FROZEN.items():
            rows = read_rows(ASSETS / path)
            prompts = [p for r in rows for p in r.get("turns", [r.get("prompt") or r.get("question")])]
            if len(prompts) != expected or not all(prompts):
                raise ValueError(path)
            self.counts[path] = len(prompts)
            for p in prompts:
                self.short.add(words_key(p))
            for row in rows:
                for s in vivid._strings(row):
                    self.index(s)
                    self.token_eight.update(token_windows(tok.encode(s, add_special_tokens=False).ids))
        if len(IDENTITY_EVAL_PROMPTS) != 8:
            raise ValueError("Identity suite incomplete")
        for p in IDENTITY_EVAL_PROMPTS:
            self.short.add(words_key(p))
            self.index(p)
            self.token_eight.update(token_windows(tok.encode(p, add_special_tokens=False).ids))
        self.counts["identity"] = 8
        if sha256(vivid.OUTPUT.read_bytes()).hexdigest() != vivid.FROZEN_SHA256:
            raise ValueError("VIVID benchmark checksum")
        for row in read_rows(vivid.OUTPUT):
            for field in [row["question"], *row["choices"]]:
                self.phrases[3].update(grams(FOLD(field), 3))
            clue = row["question"].removeprefix(vivid.STEM)
            for phrase in [clue, *(c[3:] for c in row["choices"])]:
                key = FOLD(phrase)
                self.phrases[len(key.split())].add(key)
                self.phrases[3].update(grams(key, 3))
            self.index(row["question"])
            for choice in row["choices"]:
                self.index(choice[3:])
        self.counts["vivid_questions"] = 200
        self.counts["vivid_options"] = 800
        self.titles = set()
        for split, expected in ASTRA_COUNTS["vn_wiki_fact_qa_v1"].items():
            prefix = "eval_" if split == "eval" else ""
            rows = read_rows(OUT / (prefix + "vn_wiki_fact_qa_v1.jsonl"))
            if len(rows) != expected:
                raise ValueError("Incomplete wiki fact QA")
            self.titles.update(title_key(r["title"]) for r in rows)
            if prefix:
                for r in rows:
                    self.index(joined(r))
                self.counts["wiki_fact_qa_eval"] = len(rows)
        for split, expected in ASTRA_COUNTS["vn_science_multihop_v1"].items():
            prefix = "eval_" if split == "eval" else ""
            rows = read_rows(OUT / (prefix + "vn_science_multihop_v1.jsonl"))
            if len(rows) != expected:
                raise ValueError("Incomplete science multihop corpus")
            self.titles.update(title_key(t) for r in rows for t in ([r["title"]] if "title" in r else r["titles"]))
        post_v65_evals = {
            "eval_vn_chat_luc_bat_v1.jsonl",
            "eval_vn_everyday_rich_chat_v1.jsonl",
            "eval_vn_multiturn_recovery_v1.jsonl",
        }
        for path in sorted(OUT.glob("eval_*.jsonl")):
            if path.name in {"eval_" + VERSION + ".jsonl", "eval_vn_wiki_fact_qa_v1.jsonl"} | post_v65_evals:
                continue
            rows = read_rows(path)
            self.counts[path.name] = len(rows)
            for row in rows:
                self.index(joined(row))
        self.v5 = set()
        for split in ("train", "eval"):
            for r in read_rows(ASSETS / "sft_v5" / (split + "_sft.jsonl")):
                self.v5.add(words_key(joined(r)))
        for version in ("sft_v5", "sft_v6"):
            rows = [r for r in read_rows(pre_v63(ASSETS / version / "eval_sft.jsonl")) if r.get("source") != VERSION]
            for r in rows:
                self.index(joined(r))
            self.counts[version + "_eval"] = len(rows)
        for split, (expected, digest) in VIQUAD_SPLITS.items():
            path = VIQUAD / f"data__{split}-00000-of-00001.parquet"
            if sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Invalid ViQuAD2 {split} snapshot")
            tab = pq.read_table(path, columns=["question", "context"])
            if len(tab) != expected:
                raise ValueError(f"Incomplete ViQuAD2 {split}")
            for column in tab.columns:
                for value in set(column.to_pylist()):
                    self.index(value)
            self.counts["ViQuAD2_" + split] = len(tab)
        for r in read_rows(ASSETS / "sft_v5/luc_bat_prompts.jsonl"):
            self.index(r["prefix"])
            self.index(r["reference"])
        ids = np.fromfile(BINARY, dtype="<u2")
        meta = json.loads(BINARY.with_name("manifest.json").read_text())
        if len(ids) != meta["eval_tokens"] or ids[-1] != tok.token_to_id("<eos>"):
            raise ValueError("Incomplete midtrain eval")
        if meta["version"] != "midtrain_pilot_v1.2":
            raise ValueError("Expected final midtrain v1.2 evaluation")
        self.counts["midtrain_eval_sha256"] = sha256(ids.tobytes()).hexdigest()
        if self.counts["midtrain_eval_sha256"] != "1876d2e6591a4373688366b7db0255568c33c297209e8ecd0b2e41b6288b0c0f":
            raise ValueError("Midtrain eval checksum mismatch")
        self.token_eight.update(token_windows(ids))
        start = 0
        for end in np.flatnonzero(ids == tok.token_to_id("<eos>")):
            self.index(tok.decode(ids[start:end].tolist()))
            start = end + 1
        self.counts["midtrain_eval_tokens"] = len(ids)

    def index(self, text):
        self.eight.update(grams(words_key(text), 8))

    def reject(self, row):
        text = joined(row)
        key = words_key(text)
        if (vietnamese_ai_slop_hits(text) or re.search(r"\[\[|\{\{|\[\d+\]|==|Ã.|Â.|á[º»]|Ä[‘’]|â€|�|<\|", text)):
            return "text"
        if key in self.v5 or (row.get("title") and title_key(row["title"]) in self.titles):
            return "prior_dataset"
        if self.eight.intersection(grams(key, 8)) or any(
                " " + s + " " in " " + key + " " for s in self.short if len(s.split()) < 8):
            return "frozen"
        if any(self.token_eight.intersection(token_windows(self.tok.encode(s, add_special_tokens=False).ids))
               for s in [text, *(m["content"] for m in row["messages"])]):
            return "frozen_tokens"
        folded = FOLD(text)
        if any(keys.intersection(grams(folded, n)) for n, keys in self.phrases.items()):
            return "vivid"
        return None


def title_key(title):
    return words_key(title.split(" (")[0])


def wiki_dir():
    requested = ROOT / "data/viet_wiki_clean"
    return requested if requested.is_dir() else CACHE


def sentences(line):
    # Drop only short parenthetical biographical dates or alternate scripts.
    text = clean_lead(unicodedata.normalize("NFC", line))
    text = re.sub(r" \((?:[0-9 ?–—-]+|(?:chữ (?:Hán|Nôm): )?[\u3400-\u9fff]+)\)", "", text)
    return re.split(r"(?<=[.!?])\s+", text)


def usable(s):
    return (s and s[0].isupper() and s.endswith(".") and 5 <= len(s.split()) <= 85
            and not NOISE.search(s) and not re.search(r"\d{5,}|[,;]\s*[,;)]|\(\s*[,)]|[.!?][^\s\d]|(?:^| )\w\.$|[“”\"「」]|[\u3400-\u9fff]", s)
            and s.count("(") == s.count(")") and not re.search(r"\b(của|cuộc|là|và) \1\b", s, re.I)
            and not s.endswith(("v.v.", "TP.", "GS.", "TS.")))


FOLLOW = [
    (r"dịch (?:ra|sang)|bản dịch", "Bài viết cho biết gì về bản dịch?"),
    (r"bối cảnh|lấy bối cảnh", "Câu nào nói về bối cảnh?"),
    (r"nhân vật chính|nhân vật trung tâm", "Bài viết giới thiệu nhân vật trung tâm ra sao?"),
    (r"được phổ nhạc|phổ nhạc", "Chi tiết nào liên quan đến việc phổ nhạc?"),
    (r"an táng|(?:qua đời|từ trần) (?:ngày|năm|tại|ở|vào|sau)", "Bài viết kể gì về những ngày cuối đời hoặc nơi an nghỉ?"),
    (r"truyện ngắn đầu tay|tác phẩm đầu tay|tập thơ đầu tay", "Sáng tác đầu tay được nhắc đến ra sao?"),
    (r"thành lập|sáng lập", "Chi tiết nào nói về việc thành lập?"),

    (r"(?:[Gg]iải thưởng|[Gg]iải [A-ZĐÀ-Ỹ]|đoạt giải|nhận giải)\b", "Đoạn này nói gì về giải thưởng?"),
    (r"tên thật|tên khai sinh|bút danh|nghệ danh", "Còn chi tiết nào về tên gọi?"),
    (r"(?:được |lần đầu |cho )(?:xuất bản|ấn hành|phát hành)|in lần", "Có chi tiết nào về việc xuất bản?"),
    (r"\bsinh (?:tại|ở|ngày|năm|\d)|quê (?:ở|tại|quán|gốc)", "Có thông tin gì về năm sinh hoặc quê quán?"),
    (r"sinh (?:ra |trưởng )?trong (?:một )?gia đình|thân (?:phụ|mẫu)|cha (?:mẹ|ông|bà) là", "Bài viết kể gì về gia đình?"),
    (r"chuyển thể|dựng thành", "Việc chuyển thể được nhắc đến như thế nào?"),
    (r"\bsáng tác\b|\bviết (?:về|văn|truyện|tập|bài|tiểu thuyết|kịch)|\btác phẩm\b", "Trích một câu nói về việc viết văn, làm thơ hoặc tác phẩm được nhắc tới."),
    (r"theo học|tốt nghiệp", "Bài viết cho biết gì về việc học?"),
    (r"Để vào vai|để vào vai", "Người diễn viên đã chuẩn bị thế nào cho vai diễn?"),
    (r"vai diễn|thủ vai|đóng vai|vào vai", "Trích một chi tiết về công việc của diễn viên."),
    (r"ra mắt|công diễn|khởi đăng", "Bài viết kể gì về lần ra mắt công chúng?"),
]


def wiki_rows():
    allowed = set((CURATION / "wiki_titles.txt").read_text(encoding="utf8").splitlines())
    shards = sorted(wiki_dir().glob("*.parquet"))
    if len(shards) != 9:
        raise ValueError(f"Expected nine Wiki parquet shards in {wiki_dir()}")
    for shard in shards:
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=512, columns=["title", "page_id", "text"]):
            for idx, title in enumerate(batch.column(0).to_pylist()):
                if title not in allowed:
                    continue
                pid = batch.column(1)[idx].as_py()
                article = batch.column(2)[idx].as_py()
                if len(article.strip()) < 4000 or stable_bucket(f"wiki:{pid}:{title}") < 25:
                    continue
                family = "wiki:" + title_key(title)
                src = dict(source="viet_wiki_clean", title=title, page_id=pid, shard=shard.name)
                for n, line in enumerate(article.splitlines()):
                    if line.strip().strip("= ").casefold() in {"chú thích", "tham khảo", "liên kết ngoài", "tài liệu tham khảo"}:
                        break
                    if re.search(r"(?i)https?:|www\.|nội dung toàn văn|isbn|\[|\]|^\s*[*#|]|\.(?:com|vn)\b", line):
                        continue
                    ss = [s for s in sentences(line) if usable(s) and s in line and 12 <= len(s.split()) <= 70]
                    facts = []
                    for answer in ss:
                        dated = re.match(r"(?:Năm|Đến năm|Vào năm) (\d{4})[, ]", answer)
                        if dated:
                            facts.append((f"Đoạn này ghi lại sự việc gì vào năm {dated[1]}?", answer))
                            continue
                        for pattern, question in FOLLOW:
                            if re.search(pattern, answer):
                                facts.append((question, answer))
                                break
                    for j, (question, answer) in enumerate(facts):
                        # Include adjacent context verbatim. Mixed-source paragraphs never enter a dialogue.
                        if j and question != facts[j-1][0]:
                            first_q, first_a = facts[j-1]
                            context = line[line.index(first_a):line.index(answer) + len(answer)]
                            if len(context) <= 800 and context.startswith(first_a):
                                yield dialogue("followup", family, f"{title}\n\n{context}\n\n{first_q}",
                                               first_a, question, answer, paragraph=n, **src)
                        pos = line.index(answer)
                        other = next((s for s in reversed(ss[:ss.index(answer)]) if len(s) < 300), None)
                        context = line[line.index(other):pos+len(answer)] if other else line[pos:]
                        if len(context) > 680 or context == answer:
                            context = line.strip() if len(line) <= 680 else ""
                        if context and context != answer:
                            yield dialogue("detail", family, f"{title}\n\n{context}\n\n{question}",
                                           answer, paragraph=n, **src)


VERSE = {
    524: ("Chàng về", "Hai người trong lời ca đang tính chuyện gì?", "Chàng chuẩn bị phòng cưới, còn thiếp sửa soạn theo chàng. Hai lời đặt song song gợi chuyện đôi lứa sắp về chung một nhà."),
    568: ("Chơi cho", "Hai dòng chia cuộc sống thành hai quãng như thế nào?", "Dòng đầu muốn vui chơi cho thỏa, đến nhạc cụ cũng chơi cho thủng. Hai chữ “rồi ra” mới mở sang chuyện lấy chồng và sống nền nếp."),
    662: ("Vợ chồng", "Hai tiếng “gần”, “xa” được đặt cạnh nhau để nói chuyện gì?", "Chuyện nên vợ nên chồng đâu cứ ở gần mà hợp. Khi gần nhà vẫn chẳng nên duyên, người ta lại đi tìm ở nơi xa."),
    645: ("Chừng nào", "Vì sao lời thề nghe bền chắc?", "Người nói hẹn đến khi đá nát, vàng phai, biển hồ cạn nước mới đổi lòng. Những điều khó xảy ra ấy làm nổi bật ý giữ lời thề."),
    659: ("Chàng đừng", "Người nói mong chàng cư xử thế nào?", "Người nói mong chàng thôi làm cao, lấy sự thương yêu và thủy chung mà đối đãi với mình."),
    677: ("Trách chàng", "Lời trách nhắm vào ai, vì chuyện gì?", "Người nói trách chàng chần chừ, chậm ngỏ lời, rồi phân trần rằng mình đâu có đối xử tệ với chàng."),
    952: ("Có Hôm", "Chữ “chở” làm câu hỏi về ngôi sao có gì lạ?", "Người hỏi hình dung ngôi sao đi giữa trời như một con thuyền có thể chở khách. Bầu trời vì thế mang dáng dấp một chuyến đò."),
    1350: ("Chì khoe", "Câu hỏi ở dòng bát vặn lại lời khoe ra sao?", "Chì chỉ khoe mình nặng. Người đáp hỏi vì sao chì không đúc được cồng, chuông, ngầm nhắc rằng hơn về cân nặng chưa chắc hơn về công dụng."),
    1462: ("Đêm qua", "Hai tiếng “đấy”, “đây” gợi quan hệ gì?", "“Đây” là người đang buồn, còn “đấy” là người ở xa được hỏi đến. Câu hỏi hé ra nỗi tủi vì chưa biết bên kia có hiểu lòng mình."),
}


def idiom_rows():
    if sha256(vivid.CACHE.read_bytes()).hexdigest() != vivid.CSV_SHA256:
        raise ValueError("Wrong VIVID source")
    source = vivid.load_source()
    frozen_heads = {FOLD(c[3:]) for r in read_rows(vivid.OUTPUT) for c in r["choices"]}
    for i in [*VERSE, *(int(l.split("|")[0]) for l in
              (CURATION / "usage.tsv").read_text(encoding="utf8").splitlines() if l[:1].isdigit())]:
        if FOLD(source[i-1]["Idiom_Proverb"]) in frozen_heads:
            raise ValueError(f"Held-out VIVID source record {i}")
    heads = Counter(FOLD(r["Idiom_Proverb"]) for r in source)
    families = {}
    for line in (CURATION / "usage.tsv").read_text(encoding="utf8").splitlines():
        if not line or line.startswith("#"):
            continue
        if line.startswith("["):
            topic = line[1:-1]
            continue
        index, gloss, example = line.split("|")
        i = int(index)
        phrase = source[i - 1]["Idiom_Proverb"].strip().rstrip(".")
        family = "usage:" + topic
        families[i] = family
        example = example.replace("@", phrase[:1].lower() + phrase[1:])
        example = re.sub(r"([.!?] )([a-zà-ỹ])", lambda m: m[1] + m[2].upper(), example)

        q = ("Hiểu “{}” thế nào? Cho mình một ví dụ.", "Giải thích “{}” rồi đặt câu giúp tôi.", "Khi nào người ta nói “{}”? Cho một ví dụ cụ thể.")[i % 3]
        yield dialogue("usage", family, q.format(phrase), gloss + " Ví dụ: “" + example + "”", source="VIVID", records=[i])
    # Additional usage answers quote the source dictionary gloss directly.
    for i, row in enumerate(source, 1):
        phrase = row["Idiom_Proverb"].strip()
        gloss = row["Meaning"].strip()
        key = FOLD(phrase)
        if (i in families or i in VERSE or i in vivid.BAD_HEADWORDS or i in vivid.BAD_CLUES
                or key in frozen_heads or heads[key] != 1
                or not re.fullmatch(r"[^\W\d_]+(?:,? [^\W\d_]+){2,12}", phrase)
                or not re.fullmatch(r"[^\W\d_][\w ,;():–-]{9,185}\.", gloss)
                or gloss.lower().startswith(("xem ", "như ", "ví ", "đồng nghĩa", "cũng như "))):
            continue
        yield dialogue("usage", "idiom:" + key, f"“{phrase}” có nghĩa gì?", gloss,
                       source="VIVID", records=[i])
    for i, (start, q, a) in VERSE.items():
        quotes = re.findall(r'“([^”“]+)”\s*\(\s*cd\s*\)', source[i-1]["Meaning"], re.I)
        quote = next(s for s in quotes if s.startswith(start))
        tokens = quote.split()
        verse = " ".join(tokens[:6]) + "\n" + " ".join(tokens[6:])
        if not check_luc_bat(verse).compliant:
            continue
        yield dialogue("ca_dao", families.get(i, f"ca_dao:{i}"), verse + "\n\n" + q, a,
                       source="VIVID", records=[i])


def work_title(heading):
    """Strip recurrent publisher wrappers before using a work as a split unit."""
    text = re.sub(r"^.*?văn chương không biên giới\s*[»:–-]?\s*(?=\S)", "", heading, flags=re.I) if heading.casefold().startswith("tạp chí da màu") else heading
    text = re.sub(r"^.*?(?:Home > Truyện Ngắn > [^>]+ >|Home / Truyện ngắn /(?: [^/]+ /)?|Trang chủ [▸»])\s*", "", text, flags=re.I)
    text = re.split(r"\s*\|\s*|\s+[-–]\s+(?=(?:truyện ngắn|tản văn|tạp bút|tùy bút|truyện dài)\b)", text.strip(" |"), maxsplit=1, flags=re.I)[0]
    text = re.sub(r"^(?:truyện ngắn|tản văn|tạp bút|tùy bút)\s*[:–-]\s*", "", text, flags=re.I)
    text = re.sub(r"\s+\((?:phần|kỳ) \d+\).*?$", "", text, flags=re.I)
    return text.strip() or heading


def prose_row(record, task, question):
    passage = record["passage"]
    ss = re.split(r"(?<=[.!?])\s+", passage)
    if task == "continuation":
        if len(ss) < 3:
            return None
        cut = min(3, len(ss) - 1)
        q, a = "Chép tiếp đoạn văn theo nguyên tác.\n\n" + " ".join(ss[:cut]), " ".join(ss[cut:])
    elif task == "prose_reading":
        if not record["answer"]:
            return None
        q = f"{passage}\n\n{question}"
        a = record["answer"]
    elif task == "topic_sentence":
        q, a = f"{passage}\n\nTrích câu nêu ý chính của đoạn.", ss[0]
    else:
        raise ValueError(task)
    src = {k: record[k] for k in ("shard", "row", "paragraph", "doc_key", "title", "domain", "passage_sha256")}
    src["source_heading"] = record["title"]
    src["title"] = work_title(record["title"])
    return dialogue(task, "prose:" + title_key(src["title"]), q, a, source="unused_parquet", **src)


def prose_rows():
    approved = defaultdict(dict)
    for line in (CURATION / "passages.tsv").read_text("utf8").splitlines():
        shard, row, digest, task, question = line.split("\t")
        approved[shard][digest] = (int(row), task, question)
    scorer = VietnameseQualityScorer.load(QUALITY_FILTER_PATH)
    for shard in load_unused_shard_paths()[1]:
        selected = approved.pop(shard.name, {})
        if not selected:
            continue
        offsets = {n for n, _, _ in selected.values()}
        for record in iter_candidates(shard, max(offsets) + 1, offsets):
            choice = selected.get(record["passage_sha256"])
            if not choice or record["row"] != choice[0]:
                continue
            score = scorer.score_batch([record["passage"]])[0].final_score
            if record["domain"] != "Books_and_Literature" and score < 0.80:
                raise ValueError(f"Unqualified prose {record['passage_sha256']}")
            yield prose_row(record, choice[1], choice[2])
            del selected[record["passage_sha256"]]
        if selected:
            raise ValueError(f"Missing approved passages in {shard}")
    if approved:
        raise ValueError("Approved passages outside unused shards")



def select_rows(tok, guard):
    pools = defaultdict(list)
    for kind, candidates in (("prose", prose_rows()), ("wiki", wiki_rows()), ("idiom", idiom_rows())):
        for r in candidates:
            if guard.reject(r) or not encode(r, tok):
                continue
            pools[r["split"], kind].append(r)
    targets = {"train": (500, 280, 220), "eval": (50, 28, 22)}
    outputs = {}
    used = set()
    used_passages = set()
    for split, quotas in targets.items():
        chosen = []
        for kind, quota in zip(("prose", "wiki", "idiom"), quotas):
            ranked = sorted(pools[split, kind], key=lambda r: (
                r["task"] not in {"ca_dao", "followup", "prose_reading", "topic_sentence"},
                sha256(joined(r).encode()).digest()))
            reuse = Counter()
            order = []
            for row in ranked:
                family = row["family_id"]
                priority = row["task"] not in {"ca_dao", "followup", "prose_reading", "topic_sentence"}
                order.append((priority, reuse[family], row))
                reuse[family] += 1
            count = 0
            for _, _, row in sorted(order, key=lambda entry: entry[:2]):
                answers = {words_key(m["content"]) for m in row["messages"][1::2]}
                key = row.get("passage_sha256")
                if used.intersection(answers) or (key and key in used_passages):
                    continue
                used.update(answers)
                if key:
                    used_passages.add(key)
                chosen.append(row)
                count += 1
                if count == quota:
                    break
            if count != quota:
                raise ValueError(f"{split} {kind}: {count} distinct eligible rows for {quota}")
        outputs[split] = sorted(chosen, key=lambda r: sha256(joined(r).encode()).digest())
    return outputs



def encode(r, tok):
    return encode_multiturn_sft(tok, r["messages"], max_len=768, domain_tag=r["domain_tag"])


def audit(rows, tok, guard):
    report = {}
    for split, batch in rows.items():
        lengths = []
        labels = 0
        issues = Counter()
        for r in batch:
            reason = guard.reject(r)
            if reason:
                issues[reason] += 1
            if r["task"] == "ca_dao" and not check_luc_bat(r["messages"][0]["content"].split("\n\n")[0]).compliant:
                issues["prosody"] += 1
            encoded = encode(r, tok)
            if not encoded:
                issues["length"] += 1
            else:
                lengths.append(len(encoded[1]))
                labels += sum(encoded[1])
            if split != r["split"] or split != split_for(r["family_id"]):
                issues["split"] += 1
        if issues or len(batch) != (100 if split == "eval" else 1000):
            raise ValueError(f"{split}: {len(batch)} rows, {issues}")
        report[split] = dict(rows=len(batch), tasks=dict(sorted(Counter(r["task"] for r in batch).items())),
                             input_tokens=sum(lengths), supervised_tokens=labels, min_tokens=min(lengths),
                             max_tokens=max(lengths), frozen_8gram_hits=0, frozen_token_8gram_hits=0, vivid_hits=0, v5_duplicates=0,
                             slop_or_markup_hits=0, dropped_at_768=0)
    passages = []
    for batch in rows.values():
        windows = set()
        for r in batch:
            if r["source"] != "unused_parquet":
                continue
            q, a = (m["content"] for m in r["messages"])
            passage = q.split("\n\n", 1)[1] + " " + a if r["task"] == "continuation" else q.rsplit("\n\n", 1)[0]
            if sha256(passage.encode()).hexdigest() != r["passage_sha256"]:
                raise ValueError("Passage changed in chat rendering")
            windows.update(grams(words_key(passage), 8))
        passages.append(windows)
    if passages[0] & passages[1]:
        raise ValueError("Shared prose sequence between train and eval")
    for key in ("family_id", "title", "passage_sha256", "doc_key"):
        a,b = [{words_key(r[key]) for r in batch if key in r} for batch in rows.values()]
        if a & b:
            raise ValueError(f"Shared {key}: {a & b}")
    return report


def build(out=OUT):
    tok = Tokenizer.from_file(str(TOKENIZER))
    guard = Guard(tok)
    rows = select_rows(tok, guard)
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        files = {s: stage / (("eval_" if s == "eval" else "") + VERSION + ".jsonl") for s in rows}
        for s,p in files.items():
            p.write_bytes("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows[s]).encode())
        manifest = dict(version=VERSION, wiki=wiki_dir().relative_to(ROOT).as_posix(),
                        tokenizer=TOKENIZER.relative_to(ROOT).as_posix(), max_len=768,
                        vivid_source_sha256=vivid.CSV_SHA256, vivid_license="assets/benchmarks/vivid_idioms_eval_v1.LICENSE",
                        unused_shard_indices=load_unused_shard_paths()[0],
                        frozen=guard.counts, title_overlap=0, family_overlap=0, passage_overlap=0,
                        sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in files.values()},
                        **audit({s:read_rows(p) for s,p in files.items()}, tok, guard))
        man = stage / ("manifest_" + VERSION + ".json")
        man.write_bytes((json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode())
        for p in [*files.values(), man]:
            p.replace(out / p.name)
    return manifest


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
