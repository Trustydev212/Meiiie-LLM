"""Build and verify the CPU-only Stream B curriculum from pinned train sources."""

from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import random
import re
import shutil
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import pyarrow.parquet as pq
from tokenizers import Tokenizer

from meiiie.build_sft_v5 import TRANSLATED_OR_AI_NOISE_RE
from meiiie.build_sft_v6 import ASSETS, TOKENIZER, frozen_checker, read_rows
from meiiie.build_wiki_fact_qa import CACHE, HELD_OUT, NOISE, OUT, words_key
from meiiie.wiki_curation import FACETS, PROPER_NAMES, bad_prose, rich_paragraphs, stub_reason, followup
from meiiie.chat_format import encode_multiturn_sft
from meiiie.data_clean import normalize_text
from meiiie.eval_vn import vietnamese_ai_slop_hits
from meiiie.pack_midtrain import stable_bucket


VERSION = "vn_science_multihop_v1"
REVISION = "90a62d96d6577fab170198fd2706f31a50524cac"
TRAIN_FILE = "train-00000-of-00001.parquet"
TRAIN_SHA = "f7b7b7799179f6a63a54a50742c133fc6eb31982d5275b2283d065c0217f3582"
URL = f"https://huggingface.co/datasets/nguyenlab/vimqa/resolve/{REVISION}/data/{TRAIN_FILE}"
TARGET = {"train": 1000, "eval": 100}
FILES = {"train": VERSION + ".jsonl", "eval": "eval_" + VERSION + ".jsonl"}
SHARDS = [CACHE / f"viet_wiki_part_{n:03}.parquet" for n in range(1, 10)]
VIMQA = "nguyenlab/vimqa"
WIKI = "viet_wiki_clean"
TAG = "<|hoithoai|>"

# A closed list of reviewed concepts stops long software release pages and
# named objects from competing with the underlying science.
CONCEPTS = Path(__file__).with_name("wiki_stem_concepts.tsv")


def core_concepts():
    return dict(line.split("\t", 1) for line in CONCEPTS.read_text(encoding="utf-8").splitlines())


OFF_TOPIC = re.compile(r"định hướng|giải thưởng|không có thực|hư cấu|giả tưởng|trò chơi|thần thoại|huyệt đạo|phong thủy|võ thuật|giả khoa học|ngụy khoa học|liều lượng|được theo tên|tổng hội|tổ chức xã hội|tạp chí|học viện|trường đại học|tác phẩm|doanh nghiệp", re.I)
FOREIGN_PROSE = re.compile(
    r"\b(?:but|for the|based on|is (?:an?|also)|are|they|these|those|such|into|"
    r"including|found in|native to|species|genus|family of|known as|only|usually|"
    r"although|which|contains|however|introduced|commonly|often|occurs|lives in)\b", re.I)
GLOSS = re.compile(r" \((?:tiếng (?:Anh|Đức|Pháp|Tây Ban Nha|Thụy Điển|Hàn|Triều Tiên|Ý|Na Uy|Latinh)|phát âm(?: tiếng [^():;]+)?|IPA)\s*:\s*[^();\d]{1,100}\)", re.I)
FUSED = re.compile(r"[^\W\d_]{2,}\.(?=[A-ZĐÀ-Ỹ][a-zà-ỹ])")
UNSUITABLE = re.compile(
    r"\b(?:tiếng (?:anh|pháp|đức|nga|nhật|trung|thụy điển|tây ban nha)|hiện (?:nay|tại|là|chơi|đang)|đương nhiệm|tính đến nay|"
    r"thuốc (?:nổ|súng)|chất nổ|vũ khí|đầu đạn|tên lửa|súng|khủng bố|liều dùng|"
    r"vũ khí sinh học|vũ khí hóa học|mã độc|tấn công mạng|nuôi cấy|gây độc|"
    r"the|and|which|with|from|was|were|this|that|there|often|species of|small land)\b"
    r"|\b(?:loài loài|là một một|là loài species|dựa tên seri|thống đống|người chung với|bản mẫu|một cách rõ ràng|cần dẫn nguồn)\b|\(\s*[,;)]|[,;:]\s*\.|\s[,;.?!]|[\u3400-\u9fff]", re.I
)


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def vimqa_file():
    cache = ASSETS / "hf_cache" / "vimqa"
    cache.mkdir(exist_ok=True)
    path = cache / TRAIN_FILE
    if not path.exists():
        with TemporaryDirectory(dir=cache) as tmp:
            staged = Path(tmp) / TRAIN_FILE
            with urlopen(URL, timeout=120) as response, staged.open("wb") as stream:
                shutil.copyfileobj(response, stream)
            if digest(staged) != TRAIN_SHA:
                raise ValueError("ViMQA download checksum mismatch")
            staged.replace(path)
    if digest(path) != TRAIN_SHA:
        raise ValueError(f"Unexpected ViMQA train snapshot at {path}")
    return path


def article_key(title):
    return words_key(title.replace("_", " ").partition(" (")[0])


def article_split(title):
    return "eval" if stable_bucket("science:" + article_key(title)) < 125 else "train"


def noisy(s):
    s = PROPER_NAMES.sub("Tên", s)
    return (bad_prose(s) or NOISE.search(s) or UNSUITABLE.search(s) or FOREIGN_PROSE.search(s) or FUSED.search(s)
            or TRANSLATED_OR_AI_NOISE_RE.search(s)
            or vietnamese_ai_slop_hits(s) or s.count("(") != s.count(")")
            or s.count('"') % 2 or s.count("“") != s.count("”"))


def vietnamese(s):
    return len(re.findall(r"\b\w*[à-ỹđ]\w*\b", s.casefold())) >= 3


def messages(q, a):
    return [{"role": "user", "content": q}, {"role": "assistant", "content": a}]


def wiki_row(pid, title, text, shard, concepts):
    topic = concepts.get(title)
    if not topic or noisy(title):
        return None
    rich = rich_paragraphs(text)
    if not rich:
        return None
    lead, paragraphs, second = rich
    if stub_reason(title, lead):
        return None
    subject = title.partition(" (")[0]
    # Prefer a definition. Where a source starts with a broken pronunciation or
    # formula, use a complete later sentence only if it names the concept.
    name_key = " " + words_key(subject) + " "
    for para in dict.fromkeys([lead, *paragraphs]):
        for i, sentence in enumerate(re.split(r"(?<=[.!?]) +(?=[A-ZĐÀ-Ỹ])", para)):
            if topic == "mathematics" and re.search(r"[≈∈∑∞→−×±√^=<>≤≥∫∏]|\b\d+[a-z]\b|\b[a-z]\d+\b", sentence):
                continue
            key = " " + words_key(sentence) + " "
            before, found, after = key.partition(name_key)
            if (not found or re.match(r"(?:cũng|lại|này|đó)\b", after)
                    or (before.strip() and len(before.split()) > 2
                        and not re.match(r"^(?:Trong|Khái niệm|Thuật ngữ|Về mặt) ", sentence))):
                continue
            if not (9 <= len(sentence.split()) <= 75 and sentence.endswith(".")
                    and name_key in " " + words_key(sentence[:len(subject) + 85]) + " "
                    and not re.search(r"(?:xem (?:thêm|bên|ở|phần|hình)|dưới đây|sau đây|hình (?:trên|bên|dưới)|như sau|phần sau|là một nguyên tử của nguyên tố|công thức +[.,]|\\s[.,]|như đã|ví dụ trên|trong (?:bài|mục) này)", sentence, re.I)
                    and not re.match(r"^(?:Vì|Bởi|Theo đó|Một ví dụ|Với|Khác với|So với|Sau đây|Nếu|Nhưng|Tuy nhiên|Ví dụ|Chẳng hạn|Theo đó|Bởi vậy|Như vậy|Do đó|Còn|Sau đó)\b", sentence)
                    and not re.search(r"\b(?:TP|TS|GS|St|Dr|v\.v|[A-ZĐ])\.$", sentence)
                    and not noisy(sentence) and not OFF_TOPIC.search(sentence)
                    and not stub_reason(title, sentence) and vietnamese(sentence)):
                continue
            name = subject[0].lower() + subject[1:] if subject[1:2].islower() else subject
            # In a question use the full spelling for named laws, planets and units.
            if subject != title or topic == "astronomy" or subject.isascii():
                name = title
            if para == lead and i == 0 and re.search(r"\blà\b", sentence):
                qs = ("Bạn giải thích giúp mình {name} là gì được không?", "{title} là gì?",
                      "Mình chưa hiểu {name}. Bạn nói rõ hơn được không?")
            else:
                qs = ("Có thể giải thích thêm về {name} không?", "Mình muốn tìm hiểu về {name}.",
                      "{title} có đặc điểm gì đáng chú ý?")
            q = qs[stable_bucket(str(pid), len(qs))].format(title=title, name=name)
            if sentence.casefold().startswith(subject.casefold()) and "nghiên cứu về" in sentence:
                q = f"{title} nghiên cứu những gì?"
            elif sentence.casefold().startswith(subject.casefold() + " phụ thuộc vào"):
                q = f"{title} phụ thuộc vào yếu tố nào?"
            elif re.search(r"\btruyền (?:qua|trong)|\blan truyền\b", sentence) and title.startswith("Sóng"):
                q = f"{title} lan truyền như thế nào?"
            elif "ký hiệu" in sentence and "số nguyên tử" in sentence:
                q = f"{title} có ký hiệu gì và số nguyên tử bằng bao nhiêu?"
            elif re.search(r"\b(?:gồm|có) (?:hai|ba) hoặc (?:ba|bốn) lớp\b", sentence, re.I):
                q = f"{title} có mấy lớp?"
            elif re.search(r"\bdo nhà khoa học .+ (?:tìm ra|phát hiện)\b", sentence):
                q = f"Ai đã phát hiện ra {name}?"
            elif title == "Nhật thực" and sentence.startswith("Trong lúc nhật thực toàn phần"):
                q = "Khi có nhật thực toàn phần, ta thấy Mặt Trời thế nào?"
            else:
                for rx, opening, _ in FACETS:
                    if rx.search(sentence) and sentence.casefold().startswith(subject.casefold()):
                        q = opening.format(subject=name, title=title)
                        break
            follow = followup(second, sentence, title, topic) if para == lead else []
            if any(noisy(m["content"]) for m in follow):
                follow = []
            return {"source": WIKI, "family_id": f"wiki:{pid}", "page_id": pid, "shard": shard,
                    "source_lead_sha256": passage_digest(lead), "title": title, "topic": topic,
                    "split": article_split(title), "domain_tag": TAG, "messages": messages(q, sentence) + follow}
    return None


AGE = re.compile(r"(.+?) (lớn|nhỏ) tuổi hơn (.+?) phải không\?")
DATE = r"(?:ngày )?(?:[12]\d|3[01]|0?[1-9]) tháng (?:1[0-2]|0?[1-9]),? (?:năm )?(\d{4})"
BIRTH = re.compile(r"(?:\(|; |, | )sinh (?:vào )?" + DATE + r"\b|"
                   r"(?:\(\s*|; )" + DATE + r"(?=\s*[-–—]| tại [^()]+\))|"
                   r"\(sinh (?:năm )?(\d{4})(?=[ ,)])|\((\d{4})\s*[-–—]\s*\d{4}\)", re.I)
BIRTH_Q = re.compile(r"(.+) sinh (?:vào )?năm (\d{4}) phải không\?")
STALE_OR_BROKEN = re.compile(r"có các cơ sở ở đâu|có bao nhiêu Biệt khu|bờ nào của sông Thames|bộ phận nào của sông Thames|"
                             r"thành tỉnh nào|người có cha là|cự Chủ tịch|liên đoàn đất nước|đông dân thứ mấy|số di sản thế giới|"
                             r"Aston Villa F.C. vô địch 7 lần|nhà sản xuất nào (?:thành lập|sáng lập)|Kelly Rowland bắt đầu|"
                             r"ranh giới phía nam là sông gì|vị trí số một liệt kê danh sách bao nhiêu|"
                             r"người có con trai là|thác sĩ|đại điện|trụ sở hoạt động đặt|quê hương của (?:học viện|câu lạc bộ|đội tuyển|borussia)|"
                             r"nghệ sĩ (?:album|ca khúc)|ca sĩ album|đất nước của (?:học viện|câu lạc bộ)|"
                             r"tổng tài sản|thổ đô|cao thứ bao nhiêu|lớn thứ mấy|được trao cho bao nhiêu|"
                             r"đã có mấy chiếc cúp|có bao nhiêu chiếc cúp|đã bán được bao nhiêu|"
                             r"đã đào tạo ra bao nhiêu|cung cấp bao nhiêu chương trình|vị trí thứ 66 ở tạp chí|"
                             r"làm dự án tiến sĩ|tổ chức mà Marcus Junius|Jack Kilby làm việc|Michelle Akers sinh ra|"
                             r"đạo diễn hợp tác với|có nội dung nói về gì|sáng lập của|thành lập của|"
                             r"tập đoàn ký hợp đồng với ca sĩ ca khúc|Bây Spice|đã từng đứng thứ|vùng cao ở đâu", re.I)


def verified_pair(q, a, titles, parts, evidence, indices):
    """Verify either an age comparison or a literal bridge and its answer span."""
    if match := AGE.fullmatch(q):
        x, relation, y = match.groups()
        if {x, y} != set(titles):
            return None
        years = []
        for t in (x, y):
            if 0 not in indices[t]:
                return None
            birth = BIRTH.search(evidence[t][indices[t].index(0)])
            if not birth:
                return None
            years.append(int(next(g for g in birth.groups() if g)))
        if years[0] == years[1]:
            return None
        correct = years[0] < years[1] if relation == "lớn" else years[0] > years[1]
        if a == ("đúng" if correct else "không"):
            return [x, y], "birth_year_comparison"
        return None
    akey, qkey = " " + words_key(a) + " ", " " + words_key(q) + " "
    for root, bridge in (titles, titles[::-1]):
        bk = " " + words_key(bridge) + " "
        if birth_q := BIRTH_Q.fullmatch(q):
            if (" " + words_key(root) + " " in qkey and bk not in qkey and 0 in indices[bridge]
                    and any(bk in " " + words_key(sent) + " " for sent in evidence[root])):
                birth = BIRTH.search(evidence[bridge][indices[bridge].index(0)])
                if birth:
                    year = next(g for g in birth.groups() if g)
                    if a == ("đúng" if year == birth_q[2] else "không"):
                        return [root, bridge], "bridge_birth_year"
            continue
        if ((" " + words_key(root) + " ") in qkey and bk not in qkey and akey not in qkey
                and any(bk in (" " + words_key(sent) + " ") for sent in evidence[root])
                and akey not in (" " + words_key(parts[root]) + " ")
                and any(re.search(r"(?<!\w)" + re.escape(a) + r"(?!\w)", sent, re.I)
                        for sent in evidence[bridge])):
            return [root, bridge], "extractive_bridge"
    return None


QUESTION_EDITS = dict(line.split("\t", 1) for line in Path(__file__).with_name("vimqa_question_edits.tsv").read_text("utf-8").splitlines())


@lru_cache(maxsize=1)
def reviewed_bridges():
    path = Path(__file__).with_name("vimqa_reviewed_bridges.tsv")
    return {key: values for key, *values in (line.split("\t") for line in path.read_text("utf-8").splitlines())}


def vimqa_row(raw, counts=None):
    """Resolve all annotated sentence offsets before constructing a prompt."""
    def reject(reason):
        if counts is not None:
            counts[reason] += 1
        return None

    q, a = (normalize_text(raw[k]).strip() for k in ("question", "answer"))
    review = reviewed_bridges().get(raw["id"])
    q = review[-1] if review else QUESTION_EDITS.get(raw["id"], q)
    q = re.sub(r"\balbum\b", "đĩa nhạc", q)
    if not review and a.casefold() in {"đúng", "không", "sai", "có"} and not AGE.fullmatch(q) and not BIRTH_Q.fullmatch(q):
        return reject("unsupported_boolean")
    if (not q.endswith("?") or STALE_OR_BROKEN.search(q)
            or re.search(r"^Ai .* (?:năm nào|ở đâu)|diễn cặp .* là một vũ công sân khấu kịch nào|series tiểu thuyết|đang (?:chơi|thi đấu)|có dân số bao nhiêu|trong Nghị viện Châu Âu|\.\w{2,}[^.]", q)
            or not vietnamese(q) or noisy(q) or not a or noisy(a) or len(a.split()) > 20):
        return reject("question_or_answer_hygiene")
    facts, ctx = raw["supporting_facts"], raw["context"]
    titles = list(dict.fromkeys(facts["title"]))
    if (len(titles) != 2 or len(set(map(article_key, titles))) != 2
            or any(ctx["title"].count(t) != 1 or noisy(t) for t in titles)):
        return reject("invalid_titles")
    if article_split(titles[0]) != article_split(titles[1]):
        return reject("cross_split_titles")
    parts, evidence, indices, originals = {}, {}, {}, {}
    for t in titles:
        raw_sents = [normalize_text(s).strip() for s in ctx["sentences"][ctx["title"].index(t)]]
        originals[t] = passage_digest(" ".join(raw_sents))
        sents = [re.sub(r"\balbum\b", "đĩa nhạc", GLOSS.sub("", s).replace("thạc sĩ (Master)", "thạc sĩ")) for s in raw_sents]
        ids = [i for title, i in zip(facts["title"], facts["sent_id"], strict=True) if title == t]
        if not ids or any(i < 0 or i >= len(sents) for i in ids):
            return reject("invalid_annotation")
        if stub_reason(t, raw_sents[0]):
            return reject("stub")
        # Keep the lead for referents, plus every annotated sentence in source
        # order. Unused distractors have no bearing on a two-hop proof.
        first_cited = sents[min(ids)]
        intro = re.sub(r"^(?:(?:Vào |Đến )?[Nn]ăm \d{4}|Ngày \d{1,2} tháng \d{1,2} năm \d{4}), ", "", first_cited)
        anchored = words_key(intro).startswith(article_key(t) + " ")
        offsets = set(ids) if anchored else {0, *ids}
        included = [sents[i] for i in sorted(offsets)]
        if any(not s or not vietnamese(s) or noisy(s) or not s.endswith((".", "!", "?", '.”', '."'))
               for s in included):
            return reject("evidence_hygiene")
        parts[t] = " ".join(included)
        evidence[t] = [sents[i] for i in ids]
        indices[t] = ids
    if review:
        root, bridge, label, span, _ = review
        if (set(titles) != {root, bridge} or a != label
                or not any(" " + article_key(bridge) + " " in " " + words_key(sent) + " " for sent in evidence[root])
                or not any(span.casefold() in sent.casefold() for sent in evidence[bridge])):
            return reject("unproven_two_hop")
        result = [root, bridge], "reviewed_bridge"
    else:
        result = verified_pair(q, a, titles, parts, evidence, indices)
    if not result:
        return reject("unproven_two_hop")
    if counts is not None:
        counts["verified"] += 1
    ordered, kind = result
    if kind == "birth_year_comparison":
        # These original questions need precisely two dates. Project each
        # proven year from its annotated lead so unrelated club memberships and
        # job titles in dated biographies do not become training assertions.
        for t in ordered:
            match = BIRTH.search(evidence[t][indices[t].index(0)])
            year = next(g for g in match.groups() if g)
            parts[t] = f"{t} sinh năm {year}."
    prompt = "\n\n".join(f"{t}\n{parts[t]}" for t in ordered) + "\n\n" + q
    return {"source": VIMQA, "source_split": "train", "source_id": raw["id"],
            "family_id": "vimqa:" + raw["id"], "titles": ordered, "reasoning": kind,
            "source_passage_sha256": [originals[t] for t in ordered],
            "supporting_sent_ids": [indices[t] for t in ordered], "topic": "multi_hop",
            "split": article_split(ordered[0]), "domain_tag": TAG, "messages": messages(prompt, a)}


def titles_of(row):
    return row["titles"] if row["source"] == VIMQA else [row["title"]]


def passages_of(row):
    if row["source"] == WIKI:
        return [m["content"] for m in row["messages"] if m["role"] == "assistant"]
    return [part.split("\n", 1)[1] for part in row["messages"][0]["content"].split("\n\n")[:-1]]


def passage_digest(text):
    return sha256(words_key(text).encode()).hexdigest()


def passage_keys(row):
    keys = {passage_digest(t) for t in passages_of(row)}
    if row["source"] == WIKI:
        keys.add(row["source_lead_sha256"])
    else:
        keys.update(row["source_passage_sha256"])
    return keys


def bench_hit(row, hit):
    turns = [m["content"] for m in row["messages"]]
    q = turns[0]
    texts = [*titles_of(row), *turns, " ".join(turns)]
    if row["source"] == VIMQA:
        texts.extend([q.rsplit("\n\n", 1)[1], *passages_of(row)])
    return any(hit(t) for t in texts) or any(HELD_OUT.search(words_key(t)) for t in texts)


def load_candidates(vpath, hit):
    concepts = core_concepts()
    prior = [r for f in ("vn_wiki_fact_qa_v1.jsonl", "eval_vn_wiki_fact_qa_v1.jsonl")
             for r in read_rows(OUT / f)]
    prior_ids = {r["page_id"] for r in prior}
    blocked = {article_key(r["title"]) for r in prior}
    pools = defaultdict(list)
    scanned = Counter()
    for path in SHARDS:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=512, columns=["page_id", "title", "text", "n_links"]):
            scanned[WIKI] += batch.num_rows
            for pid, title, text, links in zip(*(c.to_pylist() for c in batch.columns)):
                if not title or pid is None:
                    continue
                title = normalize_text(title).strip()
                if stable_bucket(f"wiki:{pid}:{title}") < 25:
                    blocked.add(article_key(title))
                    continue
                if title not in concepts or pid in prior_ids or not text:
                    continue
                lead = normalize_text(text.lstrip().partition("\n")[0]).strip()
                row = wiki_row(pid, title, text, path.name, concepts)
                if row and not hit(lead) and not HELD_OUT.search(words_key(lead)):
                    pools[row["split"], row["topic"]].append((-links, row))
    vim_counts = Counter()
    for batch in pq.ParquetFile(vpath).iter_batches(batch_size=128):
        scanned[VIMQA] += batch.num_rows
        for raw in batch.to_pylist():
            row = vimqa_row(raw, vim_counts)
            if row:
                pools[row["split"], "multi_hop"].append((0, row))
    return pools, blocked, prior_ids, scanned, vim_counts


def rank(pair):
    links, row = pair
    return len(row["messages"]) != 4, links, stable_bucket(row["family_id"], 2**64), row["family_id"]


def select(pools, blocked, tok, hit, vim_counts):
    output = defaultdict(list)
    seen_questions, seen_families, seen_evidence = set(), set(), set()
    passages = defaultdict(set)
    for split in ("eval", "train"):
        groups = {topic: iter(sorted(pool, key=rank)) for (s, topic), pool in pools.items() if s == split}
        # Exhaust verified ViMQA first, then balance the remaining STEM places.
        cycle = ["multi_hop"] * (len(pools.get((split, "multi_hop"), ())) + 1) + sorted(set(groups) - {"multi_hop"})
        while len(output[split]) < TARGET[split]:
            before = len(output[split])
            for topic in cycle:
                for _, row in groups.get(topic, ()):
                    q = words_key(row["messages"][0]["content"].rsplit("\n\n", 1)[-1])
                    pkeys = passage_keys(row)
                    evidence_key = (tuple(sorted(pkeys)), words_key(row["messages"][1]["content"]))
                    if any(bad_prose(m["content"]) for m in row["messages"]):
                        reason = "rendered_hygiene"
                    elif any(stub_reason("", t) for t in passages_of(row)):
                        reason = "emitted_stub"
                    elif any(article_key(t) in blocked for t in titles_of(row)):
                        reason = "excluded_title"
                    elif row["family_id"] in seen_families or q in seen_questions or evidence_key in seen_evidence:
                        reason = "duplicate"
                    elif pkeys & passages["eval" if split == "train" else "train"]:
                        reason = "cross_split_passage"
                    elif bench_hit(row, hit):
                        reason = "benchmark"
                    else:
                        enc = encode_multiturn_sft(tok, row["messages"], max_len=768)
                        reason = "length" if enc is None or len(enc[0]) > 768 else None
                    if row["source"] == VIMQA:
                        vim_counts[reason or ("retained_" + split)] += 1
                    if reason:
                        continue
                    seen_families.add(row["family_id"])
                    seen_questions.add(q)
                    seen_evidence.add(evidence_key)
                    passages[split].update(pkeys)
                    output[split].append(row)
                    break
                if len(output[split]) == TARGET[split]:
                    break
            if len(output[split]) == before:
                raise ValueError(f"Only {before} qualified rows for {split}")
        output[split].sort(key=lambda r: (stable_bucket("order:" + r["family_id"], 2**64), r["family_id"]))
    return output


def verify_sources(rows, vpath):
    """Resolve emitted IDs against raw inputs, including every cited sentence offset."""
    concepts = core_concepts()
    wiki, vim = defaultdict(dict), {}
    for r in rows:
        if r["source"] == WIKI:
            wiki[r["shard"]][r["page_id"]] = r
        else:
            vim[r["source_id"]] = r
    for path in SHARDS:
        pending = wiki[path.name]
        for batch in pq.ParquetFile(path).iter_batches(batch_size=512, columns=["page_id", "title", "text"]):
            for i, pid in enumerate(batch.column(0).to_pylist()):
                if pid in pending:
                    title = normalize_text(batch.column(1)[i].as_py()).strip()
                    text = batch.column(2)[i].as_py()
                    row = pending.pop(pid)
                    if (wiki_row(pid, title, text, path.name, concepts) != row
                            or any(a not in normalize_text(text) for a in passages_of(row))
                            or stable_bucket(f"wiki:{pid}:{title}") < 25):
                        raise ValueError(f"Wiki source mismatch for {pid}")
        if pending:
            raise ValueError(f"Unresolved IDs in {path.name}")
    for batch in pq.ParquetFile(vpath).iter_batches(batch_size=128):
        for raw in batch.to_pylist():
            if raw["id"] in vim and vimqa_row(raw) != vim.pop(raw["id"]):
                raise ValueError(f"ViMQA evidence mismatch for {raw['id']}")
    if vim:
        raise ValueError("Unresolved ViMQA IDs")


def audit(stage, tok, hit, blocked, prior_ids, vpath):
    articles, passages, families, evidence_keys = defaultdict(set), defaultdict(set), set(), set()
    all_rows, splits = [], {}
    checks = Counter(dict.fromkeys(("stub_hits", "prose_filter_hits", "frozen_overlap_rows", "ai_slop_pattern_hits", "encoding_drops",
                                    "blocked_article_hits", "prior_page_id_hits"), 0))
    for split, filename in FILES.items():
        rows = read_rows(stage / filename)
        if len(rows) != TARGET[split]:
            raise ValueError(f"Wrong {split} size")
        lengths = []
        for row in rows:
            titles = titles_of(row)
            if (row["family_id"] in families or row["domain_tag"] != TAG or row["split"] != split
                    or any(article_split(t) != split for t in titles)):
                raise ValueError(f"Invalid split or duplicate ID: {row['family_id']}")
            families.add(row["family_id"])
            keys = {article_key(t) for t in titles}
            articles[split].update(keys)
            pkeys = passage_keys(row)
            passages[split].update(pkeys)
            evidence = (tuple(sorted(pkeys)), words_key(row["messages"][1]["content"]))
            if evidence in evidence_keys:
                raise ValueError("Duplicate evidence and answer")
            evidence_keys.add(evidence)
            checks["stub_hits"] += any(stub_reason("", t) for t in (*titles, *passages_of(row)))
            checks["prose_filter_hits"] += any(bad_prose(m["content"]) for m in row["messages"])
            checks["blocked_article_hits"] += bool(keys & blocked)
            checks["prior_page_id_hits"] += row.get("page_id") in prior_ids
            checks["frozen_overlap_rows"] += bool(bench_hit(row, hit))
            checks["ai_slop_pattern_hits"] += sum(vietnamese_ai_slop_hits(m["content"]) for m in row["messages"])
            enc = encode_multiturn_sft(tok, row["messages"], max_len=768)
            if enc is None or len(enc[0]) > 768 or enc[0][-2:] != [tok.token_to_id("<|end|>"), tok.token_to_id("<eos>")]:
                checks["encoding_drops"] += 1
            else:
                lengths.append(len(enc[0]))
        topics = Counter(r["topic"] for r in rows)
        if set(topics) != set(core_concepts().values()) | {"multi_hop"}:
            raise ValueError(f"Missing science field or multi-hop examples in {split}")
        splits[split] = {"file": filename, "rows": len(rows), "topics": dict(sorted(topics.items())),
                         "two_turn_rows": sum(len(r["messages"]) == 4 for r in rows),
                         "vimqa_verification": dict(Counter(r["reasoning"] for r in rows if r["source"] == VIMQA)),
                         "articles": len(articles[split]), "distinct_passage_fingerprints": len(passages[split]),
                         "max_serialized_tokens": max(lengths), "sha256": digest(stage / filename)}
        all_rows.extend(rows)
    checks["train_eval_article_overlap"] = len(articles["train"] & articles["eval"])
    checks["train_eval_passage_overlap"] = len(passages["train"] & passages["eval"])
    if any(checks.values()):
        raise ValueError(dict(checks))
    verify_sources(all_rows, vpath)
    return splits, {**checks, "rows_resolved_to_source": len(all_rows)}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    vpath = vimqa_file()
    tok = Tokenizer.from_file(str(TOKENIZER))
    hit, frozen_counts = frozen_checker()
    pools, blocked, prior_ids, scanned, vim_counts = load_candidates(vpath, hit)
    raw_filters = dict(vim_counts)
    selection = Counter()
    rows = select(pools, blocked, tok, hit, selection)
    if sum(raw_filters.values()) != scanned[VIMQA] or sum(selection.values()) != raw_filters["verified"]:
        raise ValueError("Unaccounted ViMQA input or candidate")
    with TemporaryDirectory(dir=OUT) as tmp:
        stage = Path(tmp)
        for split, filename in FILES.items():
            with (stage / filename).open("w", encoding="utf-8", newline="\n") as stream:
                for row in rows[split]:
                    print(json.dumps(row, ensure_ascii=False), file=stream)
        splits, checks = audit(stage, tok, hit, blocked, prior_ids, vpath)
        manifest = {"dataset": VERSION, "scanned": scanned, "vimqa_train_url": URL,
                    "vimqa_first_result": raw_filters, "vimqa_selection": dict(selection), "vimqa_sha256": TRAIN_SHA, "vimqa_license": "CC-BY-NC-SA-4.0",
                    "wiki_shard_sha256": {p.name: digest(p) for p in SHARDS}, "prior_wiki_page_ids_excluded": len(prior_ids),
                    "scouted": {"taidng/UIT-ViQuAD2.0": "Excluded: train ID 0047-0005-0001 embeds an English example sentence; 0007-0002-0001 ends at a colon before the quoted content."},
                    "tokenizer": TOKENIZER.parent.name, "tokenizer_sha256": digest(TOKENIZER), "max_len": 768,
                    "frozen_prompt_counts": frozen_counts, "splits": splits, "audit": checks}
        report = json.dumps(manifest, ensure_ascii=False, indent=2)
        manifest_name = VERSION + "_manifest.json"
        (stage / manifest_name).write_bytes((report + "\n").encode())
        for name in [*FILES.values(), manifest_name]:
            (stage / name).replace(OUT / name)
    print(report)
    for row in random.Random(160).sample(rows["train"], 6):
        print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
