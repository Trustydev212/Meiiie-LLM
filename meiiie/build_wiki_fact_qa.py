"""Mine extractive Vietnamese Q&A from the nine local viet_wiki_clean shards."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import re
import sys
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq

from meiiie.build_sft_data import overlaps_eval
from tokenizers import Tokenizer

from meiiie.build_sft_v6 import TOKENIZER, frozen_suite
from meiiie.chat_format import encode_multiturn_sft
from meiiie.wiki_curation import NOISE, answer_from_lead, bad_prose, clean_lead, followup, rich_paragraphs, stub_reason
from meiiie.data_clean import normalize_text
from meiiie.eval_vn import vietnamese_ai_slop_hits
from meiiie.pack_midtrain import stable_bucket


ASSETS = Path(__file__).resolve().parents[1] / "assets"
CACHE = ASSETS / "hf_cache" / "viet_wiki_clean"
OUT = ASSETS / "astra_curriculum"
VERSION = "vn_wiki_fact_qa_v1"
PRIORITY_TOPICS = dict(line.split("\t") for line in Path(__file__).with_name("wiki_vietnamese_topics.tsv").read_text("utf-8").splitlines())
FILES = {"train": VERSION + ".jsonl", "eval": "eval_" + VERSION + ".jsonl"}
TARGETS = {"train": 1000, "eval": 100}
COLUMNS = ["page_id", "title", "text", "char_len", "n_links"]
QUESTIONS = {
    "vn_literature": ("Bạn giới thiệu đôi nét về {title} được không?", "Mình muốn tìm hiểu về {title}."),
    "vn_culture": ("Kể cho mình nghe về {title} nhé.", "{title} có gì đáng chú ý?"),
    "vn_history": ("Kể cho mình nghe về {title} nhé.", "Mình muốn biết thêm về {title}."),
    "vn_landforms": ("Bạn kể đôi nét về {title} nhé.", "Bạn biết gì về {title}?"),
    "vn_places": ("Bạn biết gì về {title}?", "Bạn giới thiệu đôi nét về {title} được không?"),
    "vn_society": ("Bạn biết gì về {title}?", "Mình muốn tìm hiểu về {title}."),
}
HELD_OUT = re.compile(
    r"\b(?:làng|tắt đèn|sông hương|lý thái tổ|lý công uẩn|qua đèo ngang|số đỏ|"
    r"fansipan|phan ?[xs]i ?(?:păng|phăng|pãng)|trường sa|hoàng sa|sông hồng)\b"
)
VN = re.compile(
    r"\b(?:việt nam|người việt|đại việt|đại nam|bắc bộ|trung bộ|nam bộ|tây nguyên|"
    r"nam kỳ|bắc kỳ|hà nội|huế|sài gòn|thành phố hồ chí minh|quảng ninh|hải phòng|"
    r"ninh bình|thanh hóa|nghệ an|hà tĩnh|quảng bình|quảng trị|quảng nam|đà nẵng|"
    r"quảng ngãi|khánh hòa|bình định|phú yên|lâm đồng|cần thơ|cà mau|đồng nai|"
    r"(?<!thái )bình dương|tiền giang|vĩnh long|kiên giang|đồng tháp|sơn la|điện biên|cao bằng|"
    r"nhà (?:đinh|lý(?! (?:luận|thuyết))|trần|lê|nguyễn)|triều nguyễn|chúa (?:trịnh|nguyễn))\b"
)
VN_NAME = re.compile(r"\b(?:Nguyễn|Trần|Lê|Phạm|Phan|Huỳnh|Đặng|Đỗ|Ngô|Vũ|Võ|Bùi|Trịnh|Đinh|Đoàn|Hoàng) [A-ZÀ-Ỹ]\w+")
LAND = r"(?:con |dòng )?sông|(?:dãy |ngọn )?núi|cao nguyên|(?:hòn |quần |bán )?đảo|vịnh|đồng bằng|vườn quốc gia|hồ(?: chứa| nước)?|suối|thác nước|hang động"
TOPICS = {
    "vn_literature": r"nhà (?:văn|thơ|báo|nghiên cứu văn học)|thi sĩ|thi hào|tác (?:giả|phẩm văn học)|tập (?:thơ|truyện)|bài (?:thơ|cáo|hịch|văn)|nhà (?:biên kịch|phê bình văn học|dịch thuật)|tác phẩm|bộ (?:tiểu thuyết|truyện tranh)|tiểu thuyết|truyện (?:ngắn|dài|thơ|dân gian)|thể thơ|bút danh|hồi ký|trường ca",
    "vn_culture": r"lễ hội|di (?:tích|sản)|loại hình nghệ thuật|nhạc cụ|(?:ngôi )?(?:đền|đình|chùa|tháp)|quần thể di tích|công trình kiến trúc|tín ngưỡng|món ăn|thể loại (?:nhạc|âm nhạc)|làn điệu|bảo tàng|nhạc sĩ|nghệ nhân|ca sĩ|bài hát|ca khúc|bộ phim|nhà hát|nghệ sĩ|nhạc công|đạo diễn|diễn viên|loại hình sân khấu",
    "vn_history": r"cuộc (?:khởi nghĩa|nổi dậy|cải cách|kháng chiến)|triều đại|vương triều|hoàng đế|(?:vị )?vua|danh (?:tướng|nhân)|tướng lĩnh|nhà (?:cách mạng|sử học|chính trị)|chính khách|quan (?:lại|đại thần)|phong trào|kinh đô|chiến thắng|trận (?:đánh|chiến)|nhà hoạt động|chính trị gia|sự kiện lịch sử|nhân vật lịch sử|vị tướng|tướng (?:lĩnh|quân)|võ tướng|sĩ quan",
    "vn_landforms": LAND,
    "vn_places": r"tỉnh(?: lỵ)?|thành phố|thủ đô",
    "vn_society": r"nhà (?:khoa học|giáo dục|toán học|vật lý|hóa học|sinh học|khảo cổ|ngôn ngữ học)|họa sĩ|hoạ sĩ|nhạc sĩ|nhà soạn nhạc|đạo diễn|kiến trúc sư|nhà điêu khắc|trường đại học|viện nghiên cứu|bác sĩ|giáo sư|nhà giáo",

}
TOPICS = {k: re.compile(r"(?:" + v + r")\b") for k, v in TOPICS.items()}
COPULA = re.compile(r"\blà (?:một trong (?:số )?)?(?:(?:một|các|những) )?")


def words_key(text):
    return " ".join(re.findall(r"[^\W_]+", normalize_text(text).casefold()))


def short_prompt_titles(frozen):
    # overlaps_eval's reverse containment starts at 18 characters.
    keys = set()
    for prompt in frozen:
        tokens = words_key(prompt).split()
        for i in range(len(tokens)):
            for j in range(i + 1, len(tokens) + 1):
                phrase = " ".join(tokens[i:j])
                if len(phrase) >= 18:
                    break
                keys.add(phrase)
    return keys


def topic_for(answer, title="", context=""):
    low = answer.casefold()
    if re.search(r"\b(?:đương (?:nhiệm|kim)|hiện (?:nay|là|đang|giữ|vẫn))\b", low):
        return None
    first = re.split(r"[.!?](?: |$)", low, maxsplit=1)[0]
    match = COPULA.search(first)
    if not match:
        return None
    definitions = [first[match.end():]]
    person = re.search(r"\blà (?:một |vị )?(?:quan|tướng|vua|hoàng đế|nhà văn|nhà thơ|nghệ sĩ|họa sĩ|chính khách)\b", first)
    definitions.extend(first[m.end():] for m in COPULA.finditer(first, match.end())
                       if first[:m.start()].rstrip().endswith(","))
    local = VN.search(low) or VN_NAME.match(title or answer)
    if not local:
        # A short lead may identify the subject's home in its second sentence.
        local = re.search(r"\b(?:của Việt Nam|người Việt Nam|tại Việt Nam|của người Việt|miền (?:Bắc|Trung|Nam) Việt Nam)\b", context)
    if not local:
        return None
    for topic, pattern in TOPICS.items():
        if topic == "vn_landforms" and (person or re.search(r"\bhồ (?:sơ|sĩ|chí minh)\b", low)):
            continue
        if any(pattern.match(d) for d in definitions):
            return topic
    return None


def article_dialogue(pid, title, text):
    if not text or len(text.strip()) < 3500:
        return None
    lead = normalize_text(text.lstrip().partition("\n")[0]).strip()
    subject = title.partition(" (")[0].partition(",")[0]
    priority = PRIORITY_TOPICS.get(title)
    if not subject or stub_reason(title, lead):
        return None
    starts = lead.casefold().startswith(subject.casefold()) and not lead[len(subject):len(subject)+1].isalnum()
    if not starts and not (priority and subject.casefold() in lead[:160].casefold()):
        return None
    text_lead = lead.replace(subject + ", là ", subject + " là ", 1) if starts else lead
    answer = answer_from_lead(text_lead) or answer_from_lead(text_lead, min_words=13)
    if not answer or bad_prose(answer):
        return None
    topic = priority or topic_for(answer, title, lead[:650])
    if (topic == "vn_history" and re.search(r"(?:tỉnh ủy|tỉnh uỷ|tỉnh đoàn|hội đồng nhân dân tỉnh)", answer, re.I)
            and not re.search(r"bộ trưởng|bộ chính trị|thủ tướng|chủ tịch nước|kháng chiến|khởi nghĩa", answer, re.I)):
        return None
    if not topic and VN.search(lead[:650].casefold()):
        if re.match(r"^(?:Chùa|Đền|Đình|Tháp|Lăng|Nhà thờ|Cầu|Bảo tàng|Khu di tích|Lễ hội|Nghệ thuật|Nhà hát) ", title):
            topic = "vn_culture"
        elif re.match(r"^(?:Sông|Núi|Vườn quốc gia|Đèo|Vịnh|Hang|Thác|Đảo|Bán đảo|Khu dự trữ sinh quyển) ", title):
            topic = "vn_landforms"
        elif re.match(r"^(?:Trận|Chiến dịch|Khởi nghĩa|Kháng chiến|Phong trào|Hiệp định|Hội nghị) ", title):
            topic = "vn_history"
    if not topic:
        return None
    if topic in {"vn_places", "vn_landforms"} and not re.search(r"\b(?:nằm|chảy|giáp|tọa lạc|toạ lạc|địa hình|địa phận|dài|rộng|cao|địa bàn|thuộc|bắt nguồn|được thành lập|quốc gia)\b", answer, re.I):
        return None
    rich = rich_paragraphs(text)
    if not rich:
        return None
    second = rich[2]
    follow = followup(second, answer, title, topic)
    if (topic == "vn_landforms" and len(answer.split()) < 22 and not follow
            and re.search(r"\b(?:thuộc|nằm ở) (?:xã|huyện|phường|tỉnh)\b", answer, re.I)):
        return None
    return topic, answer, lead, follow


def candidates():
    pools = defaultdict(list)
    reserved = {words_key(t.partition(" (")[0]) for t in
                (ASSETS / "literature_sources/wiki_titles.txt").read_text(encoding="utf-8").splitlines()}
    scanned = 0
    for n in range(1, 10):
        shard = CACHE / f"viet_wiki_part_{n:03}.parquet"
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=512, columns=COLUMNS):
            scanned += batch.num_rows
            for pid, raw_title, text, chars, links in zip(*(c.to_pylist() for c in batch.columns)):
                if pid is None or not text or not raw_title or len(text) < 3500 or (links or 0) < 15:
                    continue
                title = normalize_text(raw_title).strip()
                if (not title or len(title) > 90 or NOISE.search(title)
                        or title.startswith(("Danh sách", "Niên biểu"))
                        or words_key(title.partition(" (")[0]) in reserved
                        or stable_bucket(f"wiki:{pid}:{title}", 1000) < 25):
                    continue
                split = "eval" if stable_bucket(str(pid), 1000) < 100 else "train"
                candidate = article_dialogue(pid, title, text)
                if candidate:
                    topic, answer, lead, follow = candidate
                    # Select historical events and dynasties before general officeholder bios.
                    officeholder = topic == "vn_history" and bool(re.search(
                        r"\blà (?:một )?(?:chính khách|tướng lĩnh|nhà chính trị)\b", answer, re.I
                    ))
                    pools[split, topic].append((
                        (title not in PRIORITY_TOPICS, officeholder, -links), pid, title, answer, lead, shard.name, follow
                    ))
    return scanned, pools


def question_for(pid, title, topic, answer):
    name, _, qualifier = title.partition(" (")
    kind = qualifier.removesuffix(")")
    if kind in {"phim", "phim truyền hình", "phim điện ảnh", "nhà thơ", "nhà văn", "nhạc sĩ", "họa sĩ", "diễn viên", "đạo diễn"}:
        display = kind + " " + name
    elif re.fullmatch(r"sinh (?:năm )?\d{4}", kind):
        display = f"{name}, sinh năm {kind[-4:]},"
    else:
        display = title
    if re.search(r"\b(?:tọa lạc|toạ lạc) tại số \d", answer):
        return f"Địa chỉ của {name} ở đâu?"
    if name.startswith("Cầu ") and "bắc qua sông" in answer:
        return f"{name} bắc qua sông nào?"
    if stable_bucket(f"detail:{pid}", 2) == 0:
        if "bút danh" in answer and topic == "vn_literature" and display == name:
            return f"{name} từng viết dưới bút danh nào?"
        if re.search(r"\blà (?:một )?(?:nhà văn|nhà thơ|nhà khoa học|họa sĩ|nhạc sĩ|nghệ sĩ|kiến trúc sư)\b", answer, re.I):
            return f"{name} hoạt động trong lĩnh vực nào?"
        if topic == "vn_landforms" and re.search(r"\b(?:nằm ở|chảy qua|thuộc địa phận|nằm trên địa bàn)\b", answer, re.I):
            return f"{name} nằm ở đâu?"
    q = QUESTIONS[topic][stable_bucket(str(pid), len(QUESTIONS[topic]))].format(title=display)
    q = q.replace(",.", ".").replace(",?", "?")
    return q[0].upper() + q[1:]


def select(pools, frozen, tok):
    short_titles = short_prompt_titles(frozen)
    used_ids, used_titles, used_answers = set(), set(), set()
    rows = defaultdict(list)
    for split, target in TARGETS.items():
        # Round robin across subjects using the notability ranking within each.
        ranked = {want: [(topic, iter(sorted(r for r in pool if bool(r[-1]) == want)))
                         for (s, topic), pool in sorted(pools.items()) if s == split] for want in (False, True)}
        n_follow = 0
        preferred = round(target * 0.35)
        while len(rows[split]) < target:
            before = len(rows[split])
            want = n_follow < preferred
            for topic, pool in ranked[want]:
                for _, pid, title, answer, lead, shard, follow in pool:
                    key = words_key(title)
                    subject_key = words_key(title.split(" (")[0].split(",")[0])
                    akeys = {words_key(t) for t in [answer, *(m["content"] for m in follow if m["role"] == "assistant")]}
                    question = question_for(pid, title, topic, answer)
                    messages = [{"role": "user", "content": question}, {"role": "assistant", "content": answer}, *follow]
                    texts = [m["content"] for m in messages]
                    enc = encode_multiturn_sft(tok, messages, max_len=768)
                    if (pid in used_ids or key in used_titles or akeys & used_answers
                            or key in short_titles or subject_key in short_titles
                            or HELD_OUT.search(key) or HELD_OUT.search(words_key(lead))
                            or any(HELD_OUT.search(words_key(t)) or bad_prose(t) for t in texts)
                            or enc is None or len(enc[0]) > 768
                            or any(overlaps_eval(t, frozen) for t in
                                   (title, subject_key, lead, *texts, " ".join(texts)))):
                        continue
                    n_follow += bool(follow)
                    used_ids.add(pid)
                    used_titles.add(key)
                    used_answers.update(akeys)
                    rows[split].append({
                        "source": "viet_wiki_clean", "family_id": f"wiki:{pid}", "page_id": pid,
                        "shard": shard, "title": title, "topic": topic,
                        "split": split, "domain_tag": "<|hoithoai|>",
                        "messages": messages,
                    })
                    break
                if len(rows[split]) == target or (want and n_follow == preferred):
                    break
            if len(rows[split]) == before:
                if want and n_follow >= target * 0.30:
                    preferred = n_follow
                    continue
                raise ValueError(f"Only {before} eligible {split} articles for target {target}")
        rows[split].sort(key=lambda row: (stable_bucket(f"order:{row['page_id']}", 2**64), row["page_id"]))
    return rows


def audit(stage, frozen, tok):
    """Reopen the JSONL and resolve every saved ID back to its source paragraph."""
    by_shard = defaultdict(dict)
    ids, titles, answers = set(), set(), set()
    short_titles = short_prompt_titles(frozen)
    counts = Counter()
    for split, filename in FILES.items():
        lines = (stage / filename).read_text(encoding="utf-8").splitlines()
        if len(lines) != TARGETS[split]:
            raise ValueError(f"Wrong {split} row count")
        for line in lines:
            row = json.loads(line)
            pid, title = row["page_id"], row["title"]
            texts = [m["content"] for m in row["messages"]]
            question, answer = texts[:2]
            if (row["domain_tag"] != "<|hoithoai|>" or row["split"] != split
                    or [m["role"] for m in row["messages"]] not in (["user", "assistant"], ["user", "assistant"] * 2)
                    or (split == "eval") != (stable_bucket(str(pid)) < 100)):
                raise ValueError(f"Bad chat format or split for {pid}")
            counts["duplicate_page_ids"] += pid in ids
            counts["duplicate_titles"] += words_key(title) in titles
            keys = {words_key(a) for a in texts[1::2]}
            counts["duplicate_answers"] += bool(keys & answers)
            ids.add(pid)
            titles.add(words_key(title))
            answers.update(keys)
            by_shard[row["shard"]][pid] = row
            counts["ai_slop_hits"] += sum(vietnamese_ai_slop_hits(t) for t in texts)
            counts["prose_filter_hits"] += any(bad_prose(t) for t in texts)
            counts["stub_hits"] += any(stub_reason(title, t) for t in texts)
            enc = encode_multiturn_sft(tok, row["messages"], max_len=768)
            counts["encoding_drops"] += enc is None or len(enc[0]) > 768
            if (not 13 <= len(answer.split()) <= 85 or answer[-1] not in ".!?"
                    or NOISE.search(question) or NOISE.search(answer)):
                raise ValueError(f"Malformed question or answer for {pid}")
    verified = 0
    for shard, pending in by_shard.items():
        for batch in pq.ParquetFile(CACHE / shard).iter_batches(batch_size=1024, columns=COLUMNS):
            for index, pid in enumerate(batch.column(0).to_pylist()):
                if pid not in pending:
                    continue
                row = pending.pop(pid)
                title, text, chars, links = (batch.column(i)[index].as_py() for i in range(1, 5))
                title = normalize_text(title).strip()
                lead = normalize_text(text).strip().splitlines()[0]
                texts = [m["content"] for m in row["messages"]]
                a = texts[1]
                candidate = article_dialogue(pid, title, text)
                if (not candidate or candidate[3] != row["messages"][2:] or links < 15 or title != row["title"]
                        or a != candidate[1] or row["topic"] != candidate[0]
                        or texts[0] != question_for(pid, title, row["topic"], a)):
                    raise ValueError(f"Failed source verification for {shard}:{pid}")
                counts["midtrain_eval_articles"] += stable_bucket(f"wiki:{pid}:{title}") < 25
                counts["held_out_title_hits"] += bool(HELD_OUT.search(words_key(title))
                                                      or HELD_OUT.search(words_key(lead)))
                subject = words_key(title.split(" (")[0].split(",")[0])
                counts["frozen_overlap_rows"] += (
                    subject in short_titles or words_key(title) in short_titles
                    or any(overlaps_eval(t, frozen) for t in (title, subject, lead, *texts, " ".join(texts)))
                )
                verified += 1
        if pending:
            raise ValueError(f"Unresolved page IDs in {shard}: {list(pending)[:5]}")
    if any(counts.values()):
        raise ValueError(f"Corpus audit failed: {counts}")
    return {"source_leads_verified": verified, **counts}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    frozen, frozen_counts = frozen_suite()
    tok = Tokenizer.from_file(str(TOKENIZER))
    scanned, pools = candidates()
    rows = select(pools, frozen, tok)
    manifest = {"dataset": VERSION, "articles_scanned": scanned, "shards": 9,
                "frozen_prompt_counts": frozen_counts, "splits": {}}
    OUT.mkdir(exist_ok=True)
    # The curriculum directory is shared with other miners.
    report_path = OUT / VERSION / "manifest.json"
    report_path.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=OUT) as tmp:
        stage = Path(tmp)
        for split, filename in FILES.items():
            path = stage / filename
            with path.open("w", encoding="utf-8", newline="\n") as stream:
                for row in rows[split]:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            manifest["splits"][split] = {
                "file": filename, "rows": len(rows[split]),
                "two_turn_rows": sum(len(r["messages"]) == 4 for r in rows[split]),
                "topics": dict(sorted(Counter(r["topic"] for r in rows[split]).items())),
                "sha256": sha256(path.read_bytes()).hexdigest(),
            }
        manifest["audit"] = audit(stage, frozen, tok)
        report = json.dumps(manifest, ensure_ascii=False, indent=2)
        (stage / "manifest.json").write_bytes((report + "\n").encode())
        for filename in FILES.values():
            (stage / filename).replace(OUT / filename)
        (stage / "manifest.json").replace(report_path)
    print(report)
    for row in random.Random(160).sample(rows["train"], 6):
        print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
