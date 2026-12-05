"""Build the CPU-only RLVR curriculum from a closed list of TRAIN files."""
from collections import Counter
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
import json
import re

from meiiie import core_concept_checks as core
from meiiie import build_vn_multiturn_grounding as dialogue
from meiiie import build_multitask_rlvr as v1
from meiiie.build_vivid_bench import _save
from meiiie.build_vn_practical_writing import PLAN, SUMMARY, sentences
from meiiie.dedup_audit import file_sha256
from meiiie.deep_reasoning_check import check_math, solve_numeric
from meiiie.post_train import rlvr_prompt_text
from meiiie.prosody import rhyme_kind, syllables, tone_of
from meiiie.rlvr_isolation import audit_inputs
from meiiie.verifiers_vn import dispatch_rlvr_reward

DATA = v1.OUT / "rlvr_multitask_v2.jsonl"
MANIFEST = v1.OUT / "manifest_rlvr_multitask_v2.json"
PACKS = ("vn_deep_reasoning_v1", "vn_core_concepts_v1", "vn_multiturn_grounding_v1", "vn_practical_writing_v1")


def train_rows(pack):
    if pack not in PACKS:
        raise ValueError(pack)
    for row in v1.read_rows(v1.ASTRA / (pack + ".jsonl")):
        if row["split"] != "train" or row["source"] != pack:
            raise ValueError(f"Unexpected source in {pack}")
        yield row


def sourced(row, task, prompt, spec, reference, **extra):
    digest = sha256(json.dumps(row["messages"], ensure_ascii=False).encode()).hexdigest()
    return dict(task_type=task, prompt=prompt, spec=spec, reference=reference, family_id=row["family_id"],
                source=row["source"], source_turns_sha256=digest, **extra)


# The identified quantity is the last oracle value for these single-result
# exercises. Multi-result questions require an explicit, narrower instruction.
CORE_SINGLE = set("""molar mol percent linear complement crystals nucleus degree kib dilution middle heat order
    merge_levels perimeter parity mib tree water halves limiting scan triangle cycles pairs binary cache team join
    divides bundle alkane mod intersection mass_from_mol mix union ph""".split())

# Concrete details from the TRAIN checklists that an editor can request by name.
PLAN_TERMS = """tên giếng|sơ đồ|người trông giếng|đường gáy|bản duyệt|vạch không|bao|kim|bàn phím|trang nháp|
bánh phở|nước dùng|tranh|chữ ký|bến|bìa khô|mặt kính|bìa lót|người giữ xe|lưới|rau dập|sọt|vữa|ván|
mái|lá|lịch trực|ngày|mặt băng|tệp|diều|khung|sách|chổi|ngõ|người đứng đơn|phiếu hẹn|quầy|giờ tàu|
bảng|giấy hẹn|giờ hẹn|giờ khám|đường vòng|điểm hẹn|đường rải đá|người nhận|phong bì|mã|hạt|quả|
thẻ chợ|bản chụp|giấy thấm|cánh|tập ép|người duyệt|giàn|vỉ|kệ|từng bộ|van|vòi|bánh|tên lớp|
rơm|bát|thực đơn|khách|món|mảng tường|máy|gối kim|góc khăn|thêu|trưởng ca|sổ|ca|chai|nắp|đoạn kể|
bản chữ|phiếu|đĩa|mặt bàn|cuốn|thầy|trang|dây|mặt đàn|bản lời|bản|niêm phong|địa chỉ|lối đi|bầu rễ|
guốc|nền phẳng|cuống|vé|bãi bồi|đường chim bay|mốc|thanh kê""".replace("\n", "").split("|")


def numeric_rows():
    for row in train_rows(PACKS[0]):
        if row["pillar"] != "A" or row["task"] in {"jobs", "seats"}:
            continue
        check_math(row)
        q = row["messages"][0]["content"]
        value = solve_numeric(row["task"], q)[-1]
        instruction = "Ghi trị số, bỏ đơn vị."
        if row["task"] == "net_fee":
            instruction = "Ghi độ lớn của khoản lãi hoặc lỗ, bỏ đơn vị."
        yield sourced(row, "math", q + "\n" + instruction, {"answer": int(value), "tol": 0}, str(int(value)))
    for row in train_rows(PACKS[1]):
        if row["domain"] not in {"math", "chem", "computer"}:
            continue
        kind = row["lesson"]
        if kind not in CORE_SINGLE | {"route", "roots", "page", "ph_value", "unhex"}:
            continue
        core.check_row(row)
        q, answer = [m["content"] for m in row["messages"][:2]]
        values = core.numbers(answer)
        instruction = {
            "route": "Ghi thời gian ngắn nhất, tính bằng phút.",
            "roots": "Chỉ ghi số đo cạnh dài hơn (cm).",
            "page": "Chỉ ghi độ lệch tính bằng byte.",
            "ph_value": "Chỉ ghi trị số pH.",
            "unhex": "Chỉ ghi giá trị thập phân.",
        }.get(kind, "Chỉ ghi trị số.")
        value = Fraction(values[0] if kind == "route" else values[-1])
        number = Decimal(value.numerator) / Decimal(value.denominator)
        if Fraction(number) != value:
            continue
        gold = format(number, "f").replace(".", ",")
        yield sourced(row, "math", q + "\n" + instruction, {"answer": gold, "tol": 0}, gold)


def state_rows():
    catalog = dialogue.scenes()
    for row in train_rows(PACKS[2]):
        pillar = row["pillar"]
        if pillar not in "ABD":
            continue
        scene = catalog[row["family_id"]]
        state = dialogue.replay(row, scene)
        history = row["messages"]
        for end in range(3, len(history), 2):
            gold = history[end]["content"]
            pattern = scene.lines[end]
            keys = dialogue.SLOT.findall(pattern)
            required = [str(state[k]) for k in keys]
            if pillar == "B":
                if end != len(history) - 1:
                    continue
                stale, replacement = state["old"], state["new"]
                bad = gold.replace(replacement, stale)
            elif "g" in keys or "r" in keys:
                who = "g" if "g" in keys else "r"
                other = "r" if who == "g" else "g"
                if other in keys:
                    swapped = {**state, who: state[other], other: state[who]}
                    bad = pattern.format(**swapped)
                    # Bind the verb to the subject even when both names must appear.
                    relation = re.match(r".*?\{[gr]\}.*?\{[gr]\}", pattern)[0]
                    required.append(relation.format(**state))
                    stale = relation.format(**swapped)
                else:
                    stale = state[other]
                    bad = gold.replace(state[who], stale)
            else:
                # On a topic switch, answering the previous turn is the stale reply.
                bad = history[end-2]["content"]
                stale = next((str(state[k]) for k in dialogue.SLOT.findall(scene.lines[end-2])
                              if str(state[k]).casefold() not in gold.casefold()), bad.rstrip("."))
                if pillar == "D" and row["task"] in {"brief", "format"}:
                    required = [gold.rstrip(".")]
            if scene.task == "switch_count":
                required = [re.search(r"\d+ .+?(?=\.$)", gold)[0]]
            spec = dict(required_phrases=list(dict.fromkeys(required)), forbidden_phrases=[stale], max_sentences=1)
            if row["task"] == "format":
                spec["exact_label"] = gold
            yield sourced(row, "state_tracking", history[end-1]["content"], spec, gold,
                          messages=history[:end], stale_reply=bad, pillar=pillar)


def writing_rows():
    for row in train_rows(PACKS[3]):
        q, gold = (m["content"] for m in row["messages"][:2])
        if row["pillar"] == "D":
            title, shape, limit, ban = PLAN.fullmatch(q).groups()
            numbered = "4" in shape
            goal = re.sub(r"^(?:Ghi giúp tôi các việc cần làm để|Soạn danh sách để|Tôi muốn) ", "", title)
            marker = "Bốn bước, đánh số 1–4" if numbered else "Ba việc, mỗi việc một gạch đầu dòng"
            term = next(t for t in sorted(PLAN_TERMS, key=len, reverse=True) if re.search(rf"\b{t}\b", gold, re.I))
            prompt = (f"Muốn {goal} thì cần làm gì? {marker}. Giới hạn {limit} từ mỗi dòng. "
                      f"Dùng cụm “{term}”, tránh chữ “{ban}”.")
            spec = {"exact_numbered_items" if numbered else "exact_bullets": 4 if numbered else 3,
                    "max_words_per_bullet": int(limit), "forbidden_words": [ban], "required_keywords": [term]}
            yield sourced(row, "format", prompt, spec, gold)
        if row["pillar"] != "A":
            continue
        rule, source = q.split("\n\n")
        n, = [j for j, variants in enumerate(SUMMARY, 1) if rule in variants]
        facts = [s.removeprefix("- ") for s in gold.splitlines()] if n == 3 else sentences(gold)
        if not all(f in sentences(source) for f in facts):
            raise ValueError("Gold contains an unsupported fact")
        instruction = ("Chép nguyên câu nêu tin chính.", "Giữ hai câu chính, chép nguyên văn.",
                       "Trích ba câu chính, mỗi câu một gạch đầu dòng.")[n-1]
        spec = {"source_text": source, "key_sentences": facts, "exact_bullets" if n == 3 else "exact_sentences": n}
        yield sourced(row, "extractive_summary", instruction + "\n\n" + source, spec, gold)
        # A second editing task with a different requested selection and shape.
        # Give the editor an explicit lead-in so a specific extraction is observable.
        lead = " ".join(facts[-1].split()[:3])
        if n > 1 and sum(s.startswith(lead) for s in sentences(source)) == 1:
            limit = max(20, len(facts[-1].split()))
            prompt = f'Trích riêng câu bắt đầu bằng “{lead}” thành một gạch đầu dòng (tối đa {limit} từ).\n\n{source}'
            yield sourced(row, "extractive_summary", prompt,
                          dict(source_text=source, exact_bullets=1, max_words_per_bullet=limit,
                               key_sentences=[facts[-1]]), "- " + facts[-1],
                          exercise="excerpt")
        # Span recovery and evidence removal use only the same TRAIN dispatch.
        start = facts[0].rstrip(".!?").split()
        if len(start) >= 7:
            # Prefer a whole locative, purpose or time phrase to an arbitrary
            # three-token tail. Otherwise ask for the rest after a quoted opening.
            cut = next((j for j in range(3, len(start)-1)
                        if start[j] in {"ở", "tại", "để", "từ", "trước", "sau", "vào", "trên", "khi", "vì"}), 3)
            while cut < len(start)-1 and start[cut][0].isupper():
                cut += 1
            span = " ".join(start[cut:])
            clue = " ".join(start[:cut])
            if any(s != facts[0] and s.startswith(clue + " ") for s in sentences(source)):
                continue
            question = f'Điền phần cuối câu “{clue} …”. Nếu thiếu căn cứ, ghi “Không đủ thông tin”.'
            for absent in (False, True):
                passage = " ".join(s for s in sentences(source) if not absent or s != facts[0])
                if absent and span.casefold() in passage.casefold():
                    continue
                spec = dict(passage=passage, question=question, unanswerable=absent)
                if not absent:
                    spec["answer"] = span
                yield sourced(row, "grounded", passage + "\n\n" + question, spec,
                              "Không đủ thông tin." if absent else span, exercise="span_recovery")


def corrupt(row):
    task, spec, gold = row["task_type"], row["spec"], row["reference"]
    if task == "luc_bat":
        six, eight = gold.splitlines()
        target = syllables(six)[-1]
        sound = syllables(eight)[5]
        pool = ("đồi", "đồng", "mùa", "đèn") if tone_of(sound) == "huyen" else ("mây", "sương", "hoa", "tre")
        wrong = next(w for w in pool if rhyme_kind(target, w) == "none")
        slot = [m for m in re.finditer(r"\S+", eight) if syllables(m[0])][5]
        return six + "\n" + eight[:slot.start()] + slot[0].replace(sound, wrong) + eight[slot.end():]
    if task == "math":
        return format(Decimal(str(spec["answer"]).replace(",", ".")) + 1, "f").replace(".", ",")
    if task == "state_tracking":
        return row["stale_reply"]
    if task == "extractive_summary":
        hour = next(n for n in range(8, 24) if not re.search(rf"\b{n}\b", spec["source_text"]))
        return gold.rstrip(".") + f" lúc {hour} giờ."
    if task == "format":
        if spec.get("required_keywords"):
            return re.sub(r"(?<!\w)" + re.escape(spec["required_keywords"][0]) + r"(?!\w)",
                          "", gold, flags=re.I).strip()
        return "\n".join(gold.splitlines()[:-1])
    if task == "grounded":
        question = spec.get("question", "").casefold()
        if "giờ" in question:
            return "19 giờ 45 phút"
        if "năm" in question:
            return "1897"
        if question.startswith("ai "):
            return "Bà Nhàn"
        if row.get("exercise") == "span_recovery":
            return "ở nhà khách Nam Khê"
        return "Bảo tàng Nam Khê"
    raise ValueError(task)


def candidates():
    for row in v1.read_rows(v1.DATA):
        if row["task_type"] == "luc_bat":
            row["spec"] = {**row["spec"], "strict_prosody": True}
        if row["task_type"] == "format" and row["spec"].get("exact_bullets") == 3:
            # These v1 briefs explicitly ask for the start time in the third bullet.
            hour = re.search(r"\blúc (\d+ giờ)\b", row["prompt"])[1]
            row["spec"]["required_keywords"] = [*row["spec"]["required_keywords"], hour]
        yield row
    yield from numeric_rows()
    yield from state_rows()
    yield from writing_rows()


def check_controls(rows):
    counts = Counter()
    for i, row in enumerate(rows):
        good, bad = row["reference"], corrupt(row)
        scores = [dispatch_rlvr_reward(text, row) for text in (good, bad)]
        if scores[0] != 1 or not -1 <= scores[1] < 0.5:
            raise ValueError(f"Failed controls at {i} {row['task_type']}: {scores} / {good} / {bad}")
        counts[row["task_type"]] += 1
    return counts


def build():
    pool = list(candidates())
    hits, isolation = audit_inputs(pool)
    rows = []
    additions = Counter()
    exclusions = []
    limits = {"math": 350, "state_tracking": 350, "grounded": 200}
    for i, row in enumerate(pool):
        if i in hits:
            if not row.get("source"):
                exclusions.append(dict(v1_line=i+1, task=row["task_type"], matches=hits[i]))
            continue
        task = row["task_type"]
        if row.get("source"):
            if task in limits and additions[task] >= limits[task]:
                continue
            additions[task] += 1
        rows.append(row)
    counts = check_controls(rows)
    if not 2200 <= len(rows) <= 2400 or len(counts) != 6:
        raise ValueError(f"Unexpected clean yield: {len(rows)} / {counts} / additions {additions}")
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
    published = [json.loads(line) for line in payload.splitlines()]
    release_hits, release_audit = audit_inputs(published)
    release_counts = Counter(dict.fromkeys(("exact", "word8", "token8", "family_id"), 0))
    for match in release_hits.values():
        release_counts.update(match.keys())
    if any(release_counts.values()):
        raise ValueError(f"Serialized policy inputs collided: {release_hits}")
    report = dict(rows=len(rows), distinct_policy_prompts=len({rlvr_prompt_text(r) for r in published}),
                  tasks=counts, sha256=sha256(payload).hexdigest(),
                  train_inputs={p.name: file_sha256(p) for p in [v1.DATA, *(v1.ASTRA/(s+".jsonl") for s in PACKS)]},
                  v1_retained=len(rows)-sum(additions.values()), v1_exclusions=exclusions, additions=additions,
                  isolation_scope="Serialized policy inputs, raw prompts, individual turns, joined history, passages and source fields. "
                                  "References include eval replies. Short numeric gold labels are not policy inputs.",
                  candidates=len(pool), excluded_overlap=len(hits), **release_audit,
                  candidate_hits_by_reference={p: v["candidate_rows_hit"] for p,v in isolation["references"].items()
                                               if v["candidate_rows_hit"]},
                  released_overlap_rows=release_counts,
                  controls={t: dict(gold_plus_one=n, corrupted_below_half=n) for t,n in counts.items()})
    _save(DATA, payload)
    _save(MANIFEST, (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode())
    return report


if __name__ == "__main__":
    print(build()["tasks"])
