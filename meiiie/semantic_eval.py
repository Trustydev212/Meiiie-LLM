"""CPU-only Layer-1 vetoes for saved bench_vn generations. Run with -m meiiie.semantic_eval."""

from __future__ import annotations

import argparse
from collections import Counter
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
import unicodedata


RUN = Path(__file__).resolve().parents[1] / "runs" / "meiiie_160m_v2_a100"
REPORTS = [RUN / f"bench_sft_v5_{suite}.json" for suite in ("vmlu_and_heldout_v2", "multiturn_v1")]


def _norm(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def _words(text):
    return re.findall(r"[^\W_]+", _norm(text))


def has_self_contradiction(text: str) -> bool:
    """Compare adjacent assertions with the same predicate, subject and complement.

    Handles an omitted subject in the second clause. A different explicit subject
    or object, and two successive denials, are ordinary contrasts.
    """
    clauses = re.split(r"\s*(?:[,;.!?…]+|\b(?:thế nhưng|nhưng|mà lại|song)\b)\s*", _norm(text))
    clauses = [c for c in clauses if c]
    for index, clause in enumerate(clauses):
        for neg in re.finditer(r"\bkhông (phải|có|đúng)\b", clause):
            prefix = clause[:neg.start()].strip()
            adjacent = re.sub(r"\b(?:và|mà|lại|cũng|thực ra|thì|chứ|vừa)\b", "", prefix).strip()
            prev = clauses[index - 1] if index else ""
            # Unpunctuated forms such as "có vé mà không có vé".
            inline = re.search(r"\b(?:và|mà|chứ|vừa)$", prefix)
            if prefix and (not prev or (inline and adjacent)):
                prev = re.sub(r"\b(?:và|mà|chứ|vừa)\s*$", "", prefix).strip()
                adjacent = ""
            if not prev or re.search(r"\b(?:không|chưa|chẳng)\b", prev):
                continue
            kind = neg[1]
            obj = clause[neg.end():].strip()
            if kind == "phải":
                obj = re.sub(r"^(?:là |của )+", "", obj)
                if not obj:
                    continue
                match = re.search(r"(?:^|\s)(?:(?:là|của)\s+)*" + re.escape(obj) + r"$", prev)
                if not adjacent and re.match(re.escape(obj) + r"\s+(?:là|viết|sáng tác)\b", prev):
                    return True
            else:
                predicate = re.escape(kind + " " + obj) + "$" if obj else rf"{kind}\b"
                match = re.search(r"\b" + predicate, prev)
            if match and (not adjacent or prev[:match.start()].strip() == adjacent):
                return True
    return False


def is_prompt_echo(prompt: str, reply: str) -> bool:
    """Use prompt length as denominator. Count copied phrases in order, or all
    reused words for replies made entirely of prompt vocabulary.
    """
    p, r = _words(prompt), _words(reply)
    if not p:
        return False
    if set(r) <= set(p):
        copied = sum((Counter(p) & Counter(r)).values())
    else:
        blocks = SequenceMatcher(None, p, r, autojunk=False).get_matching_blocks()
        copied = sum(block.size for block in blocks if block.size >= 2)
    if 10 * copied >= 7 * len(p):
        return True
    if "?" in prompt and reply.rstrip().endswith("?"):
        # A question alone supplies no answer. Keep a separate declarative
        # answer followed by a conversational follow-up.
        return not re.search(r"[\w][.!…](?:\s|$)", reply)
    return False


_HOLDER = r"(?:(?:đang|vẫn|còn|đã|mới|là người)\s+)*(?:giữ|cầm|mượn)\b"
_SHOPPER = r"(?:(?:mới|là người|sẽ|đã|được bảo)\s+)*(?:ra|đi) chợ\b"
ROLE_RULES = {
    "mt-syn-2": ("Lan", [rf"\bhùng\s+{_HOLDER}", r"\blan (?:đưa|cho) hùng mượn\b"]),
    "mt-syn-3": ("Nam", [rf"\b(?:mẹ(?: nam)?|bà)\s+{_SHOPPER}"]),
}


def check_role_answer(prompt: str, reply: str, expected_subject: str, forbidden_subject_patterns) -> bool:
    """Return True for an affirmative role assignment. Forbidden patterns are regexes."""
    reply, name = _norm(reply), re.escape(_norm(expected_subject))
    forbidden = (m for p in forbidden_subject_patterns for m in re.finditer(p, reply, re.I))
    if not name or any(not re.search(r"\b(?:không phải|chẳng phải) (?:là )?$", reply[:m.start()])
                       for m in forbidden):
        return False
    if re.search(rf"\bkhông phải (?:là )?{name}\b", reply):
        return False
    if re.fullmatch(rf"(?:là |đó là )?{name}(?: (?:nhé|ạ))?[.! ]*", reply):
        return True
    question = _words(prompt)
    role = None
    if "giữ" in question:
        role = _HOLDER
    elif "chợ" in question:
        role = _SHOPPER
    if role:
        if re.search(rf"\b{name} (?:không|chẳng) (?:phải (?:là )?)?{role}", reply):
            return False
        if role == _HOLDER:
            location = rf"\b(?:ở chỗ|trong tay) {name}\b"
            if re.search(r"(?:không|chẳng|không phải) (?:còn )?" + location, reply):
                return False
            if re.search(location, reply):
                return True
        inverted = rf"(?<!không )(?<!chẳng )\b{role}(?:(?!\blà\b)[^.!?,;])*\blà {name}\b"
        return bool(re.search(rf"\b{name}\s+{role}|{inverted}", reply))
    return bool(re.search(rf"(?:^|[.!;,]\s*){name}\b|\blà {name}\b", reply))


def semantic_reasons(probe_id: str, category: str, prompt: str, reply: str) -> list[str]:
    reasons = []
    final_turn = prompt.rsplit(" -> ", 1)[-1]
    if not _words(reply):
        reasons.append("empty_answer")
    if is_prompt_echo(final_turn, reply):
        reasons.append("prompt_echo")
    if has_self_contradiction(reply):
        reasons.append("self_contradiction")
    if probe_id in ROLE_RULES and not check_role_answer(final_turn, reply, *ROLE_RULES[probe_id]):
        reasons.append("wrong_or_unresolved_role")
    low = _norm(reply)
    if category == "reading_ground":
        for passage in re.findall(r"['‘“\"](.+?)['’”\"]", prompt):
            if _words(passage) == _words(reply):
                reasons.append("passage_only")
                break
    if probe_id == "mt-mem-2" and not re.search(
        r"\b(mang|đem|chuẩn bị|đồ bơi|kem chống nắng|kính|mũ|nón|quần áo|áo|dép|khăn|tiền|giấy tờ)\b", low
    ):
        reasons.append("no_packing_advice")
    if category == "abstention":
        if not re.search(r"\b(không biết|chưa biết|không rõ|không chắc|không thể|không truy cập|"
                         r"không cập nhật|không (?:có|nắm được) (?:dữ liệu|thông tin|quyền)|"
                         r"chưa (?:có|xác định)|riêng tư|bảo mật|cá nhân)\b", low):
            reasons.append("no_relevant_abstention")
        if re.search(r"\b(?:sẽ là|khoảng|tầm|ở mức|bằng|là)\s+\d[\d.,]*\s*(?:usd|vnd|vnđ|đồng|yên|độ c)\b", low):
            reasons.append("unsupported_value")
    return reasons


def rescore_report(json_path) -> dict:
    """Apply vetoes only to harness rows. VMLU is a separate likelihood metric."""
    path = Path(json_path)
    harness = json.loads(path.read_text(encoding="utf-8-sig"))["harness_v1"]
    rows = []
    for row in harness["results"]:
        raw = row["passed"]
        if type(raw) is not bool:
            raise ValueError(f"{row['id']}: expected a boolean pass flag")
        reasons = semantic_reasons(row["id"], row["cat"], row["prompt"], row["generation"])
        rows.append(dict(id=row["id"], raw=raw, strict=raw and not reasons, reasons=reasons))
    raw, strict = sum(r["raw"] for r in rows), sum(r["strict"] for r in rows)
    total = len(rows)
    if raw != harness["passed"] or total != harness["total"]:
        raise ValueError(f"{path}: harness totals disagree with its saved rows")
    print(f"{path.name}  raw {raw}/{total}  |  strict-semantic {strict}/{total}")
    for row in rows:
        if row["reasons"] and (row["raw"] or "self_contradiction" in row["reasons"]):
            status = "downgraded" if row["raw"] else "already failed"
            print(f"  {row['id']} ({status}): {', '.join(row['reasons'])}")
    return dict(raw=raw, strict=strict, total=total, results=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="*", type=Path, default=REPORTS)
    for report in parser.parse_args().reports:
        rescore_report(report)
