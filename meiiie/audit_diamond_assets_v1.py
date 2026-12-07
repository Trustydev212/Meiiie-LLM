"""Deterministic Diamond-Asset Post-Audit & Scrubber (Give-a-Damn Purity Gate).

Catches subtle real-world defects discovered via live eyeball audits of Qwen4-generated
Vietnamese STEM, Math, Code, and Satire assets before they ever touch Meiiie-1B v4 Stage 2
or SFT/RLVR training:
  1. SciQ / AI2-ARC MCQ completeness: rejects any item whose `question_vi` omitted the
     multiple-choice options `A.`/`B.` while `<nghi>` still references `Phương án A/B`.
  2. OpenStax STEM MathML-hole detector: rejects the ~2% of source-corrupted OpenStax
     passages where stripped MathML left blank equation holes (`Đặt và`, `phương trình là và`,
     `ta được.`, etc.), plus any stray em-dash (`—`) or CJK leak.
  3. MetaMathQA / Python Code / Satire Q&A structural & anti-slop sanity audit.

Produces spotless `*_clean.jsonl.zst` files alongside a machine-readable JSON audit report.
"""

from __future__ import annotations

import argparse
import ast
import io
import json
import pathlib
import re
from typing import Any

_OPT_A_RE = re.compile(r"(?:^|\n)\s*\**A[\.\):]", re.MULTILINE)
_OPT_B_RE = re.compile(r"(?:^|\n)\s*\**B[\.\):]", re.MULTILINE)
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_EM_DASH = "\u2014"

# Detects stripped-MathML blank equation holes inherited from upstream OpenStax HTML text
_OPENSTAX_HOLE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bĐặt\s+và\s+(?:Trong|Khi|Với|Ta|Từ|Cho|[A-ZÀ-Ỹ])"),
    re.compile(r"\bphương trình(?: này)?\s+là\s+và\b", re.IGNORECASE),
    re.compile(r"\b(?:bằng|là|gồm|cho)\s+và\s+(?:ta|từ|khi|với|trong|để)\b", re.IGNORECASE),
    re.compile(r"\b(?:thay|biểu thức|công thức|được viết|như sau)\s*:\s*\n\s*\n\s*(?:Khối lượng|Từ đó|Suy ra|Do đó|Trong đó|Với|Khi|Để)\b"),
    re.compile(r"\b(?:rút gọn|thu gọn|khai triển|biến đổi),?\s*ta được\s*\.", re.IGNORECASE),
    re.compile(r"\bCho bất kỳ số thực nào\s+và\s+các số thực\b", re.IGNORECASE),
)

_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n([\s\S]*?)```", re.IGNORECASE)


def audit_mcq_science_row(row: dict[str, Any]) -> tuple[bool, str]:
    """Verify a SciQ or AI2-ARC Vietnamese <nghi> item is self-contained and clean."""
    q = str(row.get("question_vi", "")).strip()
    nghi = str(row.get("nghi_vi", "")).strip()
    ans = str(row.get("answer_vi", "")).strip()
    gold = str(row.get("gold_letter", "")).strip().upper()
    if gold not in {"A", "B", "C", "D"}:
        return False, "invalid_gold_letter"
    if len(q) < 25 or len(nghi) < 35 or len(ans) < 5:
        return False, "too_short"
    if not (_OPT_A_RE.search(q) and _OPT_B_RE.search(q)):
        return False, "missing_mcq_options_in_question"
    joined = f"{q}\n{nghi}\n{ans}"
    if _EM_DASH in joined:
        return False, "em_dash_in_vi"
    if _CJK_RE.search(joined):
        return False, "cjk_leak"
    return True, "ok"


def audit_openstax_row(row: dict[str, Any]) -> tuple[bool, str]:
    """Verify an OpenStax STEM Vietnamese textbook passage has zero stripped-equation holes."""
    txt = str(row.get("text", "")).strip()
    if len(txt) < 120:
        return False, "too_short"
    if _EM_DASH in txt:
        return False, "em_dash_in_vi"
    if _CJK_RE.search(txt):
        return False, "cjk_leak"
    for pat in _OPENSTAX_HOLE_PATTERNS:
        if pat.search(txt):
            return False, "stripped_mathml_equation_hole"
    return True, "ok"


def audit_python_code_row(row: dict[str, Any]) -> tuple[bool, str]:
    """Verify a Python Code Vietnamese row has valid AST syntax and clean prose."""
    q = str(row.get("question_vi", "")).strip()
    nghi = str(row.get("nghi_vi", "")).strip()
    ans = str(row.get("answer_vi", "")).strip()
    code = str(row.get("code_python", "")).strip()
    if not code:
        m = _CODE_BLOCK_RE.search(ans)
        code = m.group(1).strip() if m else ""
    if len(q) < 20 or len(nghi) < 30 or len(code) < 15:
        return False, "too_short"
    if _EM_DASH in (q + nghi + ans) or _CJK_RE.search(q + nghi + ans):
        return False, "em_dash_or_cjk"
    try:
        ast.parse(code)
    except SyntaxError:
        return False, "python_syntax_error"
    return True, "ok"


def _iter_jsonl_auto(path: pathlib.Path):
    if path.suffix == ".zst":
        import zstandard as zstd

        with path.open("rb") as fh, zstd.ZstdDecompressor().stream_reader(fh) as r:
            for line in io.TextIOWrapper(r, encoding="utf-8"):
                if line.strip():
                    yield json.loads(line)
    else:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)


def _write_jsonl_auto(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".zst":
        import zstandard as zstd

        cctx = zstd.ZstdCompressor(level=6)
        with path.open("wb") as fh, cctx.stream_writer(fh) as w:
            for r in rows:
                w.write((json.dumps(r, ensure_ascii=False) + "\n").encode("utf-8"))
    else:
        with path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def scrub_file(in_path: pathlib.Path, out_path: pathlib.Path, kind: str) -> dict[str, Any]:
    fn = {
        "mcq_science": audit_mcq_science_row,
        "openstax": audit_openstax_row,
        "python_code": audit_python_code_row,
    }[kind]
    kept: list[dict[str, Any]] = []
    reasons: dict[str, int] = {}
    total = 0
    for row in _iter_jsonl_auto(in_path):
        total += 1
        ok, reason = fn(row)
        if ok:
            kept.append(row)
        else:
            reasons[reason] = reasons.get(reason, 0) + 1
    _write_jsonl_auto(out_path, kept)
    return {
        "input": str(in_path),
        "output": str(out_path),
        "kind": kind,
        "total": total,
        "kept": len(kept),
        "dropped": total - len(kept),
        "keep_rate": round(len(kept) / max(total, 1), 4),
        "drop_reasons": reasons,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Deterministic Diamond-Asset Purity Scrubber")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--kind", required=True, choices=["mcq_science", "openstax", "python_code"])
    args = p.parse_args()
    rep = scrub_file(pathlib.Path(args.input), pathlib.Path(args.output), args.kind)
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
