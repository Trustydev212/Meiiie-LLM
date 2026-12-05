"""Vietnamese style signal for ranking replies within the same correctness tier."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path
import re
import unicodedata

import joblib
import numpy as np

from meiiie.eval_vn import VN_AI_SLOP_PATTERNS, sentence_length_stats, vietnamese_ai_slop_hits

MODEL = Path(__file__).resolve().parents[1] / "assets/filters/vn_naturalness_gate_v1.joblib"
WORD = re.compile(r"\w+", re.UNICODE)
BREAK = re.compile(r"[.!?…\n]+")
OPEN = re.compile(
    r"^[\s\"'“”‘’>*\-]*(?:chắc chắn rồi\b|chắc chắn!|dưới đây là\b|"
    r"là (?:một )?(?:người mẫu ngôn ngữ|mô hình (?:ngôn ngữ|ai))\b|"
    r"(?:vâng,?\s*)?(?:tất nhiên|dĩ nhiên) rồi\b|vâng,?\s*tất nhiên\b)"
)
FRAME = re.compile(r"\bkhông (?:phải\b[^.!?…\n]{1,100}?\bmà là|chỉ\b[^.!?…\n]{1,100}?\bmà còn)\b")
TRANSITION = re.compile(r"(?:^|[.!?…\n])\s*(?:tuy nhiên[, ]+cần lưu ý|tóm lại)\b")
COPY_REQUEST = re.compile(r"\b(?:chép lại|chép nguyên văn|trích nguyên văn|nhắc lại nguyên văn|lặp lại nguyên văn)\b")


def normalize(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold().strip()


def _grams(words, n):
    return list(zip(*(words[i:] for i in range(n))))


def style_features(texts):
    """Dense matrix appended to sparse TF-IDF. Log moments damp long outliers."""
    rows = []
    for text in texts:
        text = normalize(text)
        words = WORD.findall(text)
        mean, std = sentence_length_stats(text)
        letters = [c for c in text if c.isalpha()]
        marked = sum(c == "đ" or len(unicodedata.normalize("NFD", c)) > 1 for c in letters)
        rows.append([
            math.log1p(mean), math.log1p(std ** 2), marked / max(1, len(letters)),
            *(sum(text.count(c) for c in marks) / max(1, len(words))
              for marks in (",;:", ".!?", "…", "\n", "“”\"")),
            *(len(set(_grams(words, n))) / max(1, len(words) - n + 1) for n in (2, 3)),
            float(bool(OPEN.search(text))),
        ])
    return np.asarray(rows, dtype=np.float64)


def logic_flags(reply: str, prompt: str = "") -> tuple[str, ...]:
    text = normalize(reply)
    words = WORD.findall(text)
    if not words:
        return ("empty",)
    flags = []
    if OPEN.search(text):
        flags.append("canned_open")
    # The shared slop counter includes a single additive contrast, idiomatic in Vietnamese.
    if vietnamese_ai_slop_hits(text) > len(VN_AI_SLOP_PATTERNS[0].findall(text)):
        flags.append("translationese")
    if len(words) <= 120 and len(FRAME.findall(text)) >= 2:
        flags.append("contrast_overuse")
    transitions = TRANSITION.findall(text)
    if transitions and (len(words) <= 120 or len(transitions) >= 2):
        flags.append("stock_transition")
    # A two-word period repeated three times is already a loop in a six-word reply.
    if (any(a == b == c == d for a, b, c, d in zip(words, words[1:], words[2:], words[3:]))
            or any(words[i:i + 2] == words[i + 2:i + 4] == words[i + 4:i + 6]
                   for i in range(len(words) - 5))):
        flags.append("short_cycle")
    # Look locally as well as globally so a trailing loop survives a long clean preamble.
    for n in (3, 4):
        grams = _grams(words, n)
        if not grams:
            continue
        duplicates = len(grams) - len(set(grams))
        if (any(grams[i] == grams[i + n] for i in range(len(grams) - n))
                or (duplicates >= 3 and duplicates / len(grams) >= 0.23)):
            flags.append(f"repeat_{n}gram")
    stems = [tuple(WORD.findall(part)[:3]) for part in BREAK.split(text) if part.strip()]
    if any(len(a) == 3 and a == b == c for a, b, c in zip(stems, stems[1:], stems[2:])):
        flags.append("stuck_stem")

    if prompt and len(words) >= 8:
        question = normalize(prompt)
        prompt_words = WORD.findall(question)
        shingles = set(_grams(prompt_words, 6))
        reply_grams = _grams(words, 6)
        coverage = sum(g in shingles for g in reply_grams) / len(reply_grams)
        substantial_copy = len(words) > 16 or len(words) >= 0.70 * len(prompt_words)
        if substantial_copy and coverage >= 0.70 and (words == prompt_words or not COPY_REQUEST.search(question)):
            flags.append("prompt_echo")
    return tuple(flags)


@dataclass(frozen=True)
class StyleScore:
    probability: float
    flags: tuple[str, ...]
    modifier: float


@lru_cache(maxsize=1)
def _model():
    return joblib.load(MODEL)


def score_reply(reply: str, prompt: str = "") -> StyleScore:
    """Return calibrated P(positive corpus label), matched rules and reward adjustment."""
    text = normalize(reply)
    model, calibrator = _model()
    margin = model.decision_function([text]).reshape(-1, 1)
    p = float(calibrator.predict_proba(margin)[0, 1])
    flags = logic_flags(text, prompt)
    if any(f in flags for f in ("empty", "short_cycle", "repeat_3gram", "repeat_4gram", "stuck_stem", "prompt_echo")):
        modifier = -0.35
    elif flags:
        modifier = -min(0.30, 0.15 * len(flags))
    elif len(WORD.findall(text)) <= 16 and len(re.findall(r"[.!?…]+\s+\w|\n\s*\w", text)) == 0:
        modifier = 0.0
    else:
        modifier = (p - 0.5) * 0.20
    return StyleScore(p, flags, modifier)


def naturalness_reward_modifier(reply: str, prompt: str = "") -> float:
    """Apply only after hard verifier success, or as a within-tier SimPO tie-breaker."""
    return score_reply(reply, prompt).modifier
