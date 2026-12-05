"""Three-pillar evaluation metrics for Meiiie v2: BPC, structure/prosody, paired bootstrap."""

from __future__ import annotations

from collections import Counter
import math
import random
import re
from typing import Sequence

import torch
import torch.nn.functional as F

from meiiie.prosody import check_luc_bat

VN_AI_SLOP_PATTERNS = (
    re.compile(r"không chỉ\s+(?:là\s+)?[^.!?]{2,60},?\s*mà còn", re.IGNORECASE),
    re.compile(r"một cách (?:đáng kể|sâu sắc|tinh tế|toàn diện|hiệu quả)", re.IGNORECASE),
    re.compile(r"bức tranh (?:toàn cảnh|đa sắc màu|sống động)", re.IGNORECASE),
    re.compile(r"đóng vai trò (?:quan trọng|then chốt|cốt lõi) trong việc", re.IGNORECASE),
    re.compile(r"trong bối cảnh (?:hiện đại|ngày nay|hiện nay)", re.IGNORECASE),
    re.compile(r"qua đó,?\s*chúng ta (?:có thể thấy|nhận ra) rằng", re.IGNORECASE),
)


def vietnamese_ai_slop_hits(text: str) -> int:
    """Count stiff English-to-Vietnamese AI translationese cliches."""
    return sum(len(pat.findall(text)) for pat in VN_AI_SLOP_PATTERNS)


def sentence_length_stats(text: str) -> tuple[float, float]:
    """Return (mean_words, std_words) across sentences to measure prose rhythm variation."""
    sents = [s.strip() for s in re.split(r"[.!?…\n]+", text) if s.strip()]
    lens = [len(s.split()) for s in sents if len(s.split()) >= 2]
    if not lens:
        return 0.0, 0.0
    mean_len = sum(lens) / len(lens)
    var = sum((x - mean_len) ** 2 for x in lens) / len(lens)
    return mean_len, math.sqrt(var)


def repeated_trigram_fraction(text: str) -> float:
    words = " ".join(text.casefold().split()).split()
    if len(words) < 3:
        return 0.0
    tris = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
    return 1.0 - (len(set(tris)) / len(tris))


def distinct_n(text: str, n: int = 2) -> float:
    words = " ".join(text.casefold().split()).split()
    if len(words) < n:
        return 0.0
    grams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    return len(set(grams)) / len(grams)


def paired_bootstrap_ci(
    baseline: Sequence[float],
    candidate: Sequence[float],
    samples: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return (mean_delta, ci_low, ci_high) for candidate - baseline."""
    if len(baseline) != len(candidate) or not baseline:
        raise ValueError("baseline and candidate must be non-empty and equal length")
    diffs = [c - b for b, c in zip(baseline, candidate)]
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(samples))
    mean_delta = sum(diffs) / n
    lo = means[int(0.025 * (samples - 1))]
    hi = means[int(0.975 * (samples - 1))]
    return mean_delta, lo, hi


@torch.no_grad()
def evaluate_bpc(
    model: torch.nn.Module,
    token_batches: Sequence[tuple[torch.Tensor, torch.Tensor]],
    total_chars: int,
    total_bytes: int,
    device: torch.device,
) -> dict[str, float]:
    """Compute exact NLL, BPC (bits per character), and BPB (bits per byte)."""
    model.eval()
    total_nll_nats = 0.0
    total_tokens = 0
    for x, y in token_batches:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)["logits"].float()
        loss_sum = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=-100, reduction="sum")
        total_nll_nats += float(loss_sum.item())
        total_tokens += int((y != -100).sum().item())
    total_bits = total_nll_nats / math.log(2.0)
    return {
        "nll_per_token": total_nll_nats / max(total_tokens, 1),
        "bpc": total_bits / max(total_chars, 1),
        "bpb": total_bits / max(total_bytes, 1),
        "tokens": float(total_tokens),
    }


def evaluate_generation_surface(texts: Sequence[str], poem_texts: Sequence[str] = ()) -> dict[str, float]:
    if not texts:
        return {}
    rep3 = [repeated_trigram_fraction(t) for t in texts]
    d2 = [distinct_n(t, 2) for t in texts]
    d3 = [distinct_n(t, 3) for t in texts]
    slop = [vietnamese_ai_slop_hits(t) for t in texts]
    sent_stds = [sentence_length_stats(t)[1] for t in texts]
    utf8_bad = sum("\ufffd" in t for t in texts)
    result = {
        "count": float(len(texts)),
        "utf8_replacement_rate": utf8_bad / len(texts),
        "mean_repeated_trigram": sum(rep3) / len(rep3),
        "mean_distinct_2": sum(d2) / len(d2),
        "mean_distinct_3": sum(d3) / len(d3),
        "mean_ai_slop_hits": sum(slop) / len(slop),
        "mean_sentence_len_std": sum(sent_stds) / len(sent_stds),
    }
    if poem_texts:
        passed = sum(1 for p in poem_texts if check_luc_bat(p).compliant)
        result["luc_bat_pass_rate"] = passed / len(poem_texts)
    return result
