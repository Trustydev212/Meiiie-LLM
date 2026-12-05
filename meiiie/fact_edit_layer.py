"""A prompt-boundary edit for one chat reply. The bank never attaches to the model."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import hashlib
from pathlib import Path
import re
import unicodedata

import torch
from torch.nn.functional import normalize


def normalized_span(text: str) -> str:
    text = unicodedata.normalize("NFC", text.casefold())
    return " ".join(re.findall(r"[^\W_]+", text))


def strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
                   if not unicodedata.combining(c))


_fold_span = lru_cache(maxsize=2048)(strip_accents)
_TRANSFORM = re.compile(r"\b(?:dich cau|dich sang|translate|viet tho|lam tho|dem so tu|"
                        r"chuyen sang tieng anh|sua loi chinh ta|viet lai cau)\b")
_YEAR = re.compile(r"\b(?:18\d{2}|19\d{2}|20\d{2}|2100)\b")
_COMPARISON = re.compile(r"\b(\d{4})\b (?:con ten|con ghi|truoc day)\b.*?\b(?:den|sang) nam (\d{4})\b")
_BEFORE_AFTER = re.compile(r"\btruoc (?:nam )?(\d{4})\b.*?\bsau (?:nam )?(\d{4})\b")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class FactRecord:
    fact_id: str
    subject_aliases: list[str]
    key_vecs: torch.Tensor
    answer_ids: list[int]
    answer_text: str
    evidence: str
    updated_at: str
    query_cues: list[str] = field(default_factory=list)
    valid_years: list[int] = field(default_factory=list)


@dataclass
class FactBank:
    records: list[FactRecord]
    tau: float
    margin: float

    @classmethod
    def load(cls, path, checkpoint, tokenizer):
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload["version"] not in (1, "1.1"):
            raise ValueError("Unsupported fact bank format")
        for name, file in (("checkpoint", checkpoint), ("tokenizer", tokenizer)):
            if payload[name + "_sha256"] != sha256(Path(file)):
                raise ValueError(f"Fact bank {name} fingerprint mismatch")
        bank = cls([FactRecord(**r) for r in payload["records"]], payload["tau"], payload["margin"])
        if not -1 <= bank.tau <= 1 or not 0 <= bank.margin <= 2:
            raise ValueError("Invalid cosine threshold or margin")
        if len({r.fact_id for r in bank.records}) != len(bank.records):
            raise ValueError("Duplicate fact ID")
        for r in bank.records:
            if (r.key_vecs.ndim != 2 or not len(r.key_vecs)
                    or not torch.allclose(r.key_vecs.norm(dim=1), torch.ones(len(r.key_vecs)), atol=1e-5)
                    or not r.answer_ids or not r.evidence or not all(r.subject_aliases) or not r.subject_aliases):
                raise ValueError(f"Invalid fact record: {r.fact_id}")
        return bank

    def candidates(self, user_text):
        words = f" {normalized_span(user_text)} "
        folded = strip_accents(words)
        if _TRANSFORM.search(folded):
            return []
        years = {int(y) for y in _YEAR.findall(words)}
        comparison = (_COMPARISON.search(folded) or _BEFORE_AFTER.search(folded)) if len(years) == 2 else None
        if comparison and int(comparison[1]) < int(comparison[2]) and years == set(map(int, comparison.groups())):
            years = {int(comparison[2])}

        def matching(text, fold=False):
            def matches(spans):
                return any(f" {_fold_span(s) if fold else s} " in text for s in spans)
            return [r for r in self.records if matches(r.subject_aliases)
                    and years.issubset(r.valid_years)
                    and (matches(r.query_cues) or (not fold and not r.query_cues))]

        exact = matching(words)
        if exact:
            return exact
        fallback = matching(folded, fold=True)
        return fallback if len(fallback) == 1 else []

    def rank(self, h_last, candidates):
        query = normalize(h_last.detach().float().cpu(), dim=0)
        scored = [(r, (r.key_vecs @ query).max().item()) for r in candidates]
        return sorted(scored, key=lambda pair: pair[1], reverse=True)

    def select(self, ranked):
        if not ranked:
            return None, {"triggered": False, "reason": "no_candidate"}
        best, cosine = ranked[0]
        trace = {"triggered": False, "candidate": best.fact_id, "cosine": cosine}
        if cosine < self.tau:
            return None, dict(trace, reason="cosine")
        if len(ranked) > 1:
            gap = cosine - ranked[1][1]
            trace["margin"] = gap
            if gap <= 0 or gap < self.margin:
                return None, dict(trace, reason="margin")
        return best, dict(trace, triggered=True, fact_id=best.fact_id, evidence=best.evidence)


def last_user_text(ids, tok):
    """Read only the user turn immediately preceding the assistant boundary."""
    user, end, assistant = (tok.token_to_id(t) for t in ("<|user|>", "<|end|>", "<|assistant|>"))
    if ids[-2:] != [end, assistant]:
        return ""
    for pos in range(len(ids) - 3, -1, -1):
        if ids[pos] == user:
            return tok.decode(ids[pos + 1:-2], skip_special_tokens=False)
        if ids[pos] in (end, assistant):
            break
    return ""


def prefill(model, ids):
    return model.forward_step(ids, respect_doc_boundaries=False, last_token_only=True,
                              return_last_hidden=True)


@torch.no_grad()
def generate_with_fact_bank(model, input_ids, tokenizer, bank, **options):
    """Return standard prompt-plus-continuation IDs and a request-local decision trace."""
    limit = options.get("max_new_tokens", 96)
    eligible = (bank is not None and input_ids.size(0) == 1 and
                options.get("num_return_sequences", 1) == 1 and options.get("use_cache", True)
                and model.cfg.num_loops == 1 and 0 < input_ids.size(1) < model.cfg.max_seq_len
                and limit > 0)
    trace = {"triggered": False, "reason": "ineligible"}
    if eligible:
        text = last_user_text(input_ids[0].tolist(), tokenizer)
        candidates = bank.candidates(text) if text else []
        trace["reason"] = "no_candidate" if text else "not_user_boundary"
        if candidates:
            model.eval()
            logits, cache, hidden = prefill(model, input_ids)
            record, trace = bank.select(bank.rank(hidden[0], candidates))
            if record is not None:
                ids = record.answer_ids[:limit]
                stops = set(options.get("stop_token_ids") or ())
                stops.add(options.get("eos_token_id", model.cfg.eos_token_id))
                end = next((i + 1 for i, token in enumerate(ids) if token in stops), len(ids))
                trace["complete"] = end == len(record.answer_ids)
                return torch.cat((input_ids, input_ids.new_tensor([ids[:end]])), dim=1), trace
            options["_prefill"] = logits, cache
    return model.generate(input_ids, **options), trace
