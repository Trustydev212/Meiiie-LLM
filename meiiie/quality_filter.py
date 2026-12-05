"""Model-based Vietnamese prose & literary quality classifier (FineWeb2-HQ / DCLM style).

Trains a fast TF-IDF + LogisticRegression scorer on contrastive high-quality vs noisy
Vietnamese slices (or explicit LLM/human labels) to separate rich Vietnamese prose,
literature, culture, and science from tabloid gossip, crime briefs, and SEO spam.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import glob
import json
import os
from pathlib import Path
import pickle
import re

import numpy as np
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from meiiie.data_clean import clean_document
from meiiie.eval_vn import sentence_length_stats, vietnamese_ai_slop_hits

TABLOID_NOISE_RE = re.compile(
    r"(gây sốt|cộng đồng mạng|dân mạng|khoe vòng|nóng bỏng|hot girl|bắt giữ đối tượng|"
    r"cơ quan điều tra|tại cơ quan công an|siêu trộm|chân dài|đại gia|scandal|"
    r"giảm giá sốc|khuyến mãi|ưu đãi cực|mua ngay|liên hệ tư vấn|dự án căn hộ|"
    r"bán đất|cho thuê căn hộ|lãi suất vay|kèo nhà cái|soi cầu|xổ số)",
    re.IGNORECASE,
)
HIGH_QUALITY_HINT_RE = re.compile(
    r"(văn học|tác phẩm|nhà văn|nhà thơ|tản văn|tùy bút|tiểu thuyết|truyện ngắn|thi ca|"
    r"lịch sử|triết học|khoa học|nghiên cứu|phân tích|nghệ thuật|văn hóa|di sản|"
    r"thế kỷ|truyền thống|tư tưởng|bài thơ|câu thơ|nhịp điệu|ngôn ngữ|tác giả)",
    re.IGNORECASE,
)
# Plain-word Vietnamese literary & narrative cues (fixes v1's academic-keyword bias against Thach Lam / Nam Cao style prose)
LITERARY_NARRATIVE_RE = re.compile(
    r"(lặng lẽ|bâng khuâng|man mác|thoang thoảng|xào xạc|lấp lánh|hiu hắt|mênh mông|"
    r"con ngõ|mái hiên|khói bếp|bóng chiều|mùi đất|sương sớm|nắng vàng|tiếng mưa|"
    r"ánh đèn|cơn gió|làng quê|bến sông|ngồi lặng|nhìn ra|khẽ cười|thở dài|ký ức|tuổi thơ)",
    re.IGNORECASE,
)
HIGH_DOMAINS = frozenset({"Books_and_Literature", "Science", "People_and_Society", "Jobs_and_Education", "Arts_and_Entertainment"})
LOW_DOMAINS = frozenset({"Shopping", "Real_Estate", "Online_Communities", "Internet_and_Telecom", "Autos_and_Vehicles"})


@dataclass
class QualityScore:
    prob: float
    literary_bonus: float
    final_score: float


def structural_literary_bonus(text: str) -> float:
    """Small deterministic adjustment rewarding varied Vietnamese prose rhythm and zero AI slop."""
    mean_len, std_len = sentence_length_stats(text[:3000])
    slop = vietnamese_ai_slop_hits(text[:3000])
    bonus = 0.0
    if 8.0 <= mean_len <= 32.0 and std_len >= 4.0:
        bonus += 0.06
    if len(text) >= 1500 and text.count("\n") >= 3:
        bonus += 0.04
    if TABLOID_NOISE_RE.search(text[:1200]):
        bonus -= 0.18
    if slop > 0:
        bonus -= min(0.20, 0.06 * slop)
    return bonus


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=40000,
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                    strip_accents=None,  # NEVER strip Vietnamese diacritics!
                ),
            ),
            ("clf", LogisticRegression(C=1.5, max_iter=300, class_weight="balanced")),
        ]
    )


class VietnameseQualityScorer:
    def __init__(self, pipeline: Pipeline) -> None:
        self.pipeline = pipeline

    def score_batch(self, texts: list[str]) -> list[QualityScore]:
        if not texts:
            return []
        probs = self.pipeline.predict_proba([t[:2500] for t in texts])[:, 1]
        out: list[QualityScore] = []
        for t, p in zip(texts, probs):
            b = structural_literary_bonus(t)
            final = float(np.clip(float(p) + b, 0.0, 1.0))
            out.append(QualityScore(prob=float(p), literary_bonus=b, final_score=final))
        return out

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("wb") as f:
            pickle.dump(self.pipeline, f)

    @classmethod
    def load(cls, path: str | Path) -> "VietnameseQualityScorer":
        with Path(path).open("rb") as f:
            return cls(pickle.load(f))


def bootstrap_from_parquet(
    parquet_dir: str,
    max_pos: int = 2400,
    max_neg: int = 2400,
    num_shards: int = 12,
    balanced_literary: bool = False,
) -> tuple[VietnameseQualityScorer, dict]:
    """Bootstrap a fast DCLM/FineWeb2-HQ style classifier from high-confidence contrastive slices.

    When balanced_literary=True (v2), splits positive examples evenly between academic/cultural prose
    and plain-word Vietnamese literary/narrative prose so everyday short stories are scored fairly.
    """
    files = sorted(glob.glob(os.path.join(parquet_dir, "*.parquet")))
    n_pick = min(num_shards, len(files))
    indices = [int(i * (len(files) - 1) / max(n_pick - 1, 1)) for i in range(n_pick)]
    per_shard_pos = max_pos // n_pick + 1
    per_shard_neg = max_neg // n_pick + 1

    pos_texts: list[str] = []
    neg_texts: list[str] = []
    pos_lit_count = 0
    pos_acad_count = 0
    for idx in indices:
        s_pos = 0
        s_neg = 0
        pf = pq.ParquetFile(files[idx])
        for batch in pf.iter_batches(batch_size=4096, columns=["text", "domain"]):
            for t, d in zip(batch.column(0).to_pylist(), batch.column(1).to_pylist()):
                if not t or len(t) < 300:
                    continue
                head_raw = t[:2200]
                has_tabloid = bool(TABLOID_NOISE_RE.search(head_raw))
                is_acad_pos = (d in HIGH_DOMAINS) and (len(t) >= 1200) and bool(HIGH_QUALITY_HINT_RE.search(head_raw)) and not has_tabloid
                is_lit_pos = (
                    balanced_literary
                    and (d in {"Books_and_Literature", "Arts_and_Entertainment", "People_and_Society"})
                    and (len(t) >= 900)
                    and not has_tabloid
                    and len(LITERARY_NARRATIVE_RE.findall(head_raw)) >= 2
                )
                want_pos = (
                    (s_pos < per_shard_pos)
                    and (len(pos_texts) < max_pos)
                    and (
                        (is_lit_pos and pos_lit_count <= pos_acad_count + 100)
                        or (is_acad_pos and (not balanced_literary or pos_acad_count <= max_pos // 2))
                    )
                )
                want_neg = (not want_pos) and (s_neg < per_shard_neg) and (len(neg_texts) < max_neg) and ((d in LOW_DOMAINS) or has_tabloid)
                if not (want_pos or want_neg):
                    continue
                res = clean_document(t, d or "", drop_cn_webnovel=True)
                if not res.kept or res.split == "eval":
                    continue
                if want_pos:
                    if is_lit_pos:
                        mean_l, std_l = sentence_length_stats(res.text[:2500])
                        if not (7.0 <= mean_l <= 34.0 and std_l >= 4.0):
                            continue
                        pos_lit_count += 1
                    else:
                        pos_acad_count += 1
                    pos_texts.append(res.text[:2500])
                    s_pos += 1
                else:
                    neg_texts.append(res.text[:2500])
                    s_neg += 1
            if s_pos >= per_shard_pos and s_neg >= per_shard_neg:
                break
        if len(pos_texts) >= max_pos and len(neg_texts) >= max_neg:
            break

    n = min(len(pos_texts), len(neg_texts))
    if n < 50:
        raise RuntimeError(f"Insufficient contrastive samples: pos={len(pos_texts)}, neg={len(neg_texts)}")

    X = pos_texts[:n] + neg_texts[:n]
    y = np.array([1] * n + [0] * n, dtype=np.int64)
    rng = np.random.default_rng(20261130 if balanced_literary else 20261128)
    perm = rng.permutation(len(X))
    cut = int(0.9 * len(X))
    tr_idx, va_idx = perm[:cut], perm[cut:]

    pipe = build_pipeline()
    pipe.fit([X[i] for i in tr_idx], y[tr_idx])
    va_acc = float(pipe.score([X[i] for i in va_idx], y[va_idx]))

    stats = {
        "pos_samples": n,
        "neg_samples": n,
        "pos_literary_narrative": pos_lit_count,
        "pos_academic_cultural": pos_acad_count,
        "balanced_literary": balanced_literary,
        "val_accuracy": round(va_acc, 4),
        "vocab_features": len(pipe.named_steps["tfidf"].vocabulary_),
    }
    return VietnameseQualityScorer(pipe), stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & audit Vietnamese quality classifier.")
    parser.add_argument(
        "--parquet-dir",
        default=r"D:\Meiiie\data\vietnamese_curated_postfilter_v3_3_exact_dedup_v1\data",
    )
    parser.add_argument("--save", default=r"D:\Meiiie\assets\filters\vn_quality_v1.pkl")
    parser.add_argument("--balanced-literary", action="store_true", help="Enable v2 two-prong academic + plain-word literary sampling.")
    parser.add_argument("--audit-docs", type=int, default=2000)
    args = parser.parse_args()

    scorer, stats = bootstrap_from_parquet(args.parquet_dir, balanced_literary=args.balanced_literary)
    scorer.save(args.save)

    # Audit on fresh shard 100 (disjoint if shards don't overlap, and print top-3 vs bottom-3)
    files = sorted(glob.glob(os.path.join(args.parquet_dir, "*.parquet")))
    audit_file = files[min(100, len(files) - 1)]
    pf = pq.ParquetFile(audit_file)
    batch = next(pf.iter_batches(batch_size=args.audit_docs, columns=["text", "domain"]))
    docs = []
    for t, d in zip(batch.column(0).to_pylist(), batch.column(1).to_pylist()):
        res = clean_document(t or "", d or "", drop_cn_webnovel=True)
        if res.kept:
            docs.append((d or "", res.text))

    scores = scorer.score_batch([t for _, t in docs])
    vals = np.array([s.final_score for s in scores])
    ranked = sorted(zip(scores, docs), key=lambda x: x[0].final_score)

    report = {
        "classifier_stats": stats,
        "saved_to": args.save,
        "audit_kept_docs": len(docs),
        "score_percentiles": {
            "p10": round(float(np.percentile(vals, 10)), 3),
            "p25": round(float(np.percentile(vals, 25)), 3),
            "p50": round(float(np.percentile(vals, 50)), 3),
            "p75": round(float(np.percentile(vals, 75)), 3),
            "p90": round(float(np.percentile(vals, 90)), 3),
        },
        "keep_rate_ge_0_45": round(float((vals >= 0.45).mean()), 4),
        "keep_rate_ge_0_65_anneal": round(float((vals >= 0.65).mean()), 4),
        "top3_samples": [
            {"score": round(s.final_score, 3), "domain": d, "snippet": t[:160].replace("\n", " | ")}
            for s, (d, t) in ranked[-3:][::-1]
        ],
        "bottom3_samples": [
            {"score": round(s.final_score, 3), "domain": d, "snippet": t[:160].replace("\n", " | ")}
            for s, (d, t) in ranked[:3]
        ],
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
