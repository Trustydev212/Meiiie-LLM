"""Vietnamese-first NFC Byte-Level BPE tokenizer trainer and compression verifier."""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
from pathlib import Path
import unicodedata
from typing import Iterator

import pyarrow.parquet as pq

from meiiie.data_clean import clean_document

SPECIAL_TOKENS = [
    "<pad>",
    "<unk>",
    "<bos>",
    "<eos>",
    "<|user|>",
    "<|assistant|>",
    "<|system|>",
    "<|end|>",
    "<|vanhoc|>",
    "<|tanvan|>",
    "<|tho|>",
    "<|hoithoai|>",
    "<|kienthuc|>",
    "<|english|>",
]

KIEU_BENCHMARK = (
    "Trăm năm trong cõi người ta,\n"
    "Chữ tài chữ mệnh khéo là ghét nhau.\n"
    "Trải qua một cuộc bể dâu,\n"
    "Những điều trông thấy mà đau đớn lòng.\n"
    "Lạ gì bỉ sắc tư phong,\n"
    "Trời xanh quen thói má hồng đánh ghen.\n"
    "Cảo thơm lần giở trước đèn,\n"
    "Phong tình cổ lục còn truyền sử xanh.\n"
    "Rằng năm Gia Tĩnh triều Minh,\n"
    "Bốn phương phẳng lặng, hai kinh vững vàng.\n"
    "Có nhà viên ngoại họ Vương,\n"
    "Gia tư nghĩ cũng thường thường bậc trung.\n"
    "Một trai con thứ rốt lòng,\n"
    "Vương Quan là chữ, nối dòng nho gia.\n"
    "Đầu lòng hai ả tố nga,\n"
    "Thúy Kiều là chị, em là Thúy Vân.\n"
)


class ByteFallbackCodec:
    """Zero-dependency UTF-8 byte codec (vocab=264) for CPU smoke tests and unit tests."""

    def __init__(self) -> None:
        self.pad_id = 0
        self.unk_id = 1
        self.bos_id = 2
        self.eos_id = 3
        self.offset = 8
        self.vocab_size = 264

    def encode(self, text: str, add_eos: bool = True) -> list[int]:
        raw = unicodedata.normalize("NFC", text).encode("utf-8")
        ids = [b + self.offset for b in raw]
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: list[int]) -> str:
        buf = bytearray(i - self.offset for i in ids if self.offset <= i < self.offset + 256)
        return buf.decode("utf-8", errors="replace")


def iter_train_only_samples(
    parquet_dir: str,
    target_mb: float = 150.0,
    num_shards: int = 24,
) -> tuple[list[str], list[str], dict]:
    """Stream balanced clean train-only Vietnamese docs across evenly spaced shards + small eval prose probe."""
    files = sorted(glob.glob(os.path.join(parquet_dir, "*.parquet")))
    if not files:
        raise FileNotFoundError(f"No parquet files found in {parquet_dir}")
    n_pick = min(num_shards, len(files))
    indices = [int(i * (len(files) - 1) / max(n_pick - 1, 1)) for i in range(n_pick)]
    per_shard_bytes = int((target_mb * 1024 * 1024) / n_pick)

    train_texts: list[str] = []
    eval_probe: list[str] = []
    seen_hashes: set[str] = set()
    total_bytes = 0
    eval_skipped = 0

    for idx in indices:
        shard_bytes = 0
        pf = pq.ParquetFile(files[idx])
        for batch in pf.iter_batches(batch_size=4096, columns=["text", "domain"]):
            for t, d in zip(batch.column(0).to_pylist(), batch.column(1).to_pylist()):
                res = clean_document(t or "", d or "", drop_cn_webnovel=True)
                if not res.kept or res.doc_hash in seen_hashes:
                    continue
                seen_hashes.add(res.doc_hash)
                if res.split == "eval":
                    eval_skipped += 1
                    if len(eval_probe) < 60:
                        eval_probe.append(res.text)
                    continue
                b = len(res.text.encode("utf-8"))
                train_texts.append(res.text)
                shard_bytes += b
                total_bytes += b
                if shard_bytes >= per_shard_bytes:
                    break
            if shard_bytes >= per_shard_bytes:
                break

    stats = {
        "shards_sampled": n_pick,
        "train_docs": len(train_texts),
        "train_mb": round(total_bytes / (1024 * 1024), 2),
        "eval_docs_excluded": eval_skipped,
        "eval_probe_docs": len(eval_probe),
    }
    return train_texts, eval_probe, stats


def audit_tokenizer(tok, eval_probe: list[str]) -> dict:
    syls = [w.strip(".,!?;:\"'()[]") for w in KIEU_BENCHMARK.split() if w.strip(".,!?;:\"'()[]")]
    split_syls = sum(1 for s in syls if len(tok.encode(" " + s, add_special_tokens=False).ids) > 1)
    kieu_toks = len(tok.encode(KIEU_BENCHMARK, add_special_tokens=False).ids)

    report: dict = {
        "actual_vocab_size": tok.get_vocab_size(),
        "kieu_tokens_per_syllable": round(kieu_toks / len(syls), 4),
        "kieu_split_syllable_rate": round(split_syls / len(syls), 4),
    }
    if eval_probe:
        p_bytes = sum(len(t.encode("utf-8")) for t in eval_probe)
        p_words = sum(len(t.split()) for t in eval_probe)
        p_toks = sum(len(tok.encode(t, add_special_tokens=False).ids) for t in eval_probe)
        t_per_w = p_toks / max(p_words, 1)
        report["prose_bytes_per_token"] = round(p_bytes / max(p_toks, 1), 4)
        report["prose_tokens_per_syllable"] = round(t_per_w, 4)
        report["ctx1024_syllables"] = round(1024.0 / t_per_w, 1)
        report["ctx2048_syllables"] = round(2048.0 / t_per_w, 1)
        # Roundtrip exact UTF-8 NFC verification
        sample = eval_probe[0][:500]
        roundtrip = tok.decode(tok.encode(sample, add_special_tokens=False).ids)
        report["roundtrip_exact"] = (roundtrip == sample)
    return report


def train_vietnamese_bpe_from_iter(
    train_texts: list[str],
    eval_probe: list[str],
    output_dir: str,
    vocab_size: int = 32768,
    source_stats: dict | None = None,
) -> dict:
    try:
        from tokenizers import Tokenizer
        from tokenizers.decoders import ByteLevel as ByteLevelDecoder
        from tokenizers.models import BPE
        from tokenizers.normalizers import NFC
        from tokenizers.pre_tokenizers import ByteLevel
        from tokenizers.trainers import BpeTrainer
    except ImportError as exc:
        raise RuntimeError(
            "HuggingFace `tokenizers` is required to train BPE. Install with: py -m pip install tokenizers"
        ) from exc

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    tok = Tokenizer(BPE(unk_token="<unk>"))
    tok.normalizer = NFC()
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.decoder = ByteLevelDecoder()

    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=3,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(iter(train_texts), trainer=trainer, length=len(train_texts))
    tok_path = out / "tokenizer.json"
    tok.save(str(tok_path))

    sha = hashlib.sha256(tok_path.read_bytes()).hexdigest()
    report = {
        "requested_vocab_size": vocab_size,
        "tokenizer_sha256": sha,
        "special_tokens": {s: tok.token_to_id(s) for s in SPECIAL_TOKENS},
        "source_stats": source_stats or {},
        **audit_tokenizer(tok, eval_probe),
        "tokenizer_path": str(tok_path),
    }
    (out / "audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Vietnamese-first NFC Byte-Level BPE tokenizer from Parquet.")
    parser.add_argument(
        "--parquet-dir",
        default=r"D:\Meiiie\data\vietnamese_curated_postfilter_v3_3_exact_dedup_v1\data",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--vocab-size", type=int, default=16384)
    parser.add_argument("--target-mb", type=float, default=150.0)
    parser.add_argument("--num-shards", type=int, default=24)
    args = parser.parse_args()

    train_texts, eval_probe, stats = iter_train_only_samples(
        args.parquet_dir, target_mb=args.target_mb, num_shards=args.num_shards
    )
    report = train_vietnamese_bpe_from_iter(
        train_texts, eval_probe, args.output_dir, vocab_size=args.vocab_size, source_stats=stats
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
