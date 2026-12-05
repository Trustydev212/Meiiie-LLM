"""Stream cleaned Vietnamese Parquet into packed uint16 train/anneal/eval memmap binaries.

Supports single-process streaming (--workers 1) and multi-core shard-parallel packing
(--workers N). Guarantees zero exact content overlap between train and eval via
hash-bucket splitting assigned before deduplication.
"""

from __future__ import annotations

import argparse
import array
from concurrent.futures import ProcessPoolExecutor
import glob
import json
import os
from pathlib import Path
import shutil
import time

import pyarrow.parquet as pq

from meiiie.data_clean import clean_document, iter_clean_parquet


def _pack_single_shard(job: tuple) -> dict:
    (
        shard_path,
        shard_idx,
        tokenizer_path,
        quality_filter_path,
        min_quality,
        anneal_threshold,
        drop_cn_webnovel,
        tmp_dir,
    ) = job
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(tokenizer_path)
    eos_id = tok.token_to_id("<eos>")
    vocab_size = tok.get_vocab_size()
    typecode = "H" if vocab_size <= 65535 else "I"

    scorer = None
    if quality_filter_path:
        from meiiie.quality_filter import VietnameseQualityScorer

        scorer = VietnameseQualityScorer.load(quality_filter_path)

    tmp = Path(tmp_dir)
    tr_path = tmp / f"shard_{shard_idx:04d}_train.bin"
    an_path = tmp / f"shard_{shard_idx:04d}_anneal.bin"
    ev_path = tmp / f"shard_{shard_idx:04d}_eval.bin"

    seen_local: set[str] = set()
    train_hashes: list[str] = []
    eval_hashes: list[str] = []
    tr_tokens = an_tokens = ev_tokens = ev_chars = ev_bytes = 0
    tr_docs = an_docs = ev_docs = low_q = 0
    tr_buf = array.array(typecode)
    an_buf = array.array(typecode)
    ev_buf = array.array(typecode)
    pending: list = []

    def flush(f_tr, f_an, f_ev) -> None:
        nonlocal tr_buf, an_buf, ev_buf, tr_tokens, an_tokens, ev_tokens, ev_chars, ev_bytes
        nonlocal tr_docs, an_docs, ev_docs, low_q
        if not pending:
            return
        scores = scorer.score_batch([r.text for r in pending]) if scorer is not None else None
        kept = []
        kept_sc = []
        for i, r in enumerate(pending):
            sc = scores[i].final_score if scores is not None else 1.0
            if r.split != "eval" and scorer is not None and sc < min_quality:
                low_q += 1
                continue
            kept.append(r)
            kept_sc.append(sc)
        if kept:
            encoded = tok.encode_batch([r.text for r in kept], add_special_tokens=False)
            for res, sc, enc in zip(kept, kept_sc, encoded):
                tag_id = tok.token_to_id(res.domain_tag)
                ids = ([tag_id] if tag_id is not None else []) + enc.ids
                ids.append(eos_id)
                if res.split == "eval":
                    eval_hashes.append(res.doc_hash)
                    ev_buf.extend(ids)
                    ev_tokens += len(ids)
                    ev_chars += len(res.text)
                    ev_bytes += len(res.text.encode("utf-8"))
                    ev_docs += 1
                else:
                    train_hashes.append(res.doc_hash)
                    tr_buf.extend(ids)
                    tr_tokens += len(ids)
                    tr_docs += 1
                    if scorer is not None and sc >= anneal_threshold:
                        an_buf.extend(ids)
                        an_tokens += len(ids)
                        an_docs += 1
            if len(tr_buf) >= 1_000_000:
                tr_buf.tofile(f_tr)
                tr_buf = array.array(typecode)
            if len(an_buf) >= 1_000_000:
                an_buf.tofile(f_an)
                an_buf = array.array(typecode)
            if len(ev_buf) >= 1_000_000:
                ev_buf.tofile(f_ev)
                ev_buf = array.array(typecode)
        pending.clear()

    pf = pq.ParquetFile(shard_path)
    with tr_path.open("wb") as f_tr, an_path.open("wb") as f_an, ev_path.open("wb") as f_ev:
        for batch in pf.iter_batches(batch_size=4096, columns=["text", "domain"]):
            for t, d in zip(batch.column(0).to_pylist(), batch.column(1).to_pylist()):
                res = clean_document(t or "", d or "", drop_cn_webnovel=drop_cn_webnovel)
                if not res.kept or res.doc_hash in seen_local:
                    continue
                seen_local.add(res.doc_hash)
                pending.append(res)
                if len(pending) >= 512:
                    flush(f_tr, f_an, f_ev)
        flush(f_tr, f_an, f_ev)
        if tr_buf:
            tr_buf.tofile(f_tr)
        if an_buf:
            an_buf.tofile(f_an)
        if ev_buf:
            ev_buf.tofile(f_ev)

    return {
        "shard_idx": shard_idx,
        "tr_path": str(tr_path),
        "an_path": str(an_path),
        "ev_path": str(ev_path),
        "tr_docs": tr_docs,
        "tr_tokens": tr_tokens,
        "an_docs": an_docs,
        "an_tokens": an_tokens,
        "ev_docs": ev_docs,
        "ev_tokens": ev_tokens,
        "ev_chars": ev_chars,
        "ev_bytes": ev_bytes,
        "low_q": low_q,
        "train_hashes": train_hashes,
        "eval_hashes": eval_hashes,
    }


def _concat_files(src_paths: list[str], dst_path: Path) -> None:
    with dst_path.open("wb") as fout:
        for p in src_paths:
            src = Path(p)
            if src.exists() and src.stat().st_size > 0:
                with src.open("rb") as fin:
                    shutil.copyfileobj(fin, fout, length=8 * 1024 * 1024)


def pack_parquet_to_bins(
    parquet_dir: str,
    tokenizer_path: str,
    output_dir: str,
    max_docs: int | None = None,
    max_train_tokens: int | None = None,
    drop_cn_webnovel: bool = True,
    quality_filter_path: str | None = None,
    min_quality: float = 0.45,
    anneal_threshold: float = 0.65,
    workers: int = 1,
    num_shards: int | None = None,
) -> dict:
    try:
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise RuntimeError(
            "HuggingFace `tokenizers` is required for binary packing. Install with: py -m pip install tokenizers"
        ) from exc

    tok = Tokenizer.from_file(tokenizer_path)
    eos_id = tok.token_to_id("<eos>")
    if eos_id is None:
        raise ValueError("Tokenizer must define an <eos> token")
    vocab_size = tok.get_vocab_size()
    typecode = "H" if vocab_size <= 65535 else "I"
    dtype_name = "uint16" if typecode == "H" else "uint32"

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    train_path = out / "train.bin"
    anneal_path = out / "anneal.bin"
    eval_path = out / "eval.bin"

    # Multi-worker shard-parallel fast path (when not capped by exact row count)
    if workers > 1 and max_docs is None:
        t0 = time.time()
        all_files = sorted(glob.glob(os.path.join(parquet_dir, "*.parquet")))
        if num_shards is not None and num_shards < len(all_files):
            indices = [int(i * (len(all_files) - 1) / max(num_shards - 1, 1)) for i in range(num_shards)]
            selected = [(all_files[i], i) for i in indices]
        else:
            selected = [(f, i) for i, f in enumerate(all_files)]

        tmp_dir = out / "_tmp_shards"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        jobs = [
            (
                fpath,
                sidx,
                tokenizer_path,
                quality_filter_path,
                min_quality,
                anneal_threshold,
                drop_cn_webnovel,
                str(tmp_dir),
            )
            for fpath, sidx in selected
        ]

        results = []
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for res in ex.map(_pack_single_shard, jobs):
                results.append(res)
                print(
                    f"  [shard {res['shard_idx']:03d}] +{res['tr_tokens']:,} train tok, "
                    f"+{res['an_tokens']:,} anneal tok ({time.time()-t0:.1f}s)",
                    flush=True,
                )

        # Deterministic merge order
        results.sort(key=lambda r: r["shard_idx"])
        _concat_files([r["tr_path"] for r in results], train_path)
        _concat_files([r["an_path"] for r in results], anneal_path)
        _concat_files([r["ev_path"] for r in results], eval_path)
        shutil.rmtree(tmp_dir, ignore_errors=True)

        # Copy tokenizer into bundle so folder is self-contained for Kaggle upload
        shutil.copy2(tokenizer_path, out / "tokenizer.json")

        train_hashes = {h for r in results for h in r["train_hashes"]}
        eval_hashes = {h for r in results for h in r["eval_hashes"]}
        overlap = len(train_hashes & eval_hashes)
        assert overlap == 0, f"Train/eval hash overlap detected: {overlap}"

        manifest = {
            "dtype": dtype_name,
            "vocab_size": vocab_size,
            "eos_token_id": eos_id,
            "shards_packed": len(results),
            "shard_indices": [r["shard_idx"] for r in results],
            "workers": workers,
            "elapsed_sec": round(time.time() - t0, 2),
            "quality_filter": quality_filter_path,
            "min_quality": min_quality if quality_filter_path else None,
            "anneal_threshold": anneal_threshold if quality_filter_path else None,
            "train_docs": sum(r["tr_docs"] for r in results),
            "train_tokens": sum(r["tr_tokens"] for r in results),
            "anneal_docs": sum(r["an_docs"] for r in results),
            "anneal_tokens": sum(r["an_tokens"] for r in results),
            "docs_filtered_low_quality": sum(r["low_q"] for r in results),
            "eval_docs": sum(r["ev_docs"] for r in results),
            "eval_tokens": sum(r["ev_tokens"] for r in results),
            "eval_chars": sum(r["ev_chars"] for r in results),
            "eval_bytes": sum(r["ev_bytes"] for r in results),
            "train_eval_exact_overlap": overlap,
        }
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return manifest

    # Single-process streaming path (supports exact max_docs / max_train_tokens)
    scorer = None
    if quality_filter_path:
        from meiiie.quality_filter import VietnameseQualityScorer

        scorer = VietnameseQualityScorer.load(quality_filter_path)

    seen_hashes: set[str] = set()
    train_hashes_set: set[str] = set()
    eval_hashes_set: set[str] = set()
    train_tokens = anneal_tokens = eval_tokens = eval_chars = eval_bytes = 0
    docs_train = docs_anneal = docs_eval = docs_filtered_low_quality = 0

    train_buf = array.array(typecode)
    anneal_buf = array.array(typecode)
    eval_buf = array.array(typecode)
    FLUSH_THRESHOLD = 1_000_000
    ENCODE_BATCH = 512
    pending_docs: list = []

    def flush_pending(f_tr, f_an, f_ev) -> None:
        nonlocal train_buf, anneal_buf, eval_buf
        nonlocal train_tokens, anneal_tokens, eval_tokens, eval_chars, eval_bytes
        nonlocal docs_train, docs_anneal, docs_eval, docs_filtered_low_quality
        if not pending_docs:
            return
        scores = scorer.score_batch([r.text for r in pending_docs]) if scorer is not None else None
        kept_batch = []
        kept_scores = []
        for idx, r in enumerate(pending_docs):
            sc = scores[idx].final_score if scores is not None else 1.0
            if r.split != "eval" and scorer is not None and sc < min_quality:
                docs_filtered_low_quality += 1
                continue
            kept_batch.append(r)
            kept_scores.append(sc)

        if kept_batch:
            encoded = tok.encode_batch([r.text for r in kept_batch], add_special_tokens=False)
            for res, sc, enc in zip(kept_batch, kept_scores, encoded):
                tag_id = tok.token_to_id(res.domain_tag)
                ids = ([tag_id] if tag_id is not None else []) + enc.ids
                ids.append(eos_id)
                if res.split == "eval":
                    eval_hashes_set.add(res.doc_hash)
                    eval_buf.extend(ids)
                    eval_tokens += len(ids)
                    eval_chars += len(res.text)
                    eval_bytes += len(res.text.encode("utf-8"))
                    docs_eval += 1
                    if len(eval_buf) >= FLUSH_THRESHOLD:
                        eval_buf.tofile(f_ev)
                        eval_buf = array.array(typecode)
                else:
                    if max_train_tokens is not None and train_tokens >= max_train_tokens:
                        continue
                    train_hashes_set.add(res.doc_hash)
                    train_buf.extend(ids)
                    train_tokens += len(ids)
                    docs_train += 1
                    if len(train_buf) >= FLUSH_THRESHOLD:
                        train_buf.tofile(f_tr)
                        train_buf = array.array(typecode)
                    if scorer is not None and sc >= anneal_threshold:
                        anneal_buf.extend(ids)
                        anneal_tokens += len(ids)
                        docs_anneal += 1
                        if len(anneal_buf) >= FLUSH_THRESHOLD:
                            anneal_buf.tofile(f_an)
                            anneal_buf = array.array(typecode)
        pending_docs.clear()

    with train_path.open("wb") as f_tr, anneal_path.open("wb") as f_an, eval_path.open("wb") as f_ev:
        for res in iter_clean_parquet(parquet_dir, max_rows=max_docs, drop_cn_webnovel=drop_cn_webnovel):
            if not res.kept or res.doc_hash in seen_hashes:
                continue
            seen_hashes.add(res.doc_hash)
            pending_docs.append(res)
            if len(pending_docs) >= ENCODE_BATCH:
                flush_pending(f_tr, f_an, f_ev)
        flush_pending(f_tr, f_an, f_ev)

        if train_buf:
            train_buf.tofile(f_tr)
        if anneal_buf:
            anneal_buf.tofile(f_an)
        if eval_buf:
            eval_buf.tofile(f_ev)

    overlap = len(train_hashes_set & eval_hashes_set)
    assert overlap == 0, f"Train/eval hash overlap detected: {overlap}"

    manifest = {
        "dtype": dtype_name,
        "vocab_size": vocab_size,
        "eos_token_id": eos_id,
        "quality_filter": quality_filter_path,
        "min_quality": min_quality if scorer is not None else None,
        "train_docs": docs_train,
        "train_tokens": train_tokens,
        "anneal_docs": docs_anneal,
        "anneal_tokens": anneal_tokens,
        "docs_filtered_low_quality": docs_filtered_low_quality,
        "eval_docs": docs_eval,
        "eval_tokens": eval_tokens,
        "eval_chars": eval_chars,
        "eval_bytes": eval_bytes,
        "train_eval_exact_overlap": overlap,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack cleaned Vietnamese Parquet into train.bin, anneal.bin, and eval.bin.")
    parser.add_argument(
        "--parquet-dir",
        default=r"D:\Meiiie\data\vietnamese_curated_postfilter_v3_3_exact_dedup_v1\data",
    )
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-docs", type=int, default=None)
    parser.add_argument("--max-train-tokens", type=int, default=None)
    parser.add_argument("--quality-filter", default=None)
    parser.add_argument("--min-quality", type=float, default=0.45)
    parser.add_argument("--anneal-threshold", type=float, default=0.65)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--num-shards", type=int, default=None)
    args = parser.parse_args()

    manifest = pack_parquet_to_bins(
        parquet_dir=args.parquet_dir,
        tokenizer_path=args.tokenizer,
        output_dir=args.output_dir,
        max_docs=args.max_docs,
        max_train_tokens=args.max_train_tokens,
        quality_filter_path=args.quality_filter,
        min_quality=args.min_quality,
        anneal_threshold=args.anneal_threshold,
        workers=args.workers,
        num_shards=args.num_shards,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
