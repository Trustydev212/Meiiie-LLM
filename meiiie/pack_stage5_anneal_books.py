"""Build a zero-leak high-craft Literary + Public Books WSD cooldown anneal bin for Stage 5."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer

from meiiie.dedup_audit import documents, file_sha256

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = ROOT / "assets/tokenizers/vn-bpe-32768-v2/tokenizer.json"
STAGE5_TRAIN = ROOT / "runs/stage5_midtrain_1_2b/midtrain_train.bin"
PUBLIC_BOOKS_DIR = ROOT / "assets/public_books"
OUT_DIR = ROOT / "runs/stage5_anneal_books"


def encode_public_books(tok: Tokenizer) -> list[np.ndarray]:
    eos_id = tok.token_to_id("<eos>")
    tag_map = {
        "vi_wikisource_clean.jsonl": tok.token_to_id("<|vanhoc|>"),
        "vi_wikibooks_clean.jsonl": tok.token_to_id("<|kienthuc|>"),
        "vi_wikiquote_clean.jsonl": tok.token_to_id("<|tanvan|>"),
    }
    docs: list[np.ndarray] = []
    for fname, tag_id in tag_map.items():
        path = PUBLIC_BOOKS_DIR / fname
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                text = (row.get("text") or "").strip()
                if len(text) < 80:
                    continue
                ids = tok.encode(text, add_special_tokens=False).ids
                if len(ids) < 24:
                    continue
                arr = np.empty(len(ids) + 2, dtype=np.uint16)
                arr[0] = tag_id
                arr[1:-1] = np.asarray(ids, dtype=np.uint16)
                arr[-1] = eos_id
                docs.append(arr)
    return docs


def main(target_tokens: int = 120_000_000, book_repeats: int = 2, seed: int = 20261204) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(TOKENIZER))
    eos_id = tok.token_to_id("<eos>")
    keep_tags = {
        tok.token_to_id("<|vanhoc|>"),
        tok.token_to_id("<|tanvan|>"),
        tok.token_to_id("<|hoithoai|>"),
    }

    pub_docs = encode_public_books(tok)
    pub_tok_once = sum(len(d) for d in pub_docs)
    print(f"[public_books] {len(pub_docs):,} docs | {pub_tok_once:,} tokens (x{book_repeats} = {pub_tok_once * book_repeats:,})", flush=True)

    # Collect high-craft Books + Culture + Dialogue whole documents from audited Stage 5 train.bin
    selected: list[np.ndarray] = []
    for _ in range(book_repeats):
        selected.extend(pub_docs)
    total_tok = pub_tok_once * book_repeats

    corpus_docs = 0
    for _, ids in documents(STAGE5_TRAIN, tok.get_vocab_size()):
        if len(ids) < 64:
            continue
        if int(ids[0]) not in keep_tags:
            continue
        arr = np.empty(len(ids) + 1, dtype=np.uint16)
        arr[:-1] = ids
        arr[-1] = eos_id
        selected.append(arr)
        total_tok += len(arr)
        corpus_docs += 1
        if total_tok >= target_tokens:
            break

    rng = random.Random(seed)
    rng.shuffle(selected)

    out_bin = OUT_DIR / "anneal_books_v1.bin"
    with out_bin.open("wb") as fh:
        for arr in selected:
            fh.write(arr.tobytes())

    manifest = {
        "version": "stage5_anneal_books_v1",
        "out_bin": str(out_bin),
        "bytes": out_bin.stat().st_size,
        "tokens": total_tok,
        "public_books_docs": len(pub_docs),
        "public_books_tokens_once": pub_tok_once,
        "public_books_repeats": book_repeats,
        "stage5_highcraft_docs": corpus_docs,
        "sha256": file_sha256(out_bin),
        "source_stage5_train_sha256": file_sha256(STAGE5_TRAIN),
        "seed": seed,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
