"""Audit EOS-packed pilot files and indexed benchmark phrases on CPU."""

import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import islice
import json
from pathlib import Path
import re
import unicodedata

import numpy as np
from tokenizers import Tokenizer

from meiiie.build_sft_data import IDENTITY_EVAL_PROMPTS


ASSETS = Path(__file__).resolve().parents[1] / "assets"
TOKENIZER = ASSETS / "tokenizers/vn-bpe-32768-v2/tokenizer.json"
BENCHMARKS = (
    "vmlu_valid.jsonl", "harness_heldout_v2.jsonl",
    "multiturn_eval_v1.jsonl", "blind_ab_100_v1.jsonl",
    "vivid_idioms_eval_v1.jsonl",
)
TAGS = ("<|kienthuc|>", "<|tanvan|>", "<|tho|>", "<|hoithoai|>", "<|vanhoc|>", "<|english|>")
WORDS = re.compile(r"\w+")


def words(text):
    return WORDS.findall(unicodedata.normalize("NFC", text).casefold())


def grams(tokens):
    return zip(*(islice(tokens, i, None) for i in range(8)))


def normalized_paragraphs(text):
    for line in text.splitlines():
        paragraph = " ".join(unicodedata.normalize("NFC", line).casefold().split())
        if len(paragraph) >= 120:
            yield paragraph


def file_sha256(path):
    with path.open("rb") as source:
        digest = hashlib.sha256()
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
        return digest.hexdigest()


def documents(path, vocab_size, chunk_size=1 << 20):
    """Yield (zero-based token offset, IDs without EOS) across chunk boundaries."""
    size = path.stat().st_size
    if size % 2:
        raise ValueError(f"{path}: incomplete uint16")
    if not size:
        return
    ids = np.memmap(path, dtype="<u2", mode="r")
    start = 0
    for offset in range(0, len(ids), chunk_size):
        chunk = ids[offset:offset + chunk_size]
        if chunk.max() >= vocab_size:
            raise ValueError(f"{path}: out-of-vocabulary ID in chunk at {offset}")
        for end in np.flatnonzero(chunk == 3) + offset:
            yield start, ids[start:end]
            start = int(end) + 1
    if start != len(ids):
        raise ValueError(f"{path}: missing final EOS for document at {start}")


class BenchmarkIndex:
    def __init__(self, directory):
        self.owners = defaultdict(set)
        self.fields = {}
        self.coverage = {}
        paths = [directory / name for name in BENCHMARKS]
        paths.append(directory.parent / "eval_prompts" / "vn_eval_v1.jsonl")
        for path in paths:
            with path.open(encoding="utf-8") as source:
                self._add(path.name, (json.loads(line) for line in source if line.strip()), file_sha256(path))
        prompts = json.dumps(IDENTITY_EVAL_PROMPTS, ensure_ascii=False).encode("utf-8")
        self._add("IDENTITY_EVAL_PROMPTS", ({"id": str(i), "prompt": prompt}
                  for i, prompt in enumerate(IDENTITY_EVAL_PROMPTS)), hashlib.sha256(prompts).hexdigest())

    def overlaps(self, text):
        return not self.owners.keys().isdisjoint(grams(words(text)))

    def _add(self, name, records, sha256):
        rows = eligible = fields = 0
        fields_seen = Counter()
        indexed = set()
        for row in records:
            rows += 1
            row_eligible = False
            if not any(key in row for key in ("question", "prompt", "turns")):
                raise ValueError(f"{name} row {rows}: missing prompt")
            for key in ("question", "prompt", "turns", "choices", "must_any", "forbid_any"):
                value = row.get(key, [])
                for i, field in enumerate([value] if isinstance(value, str) else value):
                    fields_seen[key] += 1
                    tokens = words(field)
                    if len(tokens) < 8:
                        continue
                    row_eligible = True
                    fields += 1
                    label = key if isinstance(value, str) else f"{key}[{i}]"
                    ref = (name, row["id"], label)
                    self.fields[ref] = " " + " ".join(tokens) + " "
                    for gram in grams(tokens):
                        indexed.add(gram)
                        self.owners[gram].add(ref)
            eligible += row_eligible
        self.coverage[name] = dict(rows=rows, eligible_rows=eligible, eligible_fields=fields,
                                   fields_seen=dict(fields_seen), distinct_8grams=len(indexed), sha256=sha256)


def scan_split(path, tok, index, paragraph_counts, eval_paragraphs=None):
    tag_ids = {tok.token_to_id(tag): tag for tag in TAGS}
    vocab_size = tok.get_vocab_size()
    lengths = []
    tags = Counter(dict.fromkeys((*TAGS, "untagged"), 0))
    hashes, packed_hashes = set(), set()
    matched = {name: set() for name in index.coverage}
    rows = {name: set() for name in index.coverage}
    hit_docs = Counter()
    whole_fields = {name: {} for name in index.coverage}
    for offset, ids in documents(path, vocab_size):
        lengths.append(len(ids))
        tag = tag_ids.get(int(ids[0])) if len(ids) else None
        tags[tag or "untagged"] += 1
        packed_hashes.add(hashlib.sha256(ids).digest())
        body = ids[1:] if tag else ids
        text = tok.decode(body.tolist(), skip_special_tokens=False)
        hashes.add(hashlib.sha256(text.encode("utf-8")).digest())
        for paragraph in normalized_paragraphs(text):
            if eval_paragraphs is None or paragraph in eval_paragraphs:
                paragraph_counts[paragraph] += 1
        tokens = words(text)
        hits = index.owners.keys() & grams(tokens)
        if not hits:
            continue
        refs = set()
        for gram in hits:
            for ref in index.owners[gram]:
                refs.add(ref)
                matched[ref[0]].add(gram)
        hit_docs.update({ref[0] for ref in refs})
        normalized = " " + " ".join(tokens) + " "
        for ref in refs:
            name, row_id, field = ref
            rows[name].add(row_id)
            if index.fields[ref] in normalized:
                whole_fields[name].setdefault((row_id, field), offset)

    counts = {}
    for name in index.coverage:
        counts[name] = dict(
            documents_with_hit=hit_docs[name], distinct_matching_8grams=len(matched[name]),
            rows_with_hit=len(rows[name]), matched_row_ids=sorted(rows[name]),
            complete_field_matches=[
                dict(row_id=row_id, field=field, first_doc_token_offset=offset)
                for (row_id, field), offset in sorted(whole_fields[name].items())
            ],
        )
    lengths.sort()
    percentiles = {f"p{p}": lengths[(len(lengths) * p - 1) // 100] if lengths else None
                   for p in (50, 90, 99)}
    stats = dict(sha256=file_sha256(path), packed_tokens=sum(lengths) + len(lengths),
                 documents=len(lengths), empty_documents=lengths.count(0),
                 token_length=dict(**percentiles, max=lengths[-1] if lengths else None),
                 domain_documents=dict(tags), distinct_document_hashes=len(hashes),
                 distinct_packed_document_hashes=len(packed_hashes), benchmarks=counts)
    return stats, hashes, packed_hashes


def audit(directory, benchmark_dir=ASSETS / "benchmarks"):
    tok = Tokenizer.from_file(str(TOKENIZER))
    if tok.token_to_id("<eos>") != 3:
        raise ValueError("Expected <eos> at ID 3")
    index = BenchmarkIndex(benchmark_dir)
    eval_paragraphs, shared = Counter(), Counter()
    evaluation, eval_text, eval_packed = scan_split(directory / "midtrain_eval.bin", tok, index, eval_paragraphs)
    train, train_text, train_packed = scan_split(directory / "midtrain_train.bin", tok, index, shared, eval_paragraphs)
    return {
        "tokenizer": str(TOKENIZER.relative_to(ASSETS).as_posix()),
        "tokenizer_sha256": file_sha256(TOKENIZER), "eos_id": 3,
        "length_method": "Nearest rank in tokens, including any domain tag and excluding EOS.",
        "hash_method": "SHA-256 of decoded UTF-8 body, with only the leading domain tag and EOS removed. "
                       "Packed hash covers original little-endian uint16 IDs including tag, excluding EOS.",
        "benchmark_method": "All contiguous 8-grams of NFC casefolded Unicode word runs within each field "
                            "and decoded document. Question, prompt, turns, choices and rubric phrases "
                            "indexed separately. Complete field matches require at least eight words.",
        "benchmark_index": index.coverage, "train": train, "eval": evaluation,
        "paragraph_method": "Decoded body split at line boundaries, NFC, casefold, collapsed whitespace, >=120 characters.",
        "train_eval_paragraph_overlap": dict(distinct=len(shared), train_occurrences=sum(shared.values()),
                                             eval_occurrences=sum(eval_paragraphs[p] for p in shared)),
        "train_eval_exact_overlap": len(train_text & eval_text),
        "train_eval_exact_packed_overlap": len(train_packed & eval_packed),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", required=True, type=Path)
    args = parser.parse_args()
    report = audit(args.dir)
    target = args.dir / "dedup_audit.json"
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(target)
    print(target)


if __name__ == "__main__":
    main()
