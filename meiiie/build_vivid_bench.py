"""Build or audit the frozen VIVID meaning-to-idiom VMLU subset on CPU.

Run `py -m meiiie.build_vivid_bench` to materialize or verify v1.
Source: Tu Tran Do et al., VIVID (LREC 2026), mirrored by LakoreAI.
Every question quotes a source meaning. The correct option is its paired
idiom/proverb. Each option occurs only once across the entire evaluation.
"""

from __future__ import annotations

from collections import Counter
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import random
import re
from tempfile import NamedTemporaryFile
import unicodedata
import urllib.request


ASSETS = Path(__file__).resolve().parents[1] / "assets"
REVISION = "daf3862423a8ab04a515029880bc426f34a46ba4"
SOURCE = f"https://huggingface.co/datasets/LakoreAI/vivid-vietnamese-idioms/resolve/{REVISION}/VIVID_Dataset.csv"
CSV_SHA256 = "c693633410fd8bbba643da35df2d856f579f5059ec77ce018ddb4090c8ad8233"
FROZEN_SHA256 = "d78b6583ff1d1af2762742363bdcf5adb23110964f6d2d5f2dbe6ab4473ae876"
OUTPUT = ASSETS / "benchmarks/vivid_idioms_eval_v1.jsonl"
CACHE = ASSETS / "hf_cache/vivid/VIVID_Dataset.csv"
STEM = "Câu nào có nghĩa sau đây? "
LETTERS = "ABCD"
# One-based records in the pinned CSV. Their headwords are truncated or
# mistranscribed (e.g. row 1045 leaves the final “Tám” in the Meaning field).
BAD_HEADWORDS = {309, 1045, 1065, 1100}
# Clues with transcription errors, nonspecific explanations or an inconsistent
# referent (“thịt lợn” in the definition for “Trâu co bò duỗi”).
BAD_CLUES = {339, 927, 1230, 1279}
# The initial full-source audit found these four headwords and one definition
# inside SFT. Pin their records so later SFT updates cannot resample v1.
SFT_HEADWORDS_AT_FREEZE = {146, 174, 1309, 1562}
SFT_CLUES_AT_FREEZE = {274}


def _save(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        tmp.write_bytes(data)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def load_source() -> list[dict]:
    if CACHE.exists():
        data = CACHE.read_bytes()
    else:
        with urllib.request.urlopen(SOURCE, timeout=60) as response:
            data = response.read()
    if sha256(data).hexdigest() != CSV_SHA256:
        raise ValueError(f"VIVID CSV checksum mismatch: {CACHE}")
    if not CACHE.exists():
        _save(CACHE, data)
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline="")))


def _key(text: str) -> str:
    folded = unicodedata.normalize("NFKD", text.casefold()).replace("đ", "d")
    return " ".join(re.findall(r"[^\W_]+", "".join(c for c in folded if not unicodedata.combining(c))))


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, (dict, list)):
        for item in value.values() if isinstance(value, dict) else value:
            yield from _strings(item)


def sft_overlap(phrases, directories) -> tuple[set[str], dict[str, int]]:
    """Match full normalized phrases at token boundaries inside every JSON string."""
    trie = {}
    for phrase in phrases:
        node = trie
        key = _key(phrase)
        if key:
            for word in key.split():
                node = node.setdefault(word, {})
            node[""] = key

    hits, counts = set(), {}
    for directory in directories:
        if not (directory / "train_sft.jsonl").is_file() or not (directory / "eval_sft.jsonl").is_file():
            raise ValueError(f"Missing train/eval SFT inputs in {directory}")
        for path in sorted(directory.rglob("*")):
            if path.suffix not in {".jsonl", ".json"}:
                continue
            count = 0
            with path.open(encoding="utf-8-sig") as f:
                records = (json.loads(line) for line in f if line.strip()) if path.suffix == ".jsonl" else [json.load(f)]
                for record in records:
                    count += 1
                    for field in _strings(record):
                        words = _key(field).split()
                        for start, token in enumerate(words):
                            node = trie.get(token)
                            pos = start + 1
                            while node is not None:
                                if "" in node:
                                    hits.add(node[""])
                                if pos == len(words):
                                    break
                                node = node.get(words[pos])
                                pos += 1
            if not count:
                raise ValueError(f"Empty SFT input: {path}")
            counts[f"{directory.name}/{path.relative_to(directory)}"] = count
    return hits, counts


def build_rows(source) -> list[dict]:
    """Match negatives by length and shared words, with distinct semantic themes."""
    idioms = Counter(_key(row["Idiom_Proverb"]) for row in source)
    meanings = Counter(_key(row["Meaning"]) for row in source)
    pool = []
    for row_id, row in enumerate(source, 1):
        idiom = " ".join(row["Idiom_Proverb"].strip().rstrip(".").split())
        meaning = " ".join(row["Meaning"].split())
        key = _key(idiom)
        if (idioms[key] != 1 or row_id in SFT_HEADWORDS_AT_FREEZE or not meaning
                or not re.fullmatch(r"[^\W\d_]+(?:,? [^\W\d_]+){2,15}", idiom)):
            continue
        pool.append((row_id, idiom, meaning, row["Semantic_Theme"], key.split()))

    rng = random.Random(160_001)
    rng.shuffle(pool)
    pool = [entry for entry in pool if entry[0] not in BAD_HEADWORDS]
    positions = list(LETTERS) * 50
    rng.shuffle(positions)
    rows, used = [], set()
    for row_id, idiom, meaning, theme, words in pool:
        definition = _key(meaning)
        if (row_id in used or row_id in BAD_CLUES or row_id in SFT_CLUES_AT_FREEZE or meanings[definition] != 1
                or not re.fullmatch(r"[^\W\d_]+(?:,? [^\W\d_]+){5,35}\.?", meaning)):
            continue
        # Dictionary headwords, embedded quotes and two-word giveaways make poor clues.
        if any(f" {a} {b} " in f" {definition} " for a, b in zip(words, words[1:])):
            continue
        clue = set(definition.split())
        shared = len(clue.intersection(words))
        if shared > 1:
            continue
        options = []
        themes = {theme}
        for other_id, other, other_meaning, other_theme, other_words in pool:
            if (other_id in used or other_theme in themes or len(other_words) != len(words)
                    or len(clue.intersection(other_words)) != shared
                    or _key(other_meaning) == definition):
                continue
            options.append((other_id, other))
            themes.add(other_theme)
            if len(options) == 3:
                break
        if len(options) != 3:
            continue
        answer = positions[len(rows)]
        rng.shuffle(options)
        options.insert(LETTERS.index(answer), (row_id, idiom))
        used.update(i for i, _ in options)
        rows.append({
            "id": f"vivid-v1-{row_id:04d}",
            "question": STEM + meaning,
            "choices": [f"{letter}. {option[0].upper()}{option[1:]}" for letter, (_, option) in zip(LETTERS, options)],
            "answer": answer,
        })
        if len(rows) == 200:
            return rows
    raise ValueError(f"Only {len(rows)} eligible questions, need 200")


def main() -> None:
    rows = build_rows(load_source())
    phrases = [phrase for row in rows for phrase in
               (row["question"][len(STEM):], *(choice[3:] for choice in row["choices"]))]
    hits, counts = sft_overlap(phrases, [ASSETS / "sft_v5", ASSETS / "sft_v6"])
    if hits:
        raise ValueError(f"SFT overlaps frozen v1: {sorted(hits)}")
    data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
    digest = sha256(data).hexdigest()
    if digest != FROZEN_SHA256:
        raise ValueError(f"Generated bench differs from frozen v1: {digest}")
    if OUTPUT.exists():
        if OUTPUT.read_bytes() != data:
            raise ValueError(f"Existing benchmark differs from frozen v1: {OUTPUT}")
    else:
        _save(OUTPUT, data)
    print(f"{len(rows)} items, 0 overlapping items. SHA-256 {digest}")
    print(f"SFT records scanned: {json.dumps(counts, sort_keys=True)}")


if __name__ == "__main__":
    main()
