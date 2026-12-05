"""SOTA Data Lineage, WORM Shard Archiver, and Cross-Stage LSHBloom Deduplication for Meiiie.

Design grounded in 2025-2026 LLM data-engineering standards (AllenAI Dolma/OLMo 2-3,
HuggingFace FineWeb-2/Datatrove, LSHBloom, Muennighoff Data-Constrained Scaling Laws):
- ExactBloomFilter: Kirsch-Mitzenmacher double-hashing persistent bitset (~171 MB for 100M docs @ 0.1% FPR).
- LSHBloomIndex: 64-perm vectorized MinHash (8 bands x 8 rows, Jaccard ~0.77) backed by a persistent Bloom filter
  for O(1) cross-stage & cross-source near-duplicate blocking (FineWeb-2 <-> HPLT <-> FinePDFs).
- Both filters support atomic worker OR-merge (`np.bitwise_or`) for parallel streaming packers.
- DataLedger: Immutable append-only registry (`data/DATA_LEDGER.json`) enforcing 0 eval overlap and <= 4 epoch guard.
- Vault archiver: Sequential zstd/gzip compression + SHA-256 verification for Google Drive (30 TB WORM Vault) -> NVMe staging.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import pathlib
import re
import shutil
import struct
import subprocess
import time
import unicodedata
from typing import Iterable

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_LEDGER_PATH = ROOT / "data" / "DATA_LEDGER.json"

WS_RE = re.compile(r"\s+")
WORD_RE = re.compile(r"[0-9a-zà-ỹđ]+", re.I)

EXACT_MAGIC = b"MEBL"
LSH_MAGIC = b"MELB"
FORMAT_VERSION = 1

# Deterministic 64-permutation universal hash parameters (fixed forever across all Meiiie stages!)
_RNG = np.random.default_rng(20261205)
_MERSENNE_P = np.uint64((1 << 61) - 1)
_MINHASH_A = _RNG.integers(1, (1 << 60), size=64, dtype=np.uint64)
_MINHASH_B = _RNG.integers(0, (1 << 60), size=64, dtype=np.uint64)


def normalize_vn_text(text: str) -> str:
    return WS_RE.sub(" ", unicodedata.normalize("NFC", text).casefold()).strip()


def optimal_bloom_params(capacity: int, fpr: float = 0.001) -> tuple[int, int]:
    """Return (num_bits_multiple_of_8, num_hashes) for target capacity and false-positive rate."""
    cap = max(1024, int(capacity))
    p = min(max(float(fpr), 1e-6), 0.1)
    m = int(math.ceil(-cap * math.log(p) / (math.log(2.0) ** 2)))
    m = ((m + 7) // 8) * 8
    k = max(2, min(16, int(round((m / cap) * math.log(2.0)))))
    return m, k


def sha256_file(path: pathlib.Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


class ExactBloomFilter:
    """Persistent exact-document Bloom filter using single-pass Blake2b Kirsch-Mitzenmacher double hashing."""

    def __init__(self, num_bits: int, num_hashes: int, bits: np.ndarray | None = None, items_added: int = 0) -> None:
        if num_bits <= 0 or (num_bits % 8) != 0:
            raise ValueError("num_bits must be a positive multiple of 8")
        self.num_bits = int(num_bits)
        self.num_hashes = int(num_hashes)
        self.items_added = int(items_added)
        n_bytes = self.num_bits // 8
        if bits is None:
            self.bits = np.zeros(n_bytes, dtype=np.uint8)
        else:
            if bits.dtype != np.uint8 or bits.size != n_bytes:
                raise ValueError(f"Expected uint8 array of {n_bytes} bytes, got {bits.dtype} len={bits.size}")
            self.bits = bits

    @classmethod
    def create(cls, capacity: int = 25_000_000, fpr: float = 0.001) -> ExactBloomFilter:
        m, k = optimal_bloom_params(capacity, fpr)
        return cls(num_bits=m, num_hashes=k)

    def _positions(self, norm_text: str) -> list[int]:
        digest = hashlib.blake2b(norm_text.encode("utf-8"), digest_size=16).digest()
        h1, h2 = struct.unpack("<QQ", digest)
        m = self.num_bits
        # Guarantee odd step so cycle covers full bitspace cleanly
        step = h2 | 1
        return [int((h1 + i * step) % m) for i in range(self.num_hashes)]

    def contains_normalized(self, norm_text: str) -> bool:
        bits = self.bits
        for pos in self._positions(norm_text):
            if not (int(bits[pos >> 3]) & (1 << (pos & 7))):
                return False
        return True

    def add_normalized(self, norm_text: str) -> bool:
        """Add normalized text; returns True if it was ALREADY probably seen (duplicate), False if newly inserted."""
        positions = self._positions(norm_text)
        bits = self.bits
        already = True
        for pos in positions:
            byte_i = pos >> 3
            mask = 1 << (pos & 7)
            val = int(bits[byte_i])
            if not (val & mask):
                already = False
                bits[byte_i] = val | mask
        if not already:
            self.items_added += 1
        return already

    def contains(self, text: str) -> bool:
        return self.contains_normalized(normalize_vn_text(text))

    def add(self, text: str) -> bool:
        return self.add_normalized(normalize_vn_text(text))

    def merge_in_place(self, other: ExactBloomFilter) -> None:
        if self.num_bits != other.num_bits or self.num_hashes != other.num_hashes:
            raise ValueError("Cannot merge Bloom filters with incompatible geometry")
        np.bitwise_or(self.bits, other.bits, out=self.bits)
        self.items_added += other.items_added

    def fill_ratio(self) -> float:
        # Fast popcount via uint8 lookup table
        pop = int(np.unpackbits(self.bits).sum()) if self.bits.size <= 4_000_000 else int(
            sum(bin(int(x)).count("1") for x in self.bits[::64]) * 64
        )
        return min(1.0, pop / self.num_bits)

    def save(self, path: pathlib.Path) -> str:
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        header = struct.pack("<4sIQQQ", EXACT_MAGIC, FORMAT_VERSION, self.num_bits, self.num_hashes, self.items_added)
        with tmp.open("wb") as fh:
            fh.write(header)
            self.bits.tofile(fh)
        tmp.replace(path)
        return sha256_file(path)

    @classmethod
    def load(cls, path: pathlib.Path) -> ExactBloomFilter:
        path = pathlib.Path(path)
        with path.open("rb") as fh:
            hdr = fh.read(32)
            magic, ver, num_bits, num_hashes, items_added = struct.unpack("<4sIQQQ", hdr)
            if magic != EXACT_MAGIC or ver != FORMAT_VERSION:
                raise ValueError(f"Invalid ExactBloomFilter file: {path}")
            bits = np.fromfile(fh, dtype=np.uint8)
        return cls(num_bits=num_bits, num_hashes=num_hashes, bits=bits, items_added=items_added)


class LSHBloomIndex:
    """Near-duplicate cross-stage index (LSHBloom): 64-perm 5-word MinHash (8 bands x 8 rows) in a Bloom filter.

    With r=8 rows and b=8 bands:
    - P(match | Jaccard=0.90) = 1 - (1 - 0.9^8)^8 = 0.990 (99.0% near-dup recall!)
    - P(match | Jaccard=0.80) = 1 - (1 - 0.8^8)^8 = 0.768
    - P(match | Jaccard=0.30) = 1 - (1 - 0.3^8)^8 = 0.0005 (0.05% unrelated collision!)
    """

    def __init__(
        self,
        num_bits: int,
        num_hashes: int,
        *,
        num_bands: int = 8,
        rows_per_band: int = 8,
        shingle_words: int = 5,
        bits: np.ndarray | None = None,
        items_added: int = 0,
    ) -> None:
        if num_bands * rows_per_band != 64:
            raise ValueError("num_bands * rows_per_band must equal 64")
        if num_bits <= 0 or (num_bits % 8) != 0:
            raise ValueError("num_bits must be a positive multiple of 8")
        self.num_bits = int(num_bits)
        self.num_hashes = int(num_hashes)
        self.num_bands = int(num_bands)
        self.rows_per_band = int(rows_per_band)
        self.shingle_words = int(shingle_words)
        self.items_added = int(items_added)
        n_bytes = self.num_bits // 8
        if bits is None:
            self.bits = np.zeros(n_bytes, dtype=np.uint8)
        else:
            if bits.dtype != np.uint8 or bits.size != n_bytes:
                raise ValueError(f"Expected uint8 array of {n_bytes} bytes, got {bits.dtype} len={bits.size}")
            self.bits = bits

    @classmethod
    def create(cls, capacity_docs: int = 10_000_000, fpr_per_band: float = 0.0005, num_bands: int = 8) -> LSHBloomIndex:
        # Each document inserts `num_bands` keys into the shared band Bloom bitset
        m, k = optimal_bloom_params(capacity_docs * num_bands, fpr_per_band)
        return cls(num_bits=m, num_hashes=k, num_bands=num_bands, rows_per_band=64 // num_bands)

    def _band_keys(self, norm_text: str) -> list[bytes]:
        words = WORD_RE.findall(norm_text[:16000])
        k_w = self.shingle_words
        if len(words) < k_w + 4:
            return []
        # Fast 64-bit shingle hashes via blake2b (deduped so repeated boilerplate doesn't slow MinHash)
        shingle_hashes: set[int] = set()
        for i in range(len(words) - k_w + 1):
            s = " ".join(words[i : i + k_w]).encode("utf-8")
            shingle_hashes.add(int.from_bytes(hashlib.blake2b(s, digest_size=8).digest(), "little") & ((1 << 61) - 1))
        arr = np.fromiter(shingle_hashes, dtype=np.uint64, count=len(shingle_hashes))
        # Vectorized MinHash over all 64 permutations: shape (N_shingles, 64) -> min over axis 0
        # Use uint64 modular arithmetic safely via Python-exact bitmask trick on 61-bit domain
        # (a * x + b) mod 2^64 preserves universal hashing properties and avoids overflow issues in numpy uint64
        with np.errstate(over="ignore"):
            sig = np.min(arr[:, None] * _MINHASH_A[None, :] + _MINHASH_B[None, :], axis=0)
        keys: list[bytes] = []
        r = self.rows_per_band
        for b in range(self.num_bands):
            band_bytes = struct.pack("<H", b) + sig[b * r : (b + 1) * r].tobytes()
            keys.append(band_bytes)
        return keys

    def _positions_for_key(self, key_bytes: bytes) -> list[int]:
        digest = hashlib.blake2b(key_bytes, digest_size=16).digest()
        h1, h2 = struct.unpack("<QQ", digest)
        m = self.num_bits
        step = h2 | 1
        return [int((h1 + i * step) % m) for i in range(self.num_hashes)]

    def is_near_duplicate_normalized(self, norm_text: str, min_matching_bands: int = 1) -> bool:
        keys = self._band_keys(norm_text)
        if not keys:
            return False
        bits = self.bits
        hits = 0
        for kb in keys:
            all_set = True
            for pos in self._positions_for_key(kb):
                if not (int(bits[pos >> 3]) & (1 << (pos & 7))):
                    all_set = False
                    break
            if all_set:
                hits += 1
                if hits >= min_matching_bands:
                    return True
        return False

    def check_and_add_normalized(self, norm_text: str, min_matching_bands: int = 1) -> bool:
        """Check if near-duplicate exists; if NOT, insert all band signatures. Returns True if near-dup."""
        keys = self._band_keys(norm_text)
        if not keys:
            return False
        bits = self.bits
        all_positions = [self._positions_for_key(kb) for kb in keys]
        hits = 0
        for positions in all_positions:
            if all(int(bits[pos >> 3]) & (1 << (pos & 7)) for pos in positions):
                hits += 1
        if hits >= min_matching_bands:
            return True
        for positions in all_positions:
            for pos in positions:
                byte_i = pos >> 3
                bits[byte_i] = int(bits[byte_i]) | (1 << (pos & 7))
        self.items_added += 1
        return False

    def check_and_add(self, text: str, min_matching_bands: int = 1) -> bool:
        return self.check_and_add_normalized(normalize_vn_text(text), min_matching_bands=min_matching_bands)

    def merge_in_place(self, other: LSHBloomIndex) -> None:
        if (
            self.num_bits != other.num_bits
            or self.num_hashes != other.num_hashes
            or self.num_bands != other.num_bands
            or self.rows_per_band != other.rows_per_band
        ):
            raise ValueError("Cannot merge LSHBloomIndex with incompatible geometry")
        np.bitwise_or(self.bits, other.bits, out=self.bits)
        self.items_added += other.items_added

    def save(self, path: pathlib.Path) -> str:
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        header = struct.pack(
            "<4sIQQQHHH",
            LSH_MAGIC,
            FORMAT_VERSION,
            self.num_bits,
            self.num_hashes,
            self.items_added,
            self.num_bands,
            self.rows_per_band,
            self.shingle_words,
        )
        with tmp.open("wb") as fh:
            fh.write(header)
            self.bits.tofile(fh)
        tmp.replace(path)
        return sha256_file(path)

    @classmethod
    def load(cls, path: pathlib.Path) -> LSHBloomIndex:
        path = pathlib.Path(path)
        with path.open("rb") as fh:
            hdr = fh.read(38)
            magic, ver, num_bits, num_hashes, items_added, num_bands, rows_per_band, shingle_words = struct.unpack(
                "<4sIQQQHHH", hdr
            )
            if magic != LSH_MAGIC or ver != FORMAT_VERSION:
                raise ValueError(f"Invalid LSHBloomIndex file: {path}")
            bits = np.fromfile(fh, dtype=np.uint8)
        return cls(
            num_bits=num_bits,
            num_hashes=num_hashes,
            num_bands=num_bands,
            rows_per_band=rows_per_band,
            shingle_words=shingle_words,
            bits=bits,
            items_added=items_added,
        )


class DataLedger:
    """Append-only WORM Data Lineage registry (`data/DATA_LEDGER.json`) with strict anti-loop & 0-leak invariants."""

    def __init__(self, path: pathlib.Path = DEFAULT_LEDGER_PATH) -> None:
        self.path = pathlib.Path(path)
        if self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
        else:
            self.data = {
                "schema_version": 1,
                "project": "Meiiie",
                "vault_root": "gdrive://Meiiie_Data_Vault",
                "total_unique_train_tokens_est": 0,
                "active_bloom_exact": None,
                "active_bloom_lsh": None,
                "shards": [],
            }

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data["total_unique_train_tokens_est"] = sum(
            int(s.get("train_tokens", 0)) for s in self.data["shards"] if s.get("status") != "rejected"
        )
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(self.path)

    def get_shard(self, shard_id: str) -> dict | None:
        for s in self.data["shards"]:
            if s["shard_id"] == shard_id:
                return s
        return None

    def register_shard(self, entry: dict) -> dict:
        required = ("shard_id", "stage", "sources", "train_tokens", "train_eval_overlap", "epoch_policy")
        for key in required:
            if key not in entry:
                raise ValueError(f"Missing required ledger field: {key}")
        if int(entry["train_eval_overlap"]) != 0:
            raise ValueError(f"Refusing shard {entry['shard_id']}: train_eval_overlap must be 0!")
        if self.get_shard(entry["shard_id"]) is not None:
            raise ValueError(f"Immutable ledger violation: shard_id '{entry['shard_id']}' already exists!")
        epochs = float(entry.get("epochs_consumed", 1.0))
        if entry["epoch_policy"] == "single_pass" and epochs > 4.0:
            raise ValueError(
                f"Muennighoff repetition cliff violation: shard '{entry['shard_id']}' has epochs_consumed={epochs} > 4.0"
            )
        record = {
            "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "status": "archived",
            "epochs_consumed": epochs,
            **entry,
        }
        self.data["shards"].append(record)
        if record.get("bloom_exact_out"):
            self.data["active_bloom_exact"] = record["bloom_exact_out"]
        if record.get("bloom_lsh_out"):
            self.data["active_bloom_lsh"] = record["bloom_lsh_out"]
        self.save()
        return record


def _has_zstd_cli() -> bool:
    return shutil.which("zstd") is not None


def archive_file_to_vault(src: pathlib.Path, dst_dir: pathlib.Path, *, level: int = 3) -> dict:
    """Compress a large binary shard sequentially (zstd if available, else gzip) into WORM Vault & verify SHA-256."""
    src = pathlib.Path(src)
    dst_dir = pathlib.Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    if not src.exists():
        raise FileNotFoundError(f"Source file not found: {src}")

    raw_size = src.stat().st_size
    raw_sha = sha256_file(src)
    t0 = time.perf_counter()

    if _has_zstd_cli():
        out_path = dst_dir / f"{src.name}.zst"
        tmp_path = dst_dir / f".{src.name}.zst.tmp"
        subprocess.run(["zstd", f"-{level}", "-T0", "-q", "-f", "-o", str(tmp_path), str(src)], check=True)
        tmp_path.replace(out_path)
        comp = "zstd"
    else:
        out_path = dst_dir / f"{src.name}.gz"
        tmp_path = dst_dir / f".{src.name}.gz.tmp"
        with src.open("rb") as fin, gzip.open(tmp_path, "wb", compresslevel=min(level, 6)) as fout:
            shutil.copyfileobj(fin, fout, length=8 * 1024 * 1024)
        tmp_path.replace(out_path)
        comp = "gzip"

    comp_size = out_path.stat().st_size
    comp_sha = sha256_file(out_path)
    return {
        "source_name": src.name,
        "archive_name": out_path.name,
        "archive_path": str(out_path),
        "compression": comp,
        "raw_bytes": raw_size,
        "compressed_bytes": comp_size,
        "ratio": round(comp_size / max(raw_size, 1), 4),
        "sha256_raw": raw_sha,
        "sha256_compressed": comp_sha,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def restore_file_from_vault(
    archive_path: pathlib.Path,
    dst_path: pathlib.Path,
    *,
    expected_sha256_raw: str | None = None,
) -> dict:
    """Restore a compressed shard from WORM Vault (e.g., Google Drive) onto fast local NVMe and verify SHA-256."""
    archive_path = pathlib.Path(archive_path)
    dst_path = pathlib.Path(dst_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_suffix(dst_path.suffix + ".tmp")
    t0 = time.perf_counter()

    if archive_path.name.endswith(".zst"):
        if not _has_zstd_cli():
            raise RuntimeError("zstd binary required to decompress .zst archive")
        subprocess.run(["zstd", "-d", "-T0", "-q", "-f", "-o", str(tmp_path), str(archive_path)], check=True)
    elif archive_path.name.endswith(".gz"):
        with gzip.open(archive_path, "rb") as fin, tmp_path.open("wb") as fout:
            shutil.copyfileobj(fin, fout, length=8 * 1024 * 1024)
    else:
        shutil.copy2(archive_path, tmp_path)

    got_sha = sha256_file(tmp_path)
    if expected_sha256_raw and got_sha != expected_sha256_raw:
        tmp_path.unlink(missing_ok=True)
        raise ValueError(f"SHA-256 mismatch restoring {archive_path}: expected {expected_sha256_raw}, got {got_sha}")
    tmp_path.replace(dst_path)
    return {
        "restored_path": str(dst_path),
        "raw_bytes": dst_path.stat().st_size,
        "sha256_raw": got_sha,
        "verified": expected_sha256_raw is not None,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def init_drive_vault_layout(vault_root: pathlib.Path) -> list[str]:
    """Create the canonical WORM folder layout on Google Drive (never stores thousands of tiny raw files)."""
    vault_root = pathlib.Path(vault_root)
    subdirs = [
        vault_root / "ledger" / "bloom",
        vault_root / "shards",
        vault_root / "sft_and_rlvr",
        vault_root / "checkpoints",
        vault_root / "active_reading",
    ]
    created: list[str] = []
    for d in subdirs:
        d.mkdir(parents=True, exist_ok=True)
        created.append(str(d))
    readme = vault_root / "README_VAULT_RULES.txt"
    if not readme.exists():
        readme.write_text(
            "Meiiie 30TB WORM Data Vault Rules:\n"
            "1. NEVER train directly over Drive FUSE (--train-bin). Copy & decompress .bin.zst/.gz to local NVMe (/content/) first.\n"
            "2. NEVER store thousands of tiny .txt/.jsonl files here. Store packed shards, Bloom filters, manifests, and checkpoints only.\n"
            "3. Every shard stored here MUST have a matching SHA-256 entry in Git data/DATA_LEDGER.json.\n",
            encoding="utf-8",
        )
    return created


def seed_blooms_from_jsonl_files(
    jsonl_paths: Iterable[pathlib.Path],
    exact_out: pathlib.Path,
    lsh_out: pathlib.Path,
    *,
    exact_capacity: int = 25_000_000,
    lsh_capacity: int = 10_000_000,
) -> dict:
    """Read-only scan of historical local curated JSONL corpus to seed cross-stage Exact + LSHBloom filters."""
    t0 = time.perf_counter()
    exact = ExactBloomFilter.create(capacity=exact_capacity, fpr=0.001)
    lsh = LSHBloomIndex.create(capacity_docs=lsh_capacity, fpr_per_band=0.0005)
    scanned = exact_dups = lsh_dups = 0
    for p in jsonl_paths:
        with pathlib.Path(p).open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                txt = row.get("text") or row.get("content") or ""
                if not isinstance(txt, str) or len(txt) < 60:
                    continue
                norm = normalize_vn_text(txt)
                scanned += 1
                if exact.add_normalized(norm):
                    exact_dups += 1
                elif lsh.check_and_add_normalized(norm):
                    lsh_dups += 1
    exact_sha = exact.save(exact_out)
    lsh_sha = lsh.save(lsh_out)
    return {
        "scanned_docs": scanned,
        "exact_unique_added": exact.items_added,
        "exact_dups_seen": exact_dups,
        "lsh_unique_added": lsh.items_added,
        "lsh_near_dups_seen": lsh_dups,
        "exact_path": str(exact_out),
        "exact_mb": round(exact_out.stat().st_size / 1e6, 2),
        "exact_sha256": exact_sha,
        "lsh_path": str(lsh_out),
        "lsh_mb": round(lsh_out.stat().st_size / 1e6, 2),
        "lsh_sha256": lsh_sha,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Meiiie Data Ledger, WORM Vault Archiver & LSHBloom CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init-vault", help="Initialize canonical Meiiie_Data_Vault folder layout on Drive")
    p_init.add_argument("--vault-root", required=True)

    p_arch = sub.add_parser("archive-shard", help="Compress and archive a packed .bin shard into WORM Vault with SHA-256")
    p_arch.add_argument("--src", required=True)
    p_arch.add_argument("--dst-dir", required=True)
    p_arch.add_argument("--level", type=int, default=3)

    p_rest = sub.add_parser("restore-shard", help="Restore compressed shard from WORM Vault to fast NVMe with SHA-256 verify")
    p_rest.add_argument("--archive", required=True)
    p_rest.add_argument("--dst", required=True)
    p_rest.add_argument("--expected-sha256", default=None)

    p_merge = sub.add_parser("merge-blooms", help="Atomically OR-merge multiple worker Bloom files into one")
    p_merge.add_argument("--kind", choices=("exact", "lsh"), required=True)
    p_merge.add_argument("--inputs", nargs="+", required=True)
    p_merge.add_argument("--output", required=True)

    args = parser.parse_args()
    if args.cmd == "init-vault":
        print(json.dumps({"created": init_drive_vault_layout(pathlib.Path(args.vault_root))}, indent=2))
    elif args.cmd == "archive-shard":
        print(json.dumps(archive_file_to_vault(pathlib.Path(args.src), pathlib.Path(args.dst_dir), level=args.level), indent=2))
    elif args.cmd == "restore-shard":
        print(
            json.dumps(
                restore_file_from_vault(
                    pathlib.Path(args.archive), pathlib.Path(args.dst), expected_sha256_raw=args.expected_sha256
                ),
                indent=2,
            )
        )
    elif args.cmd == "merge-blooms":
        cls = ExactBloomFilter if args.kind == "exact" else LSHBloomIndex
        base = cls.load(pathlib.Path(args.inputs[0]))
        for extra in args.inputs[1:]:
            base.merge_in_place(cls.load(pathlib.Path(extra)))
        sha = base.save(pathlib.Path(args.output))
        print(json.dumps({"output": args.output, "items_added": base.items_added, "sha256": sha}, indent=2))


if __name__ == "__main__":
    main()
