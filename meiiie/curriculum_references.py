"""Resolve historical curriculum audit inputs at their pre-v6.3 revision."""
from pathlib import Path


ASSETS = Path(__file__).resolve().parents[1] / "assets"


def pre_v63(path: Path) -> Path:
    """Manifest keys keep their original names. Resolve only the replaced assets."""
    if (path.is_relative_to(ASSETS / "sft_v6")
            or path == ASSETS / "astra_curriculum/vn_deep_reasoning_v1.jsonl"):
        return ASSETS / "curriculum_references/pre_sft_v63" / path.relative_to(ASSETS)
    return path


def pre_v64(path: Path) -> Path:
    """Resolve SFT v6 reference files at their pre-v6.4 (sft_v6.3) snapshot."""
    if path.is_relative_to(ASSETS / "sft_v6"):
        return ASSETS / "curriculum_references/pre_sft_v64" / path.relative_to(ASSETS)
    return path


def sft_reference_files(directory: Path):
    """Logical names in the frozen snapshot, including every JSONL reference."""
    return sorted(directory / p.name for p in pre_v63(directory).glob("*.jsonl"))
