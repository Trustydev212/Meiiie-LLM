"""Unit tests for Meiiie-1B v4 presets, Best-Fit Diamond Packer, and 0-leak eval isolation."""

from __future__ import annotations

import json
import pathlib
from types import SimpleNamespace

import numpy as np

from meiiie.config import get_preset
from meiiie.pack_meiiie_1b_v4_corpus import (
    doc_fingerprint,
    format_gsm8k_document,
    pack_documents_to_bin,
    run_packer,
)


def test_meiiie_1b_v4_and_550m_presets_blackwell_aligned() -> None:
    c1b = get_preset("meiiie-1b-v4")
    c550 = get_preset("meiiie-550m-v4")
    assert c1b.n_layers == 20 and c550.n_layers == 10
    assert c1b.d_model == 2048 and c550.d_model == 2048
    assert c1b.head_dim == 128 and c550.head_dim == 128
    assert c1b.ffn_hidden % 256 == 0
    assert c1b.fused_projections is True and c550.fused_projections is True


def test_gsm8k_formatter_and_fingerprint_dedup() -> None:
    fmt = format_gsm8k_document({
        "question_vi": "Lan có 10 quả táo, cho Nam 3 quả. Hỏi Lan còn bao nhiêu quả?",
        "nghi_vi": "Số táo còn lại là 10 - 3 = 7 quả.",
        "answer_vi": "Lan còn 7 quả táo.",
    })
    assert "<nghi>" in fmt and "</nghi>" in fmt and "<|assistant|>" in fmt
    assert doc_fingerprint("Xin   chào   Việt Nam") == doc_fingerprint("xin chào việt nam")


def test_pack_meiiie_1b_v4_end_to_end_zero_leak(tmp_path: pathlib.Path) -> None:
    tok_path = pathlib.Path("d:/Meiiie/assets/tokenizers/vn-bpe-32768-v2/tokenizer.json")
    if not tok_path.exists():
        # Minimal fallback synthetic packing check if tokenizer asset absent
        stats = pack_documents_to_bin([[10, 11, 12] * 40 for _ in range(12)], tmp_path / "t.bin", seq_len=256, eos_id=3)
        assert stats["packed_sequences"] >= 1
        return

    def _write_jsonl(path: pathlib.Path, rows: list[dict]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    work = tmp_path / "src"
    _write_jsonl(
        work / "openstax_stem_vi_megafactory" / "s1.jsonl",
        [{"text": f"Định luật bảo toàn năng lượng số {i}: Trong hệ cô lập, tổng động năng và thế năng $E = K + U$ luôn không đổi khi vật chuyển động dưới tác dụng của trọng trường Trái Đất." * 3} for i in range(60)],
    )
    _write_jsonl(
        work / "literary_and_stem_gold_v2" / "sat.jsonl",
        [{"text": f"Truyện trào phúng đoạn {i}: Viên thư lại ngồi lặng lẽ bên bàn giấy cũ, nhìn thiên hạ chen nhau vì một chiếc huy chương bằng thiếc mà mỉm cười rất nhạt trong buổi chiều mưa phùn." * 3} for i in range(40)],
    )
    _write_jsonl(
        work / "rlvr_math_vi_v1" / "m.jsonl",
        [{"question_vi": f"Một lớp có {20+i} học sinh, thêm 5 bạn mới. Hỏi tổng số học sinh?", "nghi_vi": f"Tổng là {20+i} + 5 = {25+i} học sinh.", "answer_vi": f"Lớp có {25+i} học sinh."} for i in range(40)],
    )
    _write_jsonl(
        work / "meiiie_1b_v4_gold_refined" / "vn_1b_v4_causal_science_chunk_0001_refined.jsonl",
        [{"sci": 3.8, "lit": 1.2, "text": f"Nghiên cứu thực nghiệm mẫu {i} về ảnh hưởng của nhiệt độ đến tốc độ phản ứng xúc tác enzym trong dung dịch đệm sinh lý ở điều kiện tiêu chuẩn phòng thí nghiệm." * 3} for i in range(50)],
    )

    out_dir = tmp_path / "out"
    args = SimpleNamespace(
        work_dir=str(work),
        output_dir=str(out_dir),
        tokenizer=str(tok_path),
        seq_len=256,
        max_eval_docs=20,
        stem_main_mult=2,
        stem_anneal_mult=3,
        satire_main_mult=2,
        satire_anneal_mult=3,
        math_main_mult=2,
        math_anneal_mult=2,
        sync_from_drive=False,
        drive_root="",
        drive_upload_dir="",
        rclone_conf="",
        seed=42,
    )
    manifest = run_packer(args)
    assert manifest["zero_leak_verified"] is True
    assert manifest["main"]["packing_efficiency"] >= 0.90
    assert (out_dir / "train_1b_v4_main.bin").exists()
    assert (out_dir / "anneal_1b_v4_diamond.bin").exists()
    assert (out_dir / "eval_1b_v4.bin").exists()
    arr = np.fromfile(out_dir / "train_1b_v4_main.bin", dtype=np.uint16)
    assert len(arr) == manifest["main"]["total_tokens"]
