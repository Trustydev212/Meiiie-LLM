from __future__ import annotations

import pathlib
import numpy as np
import pytest

from meiiie.data_ledger import (
    DataLedger,
    ExactBloomFilter,
    LSHBloomIndex,
    archive_file_to_vault,
    init_drive_vault_layout,
    restore_file_from_vault,
    sha256_file,
)
from meiiie.stream_pack_vn_corpus import pack_streaming_corpus


def test_exact_bloom_save_load_merge_and_zero_fn(tmp_path: pathlib.Path) -> None:
    b1 = ExactBloomFilter.create(capacity=10_000, fpr=0.001)
    b2 = ExactBloomFilter.create(capacity=10_000, fpr=0.001)
    docs1 = [f"Bài viết khoa học tiếng Việt số {i} về quang hợp và tế bào thực vật." for i in range(400)]
    docs2 = [f"Tài liệu lịch sử địa lý Việt Nam số {i} mô tả sông Hồng và đồng bằng." for i in range(400)]
    for d in docs1:
        assert b1.add(d) is False
    for d in docs2:
        assert b2.add(d) is False

    # Parallel worker merge must preserve 100% of inserted items from both workers
    b1.merge_in_place(b2)
    p = tmp_path / "merged.bloom"
    b1.save(p)
    reloaded = ExactBloomFilter.load(p)
    for d in docs1 + docs2:
        assert reloaded.contains(d) is True
    # Unseen docs should almost never collide
    fp = sum(reloaded.contains(f"Nội dung hoàn toàn mới lạ chưa từng xuất hiện #{i}") for i in range(1000))
    assert fp <= 5, f"Unexpectedly high FPR: {fp}/1000"


def test_lsh_bloom_catches_rehosted_vn_article_and_allows_distinct(tmp_path: pathlib.Path) -> None:
    lsh = LSHBloomIndex.create(capacity_docs=10_000, fpr_per_band=0.0005)
    orig = (
        "Quá trình quang hợp ở thực vật bậc cao diễn ra chủ yếu trong bào quan lục lạp của tế bào lá xanh. "
        "Sắc tố diệp lục hấp thụ năng lượng ánh sáng mặt trời thuộc vùng phổ đỏ và xanh tím, từ đó chuyển hóa "
        "quang năng thành hóa năng tích trữ trong các phân tử ATP và NADPH. Ở pha tối chu trình Calvin, thực vật "
        "cố định khí carbon dioxide từ khí quyển cùng nước để tổng hợp đường glucose nuôi sống toàn bộ cơ thể cây."
    )
    assert lsh.check_and_add(orig) is False
    # Re-hosted version with changed headline + extra boilerplate footer (simulates FineWeb-2 <-> HPLT overlap)
    rehosted = (
        "BÀI GIẢNG SINH HỌC LỚP 11: "
        + orig
        + " Nguồn tổng hợp từ thư viện giáo dục trực tuyến Việt Nam."
    )
    assert lsh.check_and_add(rehosted) is True

    # Completely unrelated Vietnamese document must pass cleanly
    unrelated = (
        "Phở bò Hà Nội có nước dùng ninh chậm từ xương ống bò trong nhiều giờ cùng gừng nướng, hành khô nướng, "
        "thảo quả, hoa hồi và quế chi để tạo mùi thơm thanh dịu. Khi ăn người bán chần bánh phở mềm, xếp thịt bò "
        "tái chín mỏng lên trên, rắc hành lá chẻ nhỏ và chan nước dùng nóng hổi dậy hương vị truyền thống."
    )
    assert lsh.check_and_add(unrelated) is False

    out = tmp_path / "lsh.bloom"
    lsh.save(out)
    reloaded = LSHBloomIndex.load(out)
    assert reloaded.is_near_duplicate_normalized(rehosted.casefold()) is True


def test_data_ledger_invariants_and_worm_archive_roundtrip(tmp_path: pathlib.Path) -> None:
    ledger = DataLedger(tmp_path / "DATA_LEDGER.json")
    rec = ledger.register_shard(
        {
            "shard_id": "stage7_test_v1",
            "stage": "7",
            "sources": ["fineweb2:vie_Latn"],
            "train_tokens": 500_000,
            "train_eval_overlap": 0,
            "epoch_policy": "single_pass",
            "epochs_consumed": 1.0,
        }
    )
    assert rec["shard_id"] == "stage7_test_v1"

    # Must reject duplicate shard_id (WORM immutability)
    with pytest.raises(ValueError, match="already exists"):
        ledger.register_shard(
            {
                "shard_id": "stage7_test_v1",
                "stage": "7",
                "sources": ["fineweb2"],
                "train_tokens": 100,
                "train_eval_overlap": 0,
                "epoch_policy": "single_pass",
            }
        )

    # Must reject non-zero eval overlap
    with pytest.raises(ValueError, match="train_eval_overlap"):
        ledger.register_shard(
            {
                "shard_id": "stage7_leak",
                "stage": "7",
                "sources": ["fineweb2"],
                "train_tokens": 100,
                "train_eval_overlap": 1,
                "epoch_policy": "single_pass",
            }
        )

    # Must reject > 4 epochs on single_pass (Muennighoff cliff guard)
    with pytest.raises(ValueError, match="Muennighoff"):
        ledger.register_shard(
            {
                "shard_id": "stage7_overrep",
                "stage": "7",
                "sources": ["fineweb2"],
                "train_tokens": 100,
                "train_eval_overlap": 0,
                "epoch_policy": "single_pass",
                "epochs_consumed": 5.0,
            }
        )

    # Archive & restore byte-for-byte SHA-256 verification
    vault = tmp_path / "Meiiie_Data_Vault"
    init_drive_vault_layout(vault)
    raw = tmp_path / "train_shard_000.bin"
    np.arange(50_000, dtype="<u2").tofile(raw)
    meta = archive_file_to_vault(raw, vault / "shards" / "stage7_test_v1")
    restored = tmp_path / "nvme_restored.bin"
    res = restore_file_from_vault(
        pathlib.Path(meta["archive_path"]), restored, expected_sha256_raw=meta["sha256_raw"]
    )
    assert res["verified"] is True
    assert sha256_file(restored) == meta["sha256_raw"]


def test_stream_packer_blocks_cross_stage_duplicates_via_bloom(tmp_path: pathlib.Path) -> None:
    base_doc = (
        "Nước biển có vị mặn vì suốt hàng trăm triệu năm qua, nước mưa có tính axit nhẹ đã hòa tan các khoáng chất "
        "và muối natri clorua từ đá đất trên lục địa rồi theo hệ thống sông suối đổ dần ra đại dương mênh mông. "
        "Khi ánh nắng mặt trời làm nước biển bốc hơi tạo thành mây và mưa rơi trở lại đất liền, phần muối khoáng "
        "không bay hơi theo mà tiếp tục tích tụ ngày càng đậm đặc trong lòng đại dương tạo nên độ mặn ổn định."
    )
    fresh_doc = (
        "Cây tre Việt Nam có thân rỗng chia đốt đều đặn giúp chịu lực uốn dẻo dai trước những cơn gió bão lớn ở "
        "vùng nhiệt đới gió mùa. Rễ tre đan thành mạng lưới chằng chịt dưới lòng đất có tác dụng giữ đất chống xói "
        "mòn bờ sông rất hiệu quả, đồng thời thân tre được người dân dùng làm nhà cửa, đan lát và nhạc cụ dân tộc. "
        "Nhờ khả năng sinh trưởng nhanh và tái sinh mạnh mẽ, tre đã trở thành biểu tượng quen thuộc gắn bó với làng quê."
    )
    b_in = tmp_path / "seen_stage6.bloom"
    l_in = tmp_path / "lsh_stage6.bloom"
    eb = ExactBloomFilter.create(capacity=10_000)
    lb = LSHBloomIndex.create(capacity_docs=10_000)
    eb.add(base_doc)
    lb.check_and_add(base_doc)
    eb.save(b_in)
    lb.save(l_in)

    near_dup = "KIẾN THỨC ĐỊA LÝ PHỔ THÔNG: " + base_doc + " Đọc thêm tại trang khoa học phổ thông."
    m = pack_streaming_corpus(
        output_dir=tmp_path / "stage7_out",
        target_tokens=10_000,
        sources_spec="fineweb2:1.0",
        source_streams={"fineweb2": iter([(base_doc, "<|kienthuc|>"), (near_dup, "<|kienthuc|>"), (fresh_doc, "<|kienthuc|>")])},
        seen_bloom_in=b_in,
        seen_bloom_out=tmp_path / "seen_stage7.bloom",
        lsh_bloom_in=l_in,
        lsh_bloom_out=tmp_path / "lsh_stage7.bloom",
    )
    assert m["rejects"].get("dedup_cross_stage_exact", 0) == 1
    assert m["rejects"].get("dedup_cross_stage_lsh", 0) == 1
    assert m["train_docs"] + m["eval_docs"] == 1
