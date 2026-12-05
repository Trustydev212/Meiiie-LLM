"""Unit tests for Vietnamese data cleaning, eval split stability, and evaluation metrics."""

from meiiie.data_clean import clean_document, stable_split
from meiiie.eval_vn import distinct_n, paired_bootstrap_ci, repeated_trigram_fraction


def test_clean_document_strips_boilerplate_and_keeps_clean_prose() -> None:
    prose = (
        "Thời sự - Xã hội Kinh doanh Quốc tế Thể thao\n"
        "Mùa thu Hà Nội luôn mang lại cảm giác dịu dàng qua những con phố rợp bóng cây xanh và mùi hoa sữa thoang thoảng. "
        "Người đi đường chậm rãi hơn giữa ánh nắng vàng nhạt buổi chiều muộn, lắng nghe tiếng lá khô xào xạc trên vỉa hè cũ. "
        "Những quán trà đá ven hồ Tây đông khách hơn thường lệ, ai cũng muốn giữ lại khoảnh khắc bình yên ấy thật lâu.\n"
        "Xem thêm: https://example.com/tin-hot\n"
        "Hotline: 0901234567 - Đăng ký ngay\n"
    )
    res = clean_document(prose, domain="People_and_Society")
    assert res.kept, f"Expected clean prose to be kept, got {res.reason}"
    assert "Hotline" not in res.text
    assert "https://" not in res.text
    assert "Thời sự - Xã hội" not in res.text


def test_clean_document_rejects_cn_webnovel_and_mt_wiki() -> None:
    cn = (
        "Chương 186 - Phàm Nhân Tu Tiên\n"
        "Hàn Lập lấy từ túi trữ vật ra pháp khí cùng linh khí nồng đậm, chuẩn bị đột phá cảnh giới Nguyên Anh "
        "trước khi đồng môn phát hiện ra bí mật của tông môn cổ xưa giữa dãy núi hoang vu mây mù che phủ suốt bốn mùa. "
        "Hắn vận chuyển công pháp thượng cổ trong đan điền, cảm nhận từng luồng kiếm khí sắc bén xoay quanh thân thể."
    )
    res_cn = clean_document(cn, domain="Books_and_Literature", drop_cn_webnovel=True)
    assert not res_cn.kept and res_cn.reason == "cn_webnovel"

    mt = "Pakham () là một huyện (''amphoe'') in the southwestern part thuộc tỉnh Buriram, đông bắc Thái Lan. " * 6
    res_mt = clean_document(mt, domain="Jobs_and_Education")
    assert not res_mt.kept and res_mt.reason == "mt_wiki_scar"


def test_hash_split_is_deterministic() -> None:
    h = "000003e8abcdef0123456789"
    assert stable_split(h) == stable_split(h)


def test_cn_markers_respect_vietnamese_word_boundaries() -> None:
    def clean(sentence):
        return clean_document(sentence, min_chars=1)

    assert clean("Tu viện cổ mở cửa đón người dân trong làng.").kept
    assert clean("Đề xuất được thảo luận tại Hạ Viện vào chiều qua.").kept
    assert clean("Sau nhiều năm tu vi của hắn đã tăng tiến.").reason == "cn_webnovel"
    assert clean("Để tại hạ dẫn đường cho các vị.").reason == "cn_webnovel"


def test_eval_metrics_and_paired_bootstrap() -> None:
    assert repeated_trigram_fraction("một hai ba một hai ba một hai ba") > 0.5
    assert repeated_trigram_fraction("trăm năm trong cõi người ta chữ tài chữ mệnh khéo là ghét nhau") == 0.0
    assert distinct_n("trăm năm trong cõi người ta", 2) == 1.0
    mean_d, lo, hi = paired_bootstrap_ci([1.0, 1.1, 1.2, 1.3], [0.8, 0.9, 1.0, 1.1])
    assert mean_d < 0 and hi < 0


def test_pack_parquet_multiworker_zero_overlap(tmp_path) -> None:
    from pathlib import Path
    import pyarrow as pa
    import pyarrow.parquet as pq
    from meiiie.pack_data import pack_parquet_to_bins

    tok_path = Path(r"D:\Meiiie\assets\tokenizers\vn-bpe-16384-v2\tokenizer.json")
    if not tok_path.exists():
        return

    pq_dir = tmp_path / "shards"
    pq_dir.mkdir()
    base_prose = (
        "Mùa thu Hà Nội luôn mang lại cảm giác dịu dàng qua những con phố rợp bóng cây xanh và mùi hoa sữa thoang thoảng. "
        "Người đi đường chậm rãi hơn giữa ánh nắng vàng nhạt buổi chiều muộn, lắng nghe tiếng lá khô xào xạc trên vỉa hè cũ. "
        "Những quán trà đá ven hồ Tây đông khách hơn thường lệ, ai cũng muốn giữ lại khoảnh khắc bình yên ấy thật lâu. "
    )
    for shard_i in range(2):
        texts = [f"{base_prose} Đoạn văn kiểm chứng số {shard_i * 100 + j} về văn học và đời sống Việt Nam." for j in range(12)]
        domains = ["Books_and_Literature"] * 12
        pq.write_table(pa.table({"text": texts, "domain": domains}), pq_dir / f"shard_{shard_i}.parquet")

    out_dir = tmp_path / "packed"
    manifest = pack_parquet_to_bins(
        parquet_dir=str(pq_dir),
        tokenizer_path=str(tok_path),
        output_dir=str(out_dir),
        workers=2,
    )
    assert manifest["train_eval_exact_overlap"] == 0
    assert manifest["train_docs"] + manifest["eval_docs"] == 24
    assert manifest["train_tokens"] > 0
    assert (out_dir / "tokenizer.json").exists()
    assert (out_dir / "train.bin").stat().st_size == manifest["train_tokens"] * 2
    assert (out_dir / "eval.bin").stat().st_size == manifest["eval_tokens"] * 2
