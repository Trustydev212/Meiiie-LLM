import json
import pathlib

from meiiie.build_vn_quality_classifier_g4 import (
    compute_calibration_metrics,
    load_vn_quality_scorer,
    parse_grader_json,
    train_lightweight_cpu_classifier,
)


def test_parse_grader_json_variants() -> None:
    assert parse_grader_json('{"edu": 5, "voice": 4, "score": 5, "cat": "good"}') == {
        "edu": 5,
        "voice": 4,
        "score": 5,
        "cat": "good",
    }
    wrapped = 'Kết quả: ```json\n{"edu": 0, "voice": 1, "score": 0, "cat": "ad_seo"}\n```'
    assert parse_grader_json(wrapped)["score"] == 0
    fallback = 'score: {"score": 3, "edu": 4, "voice": 2, "cat": "good"'
    assert parse_grader_json(fallback)["score"] == 3
    assert parse_grader_json("không có json gì hết") is None


def test_compute_calibration_metrics_exact_and_trash_leak() -> None:
    m_perf = compute_calibration_metrics([0, 0, 1, 2, 3, 4, 5], [0, 0, 1, 2, 3, 4, 5], keep_threshold=3.0)
    assert m_perf["spearman"] == 1.0
    assert m_perf["mae"] == 0.0
    assert m_perf["keep_f1"] == 1.0
    assert m_perf["trash_leak_rate"] == 0.0

    m_leak = compute_calibration_metrics([0, 0, 4, 5], [4, 0, 4, 5], keep_threshold=3.0)
    assert m_leak["trash_leak_rate"] == 0.5


def test_gold_calib_file_and_tier3_cpu_classifier_end_to_end(tmp_path: pathlib.Path) -> None:
    gold_path = pathlib.Path(__file__).resolve().parents[1] / "assets" / "vn_gold_quality_calib_v1.jsonl"
    assert gold_path.exists()
    rows = [json.loads(l) for l in gold_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) >= 60
    # Verify real balance across trash (0) and gold (4-5)
    assert sum(1 for r in rows if r["gold_score"] == 0) >= 15
    assert sum(1 for r in rows if r["gold_score"] >= 4) >= 15

    # Smoke-train Tier-3 CPU classifier on 40 rows and evaluate on held-out 20 rows
    train_rows = rows[:40]
    val_rows = rows[40:]
    model_path = tmp_path / "vn_quality_clf_smoke.joblib"
    report = train_lightweight_cpu_classifier(
        [r["text"] for r in train_rows],
        [float(r["gold_score"]) for r in train_rows],
        val_rows,
        model_path,
    )
    assert model_path.exists()
    assert report["cpu_docs_per_sec"] > 50.0

    scorer = load_vn_quality_scorer(model_path)
    sc, pr = scorer([
        "ỦY BAN NHÂN DÂN TỈNH QUẢNG NAM. QUYẾT ĐỊNH. Căn cứ Luật Tổ chức chính quyền địa phương; Căn cứ Nghị định...",
        "Vì sao hiện tượng quang hợp giúp thực vật chuyển hóa ánh sáng mặt trời thành năng lượng hóa học trong lục lạp?",
    ])
    assert len(sc) == 2 and len(pr) == 2
    assert 0.0 <= float(sc[0]) <= 5.0 and 0.0 <= float(sc[1]) <= 5.0
