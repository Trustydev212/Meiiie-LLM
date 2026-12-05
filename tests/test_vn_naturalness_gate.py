import hashlib
import json
import unicodedata

import numpy as np
import pytest
from sklearn.metrics import confusion_matrix, roc_auc_score

from meiiie.vn_naturalness_gate import MODEL, logic_flags, naturalness_reward_modifier, score_reply
from research.train_vn_naturalness_gate import SPLITS, corpus, key, summary


@pytest.mark.parametrize(("reply", "flag"), [
    ("Chắc chắn rồi, mai mình đến.", "canned_open"),
    ("”Dưới đây là vài cách làm.", "canned_open"),
    ("Là một mô hình AI, tôi có thể kể thêm.", "canned_open"),
    ("Ta có thể làm việc một cách hiệu quả.", "translationese"),
    ("Không phải nước mà là trà. Không chỉ thơm mà còn ngon.", "contrast_overuse"),
    ("Tuy nhiên, cần lưu ý là trời sắp mưa.", "stock_transition"),
    ("Mẹ đi chợ. Mẹ đi chợ.", "repeat_3gram"),
    ("Chiều nay mẹ về, chiều nay mẹ về.", "repeat_4gram"),
    ("Tôi muốn nói một điều. Tôi muốn nói chuyện nhà. Tôi muốn nói thêm.", "stuck_stem"),
    ("Không, " * 20, "repeat_3gram"),
    ("Đậu hũ, đậu hũ, đậu hũ.", "short_cycle"),
    ("…", "empty"),
])
def test_explicit_evidence_overrides_length_and_probability(reply, flag):
    result = score_reply(reply)
    assert flag in result.flags and -0.35 <= result.modifier < 0
    assert score_reply(unicodedata.normalize("NFD", reply)) == result


@pytest.mark.parametrize("reply", ["42", "3.14", "Huế.", "Chưa đủ dữ kiện.",
                                   "Không phải hôm nay, mà là ngày mai.", "Mẹ không chỉ trồng ổi mà còn trồng rau."])
def test_clean_short_reply_abstains(reply):
    assert logic_flags(reply) == ()
    assert naturalness_reward_modifier(reply) == 0


def test_spaced_refrain_and_single_transition_in_long_prose():
    stanza = "Em nhớ gì, một bến sông?\nMái chèo vừa khuất.\nEm nhớ gì, mùi rơm mới?\nEm nhớ gì?"
    assert "stuck_stem" not in logic_flags(stanza)
    long_text = "Tóm lại, " + " ".join(str(i) for i in range(125))
    assert "stock_transition" not in logic_flags(long_text)
    assert "stock_transition" in logic_flags(long_text + ". Tóm lại, ta về.")


def test_prompt_copy_and_requested_quotation():
    sentence = "Ngoại để hai quả xoài trên chiếc đĩa xanh."
    assert score_reply(sentence, sentence).modifier == -0.35
    assert "prompt_echo" in logic_flags(sentence, "Hỏi xem " + sentence)
    assert naturalness_reward_modifier(sentence, "Chép lại câu sau. " + sentence) == 0
    assert naturalness_reward_modifier(sentence, "Đọc mẩu chuyện và cho biết ngoại để trái cây ở đâu. " + sentence) == 0


def test_artifact_and_heldout_predictions():
    import joblib
    manifest = json.loads(MODEL.with_suffix(".manifest.json").read_text(encoding="utf8"))
    assert hashlib.sha256(MODEL.read_bytes()).hexdigest() == manifest["sha256"]
    parts = corpus()
    for i, split in enumerate(SPLITS):
        assert summary(parts[split]) == manifest["partitions"][split]
        for earlier in SPLITS[:i]:
            assert {r.group for r in parts[earlier]}.isdisjoint(r.group for r in parts[split])
            assert {key(r.text) for r in parts[earlier]}.isdisjoint(key(r.text) for r in parts[split])
    model, calibrator = joblib.load(MODEL)
    from meiiie.vn_naturalness_gate import normalize
    rows = parts["eval"]
    p = calibrator.predict_proba(model.decision_function([normalize(r.text) for r in rows]).reshape(-1, 1))[:, 1]
    y = np.array([r.label for r in rows])
    assert roc_auc_score(y, p) == pytest.approx(manifest["held_out"]["roc_auc"], abs=1e-12)
    assert confusion_matrix(y, p >= .5).ravel().tolist() == manifest["held_out"]["confusion_tn_fp_fn_tp"]
    assert score_reply(rows[0].text).probability == pytest.approx(p[0])


def test_shipped_cpu_generations():
    path = MODEL.parents[2] / "runs/meiiie_160m_v2_a100/baseline_sft_v5_blind20.json"
    results = json.loads(path.read_text(encoding="utf8"))["results"]
    scores = {}
    for row in results:
        prompts = row.get("turns") or [row["prompt"]]
        for i, (g, prompt) in enumerate(zip(row["generations"], prompts, strict=True)):
            scores[row["id"], i] = score_reply(g["reply"], prompt)
    assert len(scores) == 28
    assert all(0 <= s.probability <= 1 and -0.35 <= s.modifier <= 0.10 for s in scores.values())
    assert all(scores[id_, 0].modifier == -.35 for id_ in ("ab1-001", "ab1-080", "ab1-076"))
