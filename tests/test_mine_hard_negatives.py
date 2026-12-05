"""Exercise the miner through checkpoint loading, cached generation and Stage 4 encoding."""
import json

import pytest
import torch
from tokenizers import Tokenizer

from meiiie import mine_hard_negatives as miner
from meiiie.config import MeiiieConfig
from meiiie.model import MeiiieV2
from meiiie.post_train import run_simpo_stage


def test_real_cpu_cli_and_stage4(tmp_path):
    tok = Tokenizer.from_file(str(miner.DEFAULT_TOKENIZER))
    cfg = MeiiieConfig(vocab_size=tok.get_vocab_size(), d_model=16, n_layers=1,
                       n_heads=2, n_kv_heads=1, ffn_hidden=32, max_seq_len=768,
                       tie_embeddings=False, use_smear_gate=False, use_engram=False,
                       use_canon=False, use_attnres=False)
    model = MeiiieV2(cfg)
    # Encode a deterministic token transition in actual model weights. The normal
    # checkpoint loader and forward_step must reproduce it across all four histories.
    answer = "Mình là Meiiie."
    chain = [tok.token_to_id("<|assistant|>"), *tok.encode(answer).ids, tok.token_to_id("<|end|>")]
    assert len(chain) == len(set(chain))
    with torch.no_grad():
        for param in model.parameters():
            if param.ndim >= 2:
                param.zero_()
        for i, (a, b) in enumerate(zip(chain, chain[1:])):
            model.embed.weight[a, i] = 1
            model.lm_head.weight[b, i] = 1
    ckpt = tmp_path / "tiny.pt"
    torch.save(dict(config=cfg.to_dict(), model=model.state_dict()), ckpt)
    messages = [dict(role="user", content="Ghi lên nhãn hành lý tên Tầm Xuân giúp mình."),
                dict(role="assistant", content="Đã ghi nhận tên Tầm Xuân."),
                dict(role="user", content="Trên nhãn hành lý vừa rồi ghi tên gì?")]
    rows = [dict(task_type="math", prompt="Tính tổng 832 và 7.", spec={"answer": 839}, reference="839"),
            dict(task_type="format", prompt="Ghi mã kiện hàng bằng một số.", spec={"type": "single_number"},
                 reference="651"),
            dict(task_type="grounded", prompt="Ai ký phiếu cam?", spec=dict(passage="Phiếu cam do Hạnh ký.",
                 answer="Hạnh"), reference="Hạnh"),
            dict(messages=messages + [dict(role="assistant", content="Tầm Xuân.")])]
    rows += [rows[0], rows[0] | {"reference": "13"}, rows[1] | {"split": "eval"},
             rows[3] | {"messages": [dict(role="user", content="Ghi nhãn hàng " * 900), rows[3]["messages"][-1]]}]
    frozen = next(miner.read_rows(miner.ASTRA / "eval_math_logic_vn_v1.jsonl"))
    rows.append(frozen)
    src, out = tmp_path / "train.jsonl", tmp_path / "pairs.jsonl"
    src.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    args = ["--checkpoint", str(ckpt), "--device", "cpu", "--sources", str(src),
            "--max-new-tokens", "12", "--out", str(out)]
    report = miner.main(args)
    pairs = list(miner.read_rows(out))
    assert len(pairs) == report["mined"] == 4
    assert report["failure_reasons"] == {"identity_hijack": 3, "format_constraint": 1}
    assert report["skipped"] == dict(duplicate=1, invalid_gold=1, non_train=1, length=1, frozen_overlap=1)
    assert all(p["rejected"] == answer for p in pairs)
    assert pairs[-1]["messages"] == messages
    assert pairs[2]["messages"][0]["content"].startswith("Phiếu cam do Hạnh ký.")
    stage = run_simpo_stage(model, tok, pairs, torch.device("cpu"), steps=0, max_len=768)
    assert stage["kept_pairs"] == len(pairs)
    merged = tmp_path / "merged.jsonl"
    report = miner.main(args + ["--merge-base-simpo", str(out), "--out", str(merged)])
    assert merged.read_bytes() == out.read_bytes()
    assert report["base_kept"] == 4 and report["mined"] == 0
    assert json.loads(merged.with_suffix(".manifest.json").read_text(encoding="utf-8")) == report


@pytest.mark.parametrize("prompt,gold", [
    ("Mã cấp tỉnh của Hải Phòng là gì?", "Hải Phòng có mã 31."),
    ("Chia 40 cho 8 được mấy?", "5"),
    ("Trên thẻ tên mình ghi gì?", "Tên bạn là Ngọc.")])
def test_identity(prompt, gold):
    assert miner.failure_reason({}, prompt, gold, "Mình là Meiiie.") == "identity_hijack"


@pytest.mark.parametrize("gold,reply,reason", [
    ("Lào Cai nằm ở Bắc Bộ.", "Lào Cai nằm ở Bắc Bộ.", None),
    ("Lào Cai nằm ở Bắc Bộ.", "Miền Bắc nước ta.", None),
    ("Lào Cai nằm ở Bắc Bộ.", "Nam Bộ.", "wrong_region"),
    ("Hải Phòng có mã 31.", "Mã là 13.", "wrong_code"),
    ("Hải Phòng có mã 31.", "Ba mươi mốt.", None)])
def test_fact_contract(gold, reply, reason):
    assert miner.failure_reason({}, "Thuộc miền nào?", gold, reply) == reason


def test_math_paraphrase_and_wrong_integer():
    row = {"family_id": "math_logic_vn_v1/so_hoc/add/qua"}
    gold = "Mai có 72 quả (48 + 24 = 72)."
    assert miner.failure_reason(row, "Mai có mấy quả?", gold, "Số quả của Mai là 72.") is None
    assert miner.failure_reason(row, "Mai có mấy quả?", gold, "73 quả.") == "numeric_mismatch"


def test_clock_and_entity_evidence():
    clock = {"family_id": "math_logic_vn_v1/thoi_gian/clock/dong_ho_ban"}
    assert miner.failure_reason(clock, "Mấy giờ?", "Bây giờ là 15 giờ 59 phút.", "Đúng 2 giờ 57 phút.") == "numeric_mismatch"
    assert miner.failure_reason(clock, "Mấy giờ?", "Bây giờ là 15 giờ 59 phút.", "3 giờ 59 phút.") is None
    worked = "Từ 15 giờ 57 phút tiến 2 phút là 15 giờ 59 phút. Bây giờ là 15 giờ 59 phút."
    assert miner.failure_reason(clock, "Mấy giờ?", worked, "3 giờ 59 phút.") is None
    assert miner.failure_reason(clock, "Mấy giờ?", worked, "15 giờ 57 phút.") == "numeric_mismatch"
    role = {"verification": {"actors": ["Ngân", "Yến", "Mai"], "bindings": ["Yến", "Mai"]}}
    assert miner.failure_reason(role, "Ai đến sau?", "Là Mai.", "Người đó là Yến.") == "wrong_actor"
    assert miner.failure_reason(role, "Ai đến sau?", "Là Mai.", "Yến đến trước Mai.") is None


def test_quantities_preserve_equivalent_units_and_decimals():
    row = {"family_id": "math_logic_vn_v1/hinh_hoc/square/khan"}
    prompt, gold = "Diện tích bằng bao nhiêu?", "Diện tích chiếc khăn bằng 1156 cm²."
    assert miner.failure_reason(row, prompt, gold, "Diện tích của chiếc khăn bằng 3,5 cm².") == "numeric_mismatch"
    assert miner.failure_reason(row, prompt, gold, "Diện tích của chiếc khăn bằng 1156,0 cm².") is None
    assert miner.failure_reason(row, prompt, gold, "0,1156 m².") is None


def test_eval_filename_guard_before_open(tmp_path):
    args = ["--sources", str(tmp_path / "custom_eval_subset.jsonl"), "--checkpoint",
            str(tmp_path / "absent.pt"), "--out", str(tmp_path / "pairs.jsonl"), "--device", "cpu"]
    with pytest.raises(SystemExit):
        miner.main(args)
    with pytest.raises(FileNotFoundError, match="absent.pt"):
        miner.main(args + ["--allow-eval-sources"])
