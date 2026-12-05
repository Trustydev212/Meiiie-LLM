"""Build the SFT v5 bank on CPU from the pinned, already family-split train release."""

import json
import re
from hashlib import sha256 as hash_bytes
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.nn.functional import normalize

from meiiie.chat_format import format_messages_prompt
from meiiie.chat_studio import _load_model
from meiiie.fact_edit_layer import FactBank, FactRecord, normalized_span, prefill, sha256, strip_accents

ROOT = Path(__file__).resolve().parents[1]
CURRICULUM = ROOT / "assets/astra_curriculum"
TRAIN = CURRICULUM / "vn_geo_2025_2026_v1.jsonl"
DIALOGUE = CURRICULUM / "vn_natural_dialogue_v1.jsonl"
CHECKPOINT = ROOT / "runs/meiiie_160m_v2_a100/meiiie_sft_v5.pt"
TOKENIZER = ROOT / "assets/tokenizers/vn-bpe-32768-v2/tokenizer.json"
BANK = ROOT / "assets/fact_banks/vn_geo_2026_sft_v5.pt"
TAUS = (0.85, 0.90, 0.92, 0.94, 0.96, 0.98)

# Same place, different relation. These cues come from the train curriculum.
CUES = {
    "merger": "hợp thành|sắp xếp|sáp nhập|hợp nhất|nhập với|nhập vào|ghép vào|gộp|tỉnh cũ|địa bàn tỉnh|đơn vị cấp tỉnh riêng|tính riêng|mới chỉ gồm|đổi địa giới|thay đổi địa giới|chung đơn vị cấp tỉnh",
    "center": "trụ sở|ubnd|ủy ban nhân dân|trung tâm hành chính|trung tâm chính trị|cơ quan hành chính|trung tâm điều hành",
    "island": "đặc khu|trực thuộc|huyện đảo|một huyện|thuộc tỉnh|thuộc thành phố",
    "outlet": "nước|đổ vào|chảy vào|chảy ra|phụ lưu",
    "basin": "lưu vực",
    "Huế": "thừa thiên huế|trực thuộc trung ương|lên thành phố",
    "2025-07": "7/2025|7 năm 2025|bảy năm 2025",
    "2026-12": "12/2026|12 năm 2026|mười hai năm 2026",
}


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def prompt_ids(tok, question):
    text = format_messages_prompt([{"role": "user", "content": question}])
    return torch.tensor([tok.encode(text, add_special_tokens=False).ids])


def dialogue_controls():
    """Disjoint train families for calibration and final locality, 50 unique first turns each."""
    pools = [[], []]
    for r in rows(DIALOGUE):
        if r["split"] == "train":
            side = hash_bytes(r["family_id"].encode()).digest()[0] % 2
            pools[side].append(r["messages"][0]["content"])
    if min(map(len, pools)) < 50 or set(pools[0]) & set(pools[1]):
        raise ValueError("Insufficient disjoint dialogue controls")
    return [sorted(set(p), key=lambda q: hash_bytes(q.encode()).digest())[:50] for p in pools]


def specifications():
    """Yield canonical row, aliases, key prompts and reserved train paraphrases."""
    release = json.loads(TRAIN.with_name(TRAIN.stem + "_manifest.json").read_text(encoding="utf-8"))
    if sha256(TRAIN) != release["files_sha256"][TRAIN.name]:
        raise ValueError("Geography train release fingerprint mismatch")
    grouped = defaultdict(list)
    for r in rows(TRAIN):
        grouped[r["family_id"]].append(r)
    for family, group in sorted(grouped.items()):
        topic, subject = family.split("/")
        entries = [(r["messages"][0]["content"], r["messages"][1]["content"], r) for r in group]
        aliases = [subject]
        if topic == "merger":
            q, a, r = next(e for e in entries if e[0].startswith(("Những địa phương nào hợp thành", "Trong đợt sắp xếp cấp tỉnh")))
            if " hợp thành " in a:
                aliases = re.split(", | và ", a.split(" hợp thành ")[0])
            inverse = [p for p, _, _ in entries if p.startswith("Địa bàn tỉnh")]
            probes = [p for p, _, _ in entries if p.startswith(("Tháng 7/2025", "Mình ghi"))]
            keys = [q, *inverse, f"{subject} có sáp nhập với địa phương nào năm 2025 không?"]
            keys = keys[:3]
            for alias in aliases:
                if alias != subject:
                    keys.extend([f"{alias} ghép vào tỉnh nào?", strip_accents(f"{alias} cũ nhập vào đâu?")])
            yield family, r, aliases, keys, probes
        elif topic == "center":
            q, _, r = next(e for e in entries if e[1].startswith("Trung tâm đặt"))
            yield family, r, aliases, [q, f"UBND {subject} đặt trụ sở tại đâu?",
                                       f"Trung tâm điều hành {subject} ở đâu?",
                                       f"trung tâm hành chính của tỉnh {subject}"], [p for p, _, _ in entries if p != q]
        elif topic == "river":
            for p, a, r in entries:
                relation = "basin" if a.startswith("Phần lưu vực") else "outlet"
                if subject in {"Sông Hiếu", "Sông Chò", "Sông Giềng", "Sông Pha"}:
                    # Keep the source's geographic qualifier for homonymous rivers.
                    extended = re.search(re.escape(subject) + r" (?:ở|trong lưu vực|đổ vào) .+?(?= đổ vào|,|\?| nằm trên)", p, re.I)
                    if not extended:
                        raise ValueError(f"Missing river qualifier: {p}")
                    aliases = [extended[0]]
                yield f"{family}/{relation}", r, aliases, [p], []
        elif topic == "island":
            q, _, r = next(e for e in entries if e[0].startswith("Trong mô hình hai cấp"))
            probe = next(p for p, _, _ in entries if p.startswith("Trên bản đồ hành chính"))
            yield family, r, aliases, [q, f"Đặc khu {subject} thuộc tỉnh hay thành phố nào?"], [probe]
        elif topic == "timeline":
            for p, _, r in entries:
                if p.startswith("Trên bản đồ năm 2024 còn tên"):
                    yield "timeline/Huế", r, ["Huế"], [p], []
                elif p.startswith(("Bản đồ mình dùng còn ghi", "Đến ngày 2/12/2026")):
                    date = "2025-07" if "tháng 7/2025" in p else "2026-12"
                    yield "timeline/" + date, r, ["Việt Nam", "cả nước", "tỉnh thành", "đơn vị cấp tỉnh"], [p], []


@torch.inference_mode()
def build():
    torch.set_num_threads(4)
    model, _ = _load_model(CHECKPOINT, torch.device("cpu"))
    tok = Tokenizer.from_file(str(TOKENIZER))
    bank = FactBank([], tau=1.0, margin=0.005)
    prompts, probes = {}, []
    for fid, row, aliases, keys, reserve in specifications():
        answer = row["messages"][1]["content"]
        ids = tok.encode(answer, add_special_tokens=False).ids
        if tok.decode(ids) != answer:
            raise ValueError(f"Answer failed tokenizer round trip: {fid}")
        vectors = torch.cat([prefill(model, prompt_ids(tok, p))[2] for p in keys])
        topic, _, name = fid.partition("/")
        relation = name.split("/")[-1] if topic in ("river", "timeline") else topic
        cues = [normalized_span(cue) for cue in CUES[relation].split("|")]
        years = {"2025-07": [2025], "2026-12": [2026]}.get(relation, [2025, 2026])
        if topic == "river":
            years = [2026]
        bank.records.append(FactRecord(fid, sorted({normalized_span(a) for a in aliases}),
                                       normalize(vectors.float(), dim=1), ids + [tok.token_to_id("<|end|>")],
                                       answer, row["evidence"], "2026-12-02", cues, years))
        prompts[fid] = keys
        probes.extend((q, fid) for q in reserve)
    controls, _ = dialogue_controls()
    hard = [r["messages"][0]["content"] for r in rows(TRAIN)
            if r["family_id"].split("/")[0] in ("region", "code")]
    trials = []
    for question, target in probes + [(p, None) for p in controls + hard]:
        candidates = bank.candidates(question)
        ranks = bank.rank(prefill(model, prompt_ids(tok, question))[2][0], candidates) if candidates else []
        trials.append((target, ranks))
    curve = []
    for tau in TAUS:
        bank.tau = tau
        correct = wrong = false = hard_false = 0
        for i, (target, ranked) in enumerate(trials):
            hit, _ = bank.select(ranked)
            if hit:
                correct += target == hit.fact_id
                wrong += target is not None and target != hit.fact_id
                false += target is None and i < len(probes) + len(controls)
                hard_false += i >= len(probes) + len(controls)
        curve.append(dict(tau=tau, correct=correct, wrong_fact=wrong, false_triggers=false, hard_false=hard_false))
    # Prefer locality, then correct retrieval, then the strictest equally good threshold.
    winner = min(curve, key=lambda c: (c["false_triggers"] + c["hard_false"], -c["correct"], c["wrong_fact"], -c["tau"]))
    bank.tau = winner["tau"]
    metadata = dict(version="1.1", checkpoint_sha256=sha256(CHECKPOINT), tokenizer_sha256=sha256(TOKENIZER),
                    tau=bank.tau, margin=bank.margin)
    BANK.parent.mkdir(exist_ok=True)
    tmp = BANK.with_suffix(".tmp")
    torch.save(dict(**metadata, records=[asdict(r) for r in bank.records]), tmp)
    tmp.replace(BANK)
    manifest = dict(**metadata, bank_sha256=sha256(BANK), train=TRAIN.name, train_sha256=sha256(TRAIN),
                    dialogue_sha256=sha256(DIALOGUE), calibration_positives=len(probes),
                    calibration_negatives=len(controls), hard_negatives=len(hard), curve=curve, key_prompts=prompts,
                    calibration_questions=[q for q, _ in probes], facts=len(bank.records))
    BANK.with_suffix(".manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print({k: manifest[k] for k in ("facts", "tau", "calibration_positives", "curve")}, flush=True)


if __name__ == "__main__":
    build()
