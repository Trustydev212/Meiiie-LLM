"""Build the reviewed Vietnamese Wikisource reading exercises, using CPU only."""
import json
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
from tokenizers import Tokenizer

from meiiie.curriculum_references import pre_v63, sft_reference_files
from meiiie.build_sft_data import IDENTITY_EVAL_PROMPTS
from meiiie.build_sft_v6 import ASSETS, FROZEN, TOKENIZER, frozen_checker
from meiiie.chat_format import encode_multiturn_sft
from meiiie.dedup_audit import documents, file_sha256, words
from meiiie.eval_vn import vietnamese_ai_slop_hits
from meiiie.pack_midtrain import stable_bucket

VERSION = "vn_curated_gems_v1"
REPO = "wikimedia/wikisource"
REVISION = "f31a033f5f3d2107b3e864e578710df104a00baa"
SOURCE_FILE = "20231201.vi/train-00000-of-00001.parquet"
RAW = ASSETS / "hf_cache/wikimedia__wikisource" / SOURCE_FILE
RAW_SHA = "eb2ed9b6f9a587865de211cc08f51931f85c9736eab553cf3da2aae53d6f53d1"
OUT = ASSETS / "astra_curriculum"
MIDTRAIN = ASSETS.parent / "runs/midtrain_pilot_v1/midtrain_eval.bin"

# Page ID, attributed author, verified Wikisource revision, question, inclusive lines.
REVIEWED = [
    ('3850', 'Trần Tế Xương', 56243, 'Nhà thơ tính bỏ hai thứ nào? Chép câu thơ cho thấy lựa chọn ấy.', 4, 4),
    ('3857', 'Trần Tế Xương', 19757, 'Hai câu cuối tả cái nghề của ông này ra sao?', 3, 4),
    ('3895', 'Trần Tế Xương', 7284, 'Chép hai câu Tú Xương đặt việc “thi chữ” bên cạnh việc “thi phúc”.', 3, 4),
    ('3992', 'Trần Tế Xương', 7404, 'Hai câu nào nói đến cái may trong đường thi cử của gia đình ông lang?', 3, 4),
    ('3996', 'Trần Tế Xương', 202331, 'Ông tri phủ chịu phê chữ gì? Dẫn hai câu thơ để thấy ý giễu của tác giả.', 3, 4),
    ('3998', 'Trần Tế Xương', 7411, 'Nết cờ bạc của ông đốc học lộ ra ở hai câu nào?', 1, 2),
    ('4001', 'Trần Tế Xương', 14974, 'Những kẻ đi hót của trời sợ điều gì? Chép hai câu cuối.', 3, 4),
    ('4003', 'Trần Tế Xương', 19756, 'Tú Xương chơi chữ “ấm” với tên một món đồ bếp ngay ở câu nào?', 1, 1),
    ('4036', 'Trần Tế Xương', 7464, 'Hai câu nào cho thấy người kể cứ đến rằm tháng Tám lại gặp ông tiến sĩ này?', 3, 4),
    ('4037', 'Trần Tế Xương', 7465, 'Nhà thơ nhắc đến kinh và phép phù trong hai câu nào?', 3, 4),
    ('4951', 'Phan Bội Châu', 9533, 'Phan Bội Châu nhắn nhủ lớp trẻ cùng gánh vác việc chung bằng hai câu nào?', 3, 4),
    ('6674', 'Nguyễn Khuyến', 64893, 'Hai câu nào nối cái ý “hay ưa” với lời thú nhận chẳng bỏ được rượu?', 3, 4),
    ('6740', 'Nguyễn Khuyến', 70178, 'Trong lời ông trời, hai câu nào nhắc đến màu da và chuyện dì Oa?', 3, 4),
    ('6909', 'Nhượng Tống', 14866, 'Chữ “yêu nước” bật ra giữa cảnh tắm trong tù ở hai câu nào?', 3, 4),
    ('8129', 'Đạm Phương', 17388, 'Hình ảnh nào ở câu mở đầu trở lại trong câu kết? Chép nguyên câu kết.', 4, 4),
    ('8621', 'Học Lạc', 106704, 'Bọn trẻ trong ngõ đang chơi gì? Chép hai câu tả trò chơi ấy.', 3, 4),
    ('8745', 'Phan Thanh Giản', 106756, 'Hai câu nào ghi lại cái giật mình của người đi sứ khi thấy việc ở châu Âu?', 1, 2),
    ('10530', 'Lê Thánh Tông', 21521, 'Hai câu cuối ví việc nước với động tác dệt cửi như thế nào? Trả lời bằng nguyên văn.', 3, 4),
]


def phrases(text):
    tokens = words(text)
    return zip(*(islice(tokens, i, None) for i in range(7)))


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from strings(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from strings(item)


def build():
    if file_sha256(RAW) != RAW_SHA:
        raise ValueError("Wrong Wikisource train snapshot")
    pages = {r["id"]: r for r in pq.read_table(RAW).to_pylist()}
    tok = Tokenizer.from_file(str(TOKENIZER))
    frozen_hit, counts = frozen_checker()
    rows = {"train": [], "eval": []}
    fingerprints = set()
    lengths = []
    for page_id, author, revision, question, first, last in REVIEWED:
        family = f"viwikisource:{page_id}"
        split = "eval" if stable_bucket(family, 10) == 0 else "train"
        page = pages[page_id]
        verse, categories = page["text"].strip().split("\n\n")
        lines = [line.strip() for line in verse.splitlines()]
        if len(lines) != 4 or any(len(line.split()) != 7 for line in lines):
            raise ValueError(f"Incomplete quatrain in {family}")
        if "Thất ngôn tứ tuyệt" not in categories or not 1 <= first <= last <= 4:
            raise ValueError(f"Invalid reviewed span in {family}")
        poem = "\n".join(lines)
        answer = "\n".join(lines[first - 1:last])
        title = page["title"].removesuffix(f" ({author})")
        prompt = f"{title} ({author})\n\n{poem}\n\n{question}"
        messages = [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]
        parts = [question, poem, *lines, prompt, answer]
        if any(frozen_hit(t) or vietnamese_ai_slop_hits(t) for t in parts):
            raise ValueError(f"Frozen prompt or slop match in {family}")
        keys = set(phrases(prompt)) | set(phrases(answer))
        if keys & fingerprints:
            raise ValueError(f"Duplicate phrase across works in {family}")
        fingerprints.update(keys)
        encoded = encode_multiturn_sft(tok, messages, max_len=768)
        if encoded is None or encoded != encode_multiturn_sft(tok, messages, max_len=8192):
            raise ValueError(f"Packing dropped or clipped {family}")
        lengths.append(len(encoded[0]))
        rows[split].append({"family_id": family, "source": REPO, "source_revision": REVISION,
                            "source_split": "20231201.vi/train", "source_url": page["url"],
                            "edition": f"https://vi.wikisource.org/w/index.php?oldid={revision}",
                            "author": author, "title": page["title"], "license": "CC-BY-SA-3.0",
                            "split": split, "domain_tag": "<|hoithoai|>", "messages": messages})

    if any(not fingerprints.isdisjoint(phrases(prompt)) for prompt in IDENTITY_EVAL_PROMPTS):
        raise ValueError("Shared phrase with identity evaluation")

    inputs = {}

    def check_file(path, texts):
        n = 0
        for text in texts:
            n += 1
            collision = next((p for p in phrases(text) if p in fingerprints), None)
            if collision:
                raise ValueError(f"{path.name} contains shared phrase: {' '.join(collision)}")
        if not n:
            raise ValueError(f"Empty overlap reference: {path}")
        inputs[path.relative_to(ASSETS.parent).as_posix()] = {"sha256": file_sha256(pre_v63(path)), "fields_or_docs": n}

    for name in FROZEN:
        path = ASSETS / name
        with path.open(encoding="utf8") as stream:
            check_file(path, (s for line in stream for s in strings(json.loads(line))))
    for version in ("sft_v5", "sft_v6"):
        paths = sft_reference_files(ASSETS / version)
        if not {"train_sft.jsonl", "eval_sft.jsonl"} <= {p.name for p in paths}:
            raise FileNotFoundError(version)
        for path in paths:
            with pre_v63(path).open(encoding="utf8") as stream:
                check_file(path, (s for line in stream for s in strings(json.loads(line))))
    check_file(MIDTRAIN, (tok.decode(ids.tolist(), skip_special_tokens=True)
                          for _, ids in documents(MIDTRAIN, tok.get_vocab_size())))
    if not all(rows.values()):
        raise ValueError("Expected both work-disjoint splits")
    manifest = {"version": VERSION, "source": REPO, "revision": REVISION,
                "source_file": SOURCE_FILE, "source_sha256": RAW_SHA, "raw_train_pages": len(pages),
                "source_license": "CC BY-SA 3.0; https://creativecommons.org/licenses/by-sa/3.0/",
                "attribution": "Named poets and Vietnamese Wikisource contributors; immutable edition on each row.",
                "changes": "Project-written reading questions. Page categories removed, line margins trimmed; answers are exact lines.",
                "split_rule": "stable_bucket('viwikisource:' + page_id, 10) == 0 selects eval, before duplicate checks",
                "reviewed_for_pack": len(REVIEWED), "packed": {k: len(v) for k, v in rows.items()},
                "max_len": 768, "longest_encoded": max(lengths), "tokenizer_sha256": file_sha256(TOKENIZER),
                "dropped_at_packing": len(REVIEWED)-len(lengths), "slop_rule_hits": 0,
                "frozen_prompts": counts, "frozen_prompt_overlap": 0,
                "shared_normalized_7grams": 0, "reference_files": inputs,
                "scan": "All 7-word windows (NFC, casefold, Unicode word units) of both messages vs all JSON string fields and EOS-delimited decoded midtrain eval. Also frozen_checker on complete prompt, question, poem, answer and each verse."}
    with TemporaryDirectory(dir=OUT) as tmp:
        stage = Path(tmp)
        manifest["sha256"] = {}
        for split, records in rows.items():
            name = ("" if split == "train" else "eval_") + VERSION + ".jsonl"
            with (stage / name).open("w", encoding="utf8", newline="\n") as f:
                for record in records:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
            manifest["sha256"][name] = file_sha256(stage / name)
        manifest_name = "manifest_" + VERSION + ".json"
        (stage / manifest_name).write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
        for name in [*manifest["sha256"], manifest_name]:
            (stage / name).replace(OUT / name)
    return manifest


if __name__ == "__main__":
    print(json.dumps(build()["packed"]))

