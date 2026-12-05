"""Build GD5 from individually composed dialogues grouped by everyday situation.

Run from the repository root with py -m meiiie.build_vn_natural_dialogue.
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import re
import sys
from tempfile import TemporaryDirectory
import unicodedata

from tokenizers import Tokenizer

from meiiie.build_vn_multiturn_constraints import frozen_index, norm
from meiiie.build_sft_v6 import ASSETS, MAX_LEN, TOKENIZER, read_rows
from meiiie.chat_format import encode_multiturn_sft
from meiiie.eval_vn import vietnamese_ai_slop_hits

SOURCE = "vn_natural_dialogue_v1"
DOMAIN = "<|hoithoai|>"
OUT = ASSETS / "astra_curriculum"
CASES = Path(__file__).with_name("vn_natural_dialogue_cases.txt")
PILLARS = dict(P="practical", E="explanation", W="writing", F="followup", H="uncertainty")
BANNED = ("người mẫu ngôn ngữ", "mô hình ngôn ngữ", "là một ai", "trí tuệ nhân tạo",
          "chắc chắn rồi", "hy vọng điều này giúp ích", "hi vọng điều này giúp ích",
          "từ có vần", "đảo chữ", "anagram", "palindrome")
# Reviewed unaccented vocabulary and adjacent unaccented word pairs for this closed corpus.
# Vietnamese expressions such as "in ra" and "tai nghe" must survive the English check.
ASCII_WORDS = frozenset("""
ai album an anh axit b ba ban bao bay be bi bo bong bung ca cam canh cao cau cay chai chan chanh
chay che chen chi chia cho chua chui chung co coi com con cong cua cung da dang danh dao di do dung
duy em ga gang ghi gia gian giao gom gu hai hay hoa hoan hong huy huynh im in kem keo khai khay khe
khen khi kho khoai khoan khoang khoanh khu khui khung khuy khuya kia kim lan lang lau lem len leo li
linh lo loa lui ly mai man mang manh may me men mi micro minh miu mong mu mua my n na nam nan nay
ngang ngay nghe nghi ngon nha nhanh nhau nheo nho nhu nhung non nong oanh pha phanh phe phi phim pin
qua quai quan quanh quay quen quy ra rang rao rau ray reo ro ru rung ruy sai san sang sao sau sen
sim sinh so soi su sung suy ta tai tam tan tay tham than thang thanh thau thay theo thi thong thu
thui ti tia tim tin tinh to toa tra trai trang tranh trao treo trong trung truy tung ty va vai vali
vang vay veo vi video vinh vo vui vy xa xanh xay xe xem xen xin xoay xong xu xui xung y yoga
""".split())
ASCII_PAIRS = frozenset((
    "ai bao|ai mang|ai trong|album theo|anh em|anh xem|ba chai|ba mua|ba nghe|ba trang|be cho|bung ra|"
    "bung trong|ca dao|canh chua|canh thay|canh trong|cao che|cao hay|cao mu|cao su|chen qua|chi li|"
    "chia ba|chia sai|chia sao|chia theo|cho ai|cho ba|cho con|cho em|cho hai|cho ngon|cho nhanh|"
    "cho nhau|cho tay|cho thu|cho vui|cho xem|cho xong|chung hay|chung trong|coi cho|coi phim|con gom|"
    "con hay|con mang|con nghe|con nha|con theo|con xin|dao trong|do em|do hoa|em ba|em cho|em ghi|"
    "em hai|em in|em mang|em mua|em quanh|em sinh|em thanh|em trai|em tranh|em vo|em xin|gang tay|"
    "ghi ba|ghi chi|ghi danh|ghi ngay|ghi nhanh|ghi ra|ghi theo|ghi trong|gian qua|gian xem|gom sau|"
    "gom theo|gom xe|hai anh|hai ba|hai chi|hai chung|hai ly|hai tai|hai tay|hai trong|hai xe|hay che|"
    "hay chia|hay cho|hay do|hay ghi|hay gia|hay hai|hay mua|hay ngay|hay pha|hay quay|hay sai|"
    "hay sau|hay theo|hay treo|hoa hay|hoa ra|hong ngay|in ba|in cho|in hai|in ra|in xong|khay cho|"
    "khay sen|khay trong|khi anh|khi chia|khi cho|khi gia|khi giao|khi hai|khi in|khi mang|khi mua|"
    "khi nghe|khi pha|khi qua|khi quy|khi ra|khi thanh|khi thay|khi theo|khi tin|khi trao|khi treo|"
    "khi xe|khi xem|kho em|khoai lang|khung nha|khung ngang|khung tranh|kia cho|lan man|lan xa|lem sang|li ti|"
    "mai em|mai ngay|mang canh|mang cho|mang hai|mang hoa|mang loa|mang nha|mang qua|mang ra|mang sen|"
    "mang theo|mang tranh|mang trong|mang vi|mang xe|may vai|mua ba|mua chung|mua ghi|mua hay|mua rau|mua hoa|mua khi|"
    "mua y|my mang|na theo|nay con|nay em|nay qua|nay sau|ngang hay|ngang qua|ngang sao|ngay hay|"
    "ngay khi|ngay sau|ngay trong|ngay trung|nghe loa|nghe nha|nghe sau|nghe than|nghe theo|nghe to|"
    "nghe trang|nghe vang|nghe xa|nghe xem|ngon ngay|ngon sau|nhau cho|nhau hai|phi cho|phim nha|"
    "qua em|qua hai|qua khung|qua tay|qua tin|qua treo|qua xin|quay ra|quen tay|quy cho|ra chia|ra ga|"
    "ra hai|ra hay|ra hong|ra khi|ra mua|ra sao|ra to|ra xa|ra xem|rau nha|rau to|sai hay|sang chai|"
    "sang coi|sang giao|sang khay|sao chai|sao cho|sao dao|sao ghi|sao gom|sao hai|sao khi|sao lau|"
    "sao tan|sao tay|sao trong|sau ca|sau hai|sau khi|sau nha|sau va|suy ra|ta hay|tai nghe|tan nhanh|"
    "tay khi|tay phe|tham gia|tham quan|thay khay|thay khi|thay nhau|theo anh|theo khu|theo khung|"
    "thi xong|thu gom|tin cho|to cho|to hai|tra hai|tra ra|tra sao|tra xem|tra xong|trai vo|trang che|"
    "trang con|trang em|trang in|trang sau|trang trong|tranh nhau|tranh trong|treo cao|trong ba|"
    "trong hay|trong khay|trong khi|trong khu|trong khung|trong rau|trong thau|trong tin|trong tranh|"
    "trong veo|va nhau|vali to|vay cho|vi sinh|xa hai|xa vai|xanh em|xanh trong|xay trong|xe cho|"
    "xe ghi|xe khi|xe phanh|xe qua|xe quay|xem ai|xem con|xem danh|xem gia|xem hai|xem nan|xem phim|"
    "xem qua|xem quy|xem sau|xem theo|xem trong|xem vai|xin chung|xin in|xin rau|xong hay|xung quanh"
).split("|"))


def check_text(text):
    if not text or text.strip() != text or re.search(r"[\[\]<>\u200b\ufeff]", text):
        raise ValueError(f"empty, placeholder or markup: {text}")
    normalized = f" {norm(text)} "
    if vietnamese_ai_slop_hits(text) or any(f" {phrase} " in normalized for phrase in BANNED):
        raise ValueError(f"slop or banned phrase: {text}")
    folded = unicodedata.normalize("NFC", text).casefold()
    for word in re.findall(r"[^\W\d_]+", folded):
        if word.isascii() and word not in ASCII_WORDS:
            raise ValueError(f"unreviewed ASCII word {word!r}: {text}")
    for a, b in re.findall(r"(?=\b([a-z]+)[\s-]+([a-z]+)\b)", folded):
        if f"{a} {b}" not in ASCII_PAIRS:
            raise ValueError(f"unreviewed ASCII phrase {a} {b}: {text}")


def load_cases():
    families = {}
    for line in CASES.read_text(encoding="utf-8").splitlines():
        if line.startswith("# "):
            family = line[2:]
            if family in families:
                raise ValueError(f"repeated heading {family}")
            families[family] = []
        elif line:
            pillar, *texts = line.split("|")
            if len(texts) not in (2, 4, 6):
                raise ValueError(line)
            messages = [dict(role=("user", "assistant")[i % 2], content=t) for i, t in enumerate(texts)]
            families[family].append(dict(source=SOURCE, family_id=f"{SOURCE}/{family}",
                                         domain_tag=DOMAIN, pillar=PILLARS[pillar], messages=messages))
    return families


def legacy_index():
    keys, sizes = set(), {}
    for filename in ("train_sft", "eval_sft", "eval_identity", "luc_bat_prompts"):
        rows = read_rows(ASSETS / "sft_v5" / (filename + ".jsonl"))
        sizes[filename] = len(rows)
        for row in rows:
            texts = [m["content"] for m in row.get("messages", [])]
            texts.extend(row[k] for k in ("prompt", "prefix", "reference") if k in row)
            if not texts:
                raise ValueError(f"unrecognized sft_v5 row in {filename}")
            keys.update(norm(t) for t in texts)
    return keys, sizes


def partition(families):
    ordered = sorted(families, key=lambda f: sha256(f.encode()).digest())
    result = {"train": [], "eval": []}
    for i, family in enumerate(ordered):
        split = "eval" if i < 6 else "train"
        result[split].extend(dict(r, split=split) for r in families[family])
    for rows in result.values():
        rows.sort(key=lambda r: sha256(r["messages"][0]["content"].encode()).digest())
    return result


def audit(rows, tokenizer, hits, legacy, seen):
    turns, pillars = Counter(), Counter()
    lengths = []
    for row in rows:
        messages = row["messages"]
        texts = [m["content"] for m in messages]
        if len(texts) not in (2, 4, 6):
            raise ValueError("expected one to three exchanges")
        if [m["role"] for m in messages] != ["user", "assistant"] * (len(texts)//2):
            raise ValueError(f"invalid role sequence: {messages}")
        for t in texts:
            check_text(t)
            key = norm(t)
            if key in legacy or key in seen:
                raise ValueError(f"duplicate message: {t}")
            seen.add(key)
        for t in [*texts, " ".join(texts), " ".join(texts[::2])]:
            if suites := hits(t):
                raise ValueError(f"frozen overlap {suites}: {t}")
        packed = encode_multiturn_sft(tokenizer, messages, domain_tag=DOMAIN,
                                      max_len=MAX_LEN, require_complete_end=True)
        if packed is None:
            raise ValueError(f"packing dropped {row['family_id']}")
        lengths.append(len(packed[0]))
        turns[len(texts)//2] += 1
        pillars[row["pillar"]] += 1
    return dict(rows=len(rows), families=len({r["family_id"] for r in rows}), turns=dict(sorted(turns.items())),
                pillars=dict(sorted(pillars.items())), max_encoded_tokens=max(lengths))


def build(target=OUT):
    splits = partition(load_cases())
    hits, suites = frozen_index()
    legacy, sizes = legacy_index()
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    manifest = dict(version=SOURCE, authorship="original Vietnamese, composed for GD5",
                    verified_human_rows=0, source_review_seed=5160,
                    source_review={
                        "5CD-AI/Vietnamese-Multi-turn-Chat-Alpaca": "10 sampled; translated SQL syntax",
                        "hoanghai2110/vietnamese-dataset": "10 sampled; canned opening and HyperMamba identity",
                        "taidng/UIT-ViQuAD2.0": "10 sampled from cached train parquet; extractive spans, including two empty answers",
                        "uitnlp/vicoqa": "official train split gated (401); excluded",
                        "HAT-FU/vicoqa_chat_v1": "10 random train rows plus 10 in viewer rows 310..409; mismatched answers and translated passages"},
                    family_split="six lowest SHA-256 family keys to eval before audit and packing",
                    tokenizer=TOKENIZER.relative_to(ASSETS).as_posix(), tokenizer_sha256=sha256(TOKENIZER.read_bytes()).hexdigest(),
                    max_len=MAX_LEN, require_complete_end=True, frozen_prompt_counts=suites, sft_v5_rows_checked=sizes)
    seen = set()
    hashes = {}
    target.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target) as tmp:
        stage = Path(tmp)
        for split, rows in splits.items():
            name = ("eval_" if split == "eval" else "") + SOURCE + ".jsonl"
            path = stage / name
            path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf8", newline="\n")
            stats = audit(read_rows(path), tokenizer, hits, legacy, seen)
            n = len(rows)
            if not (n == 60 if split == "eval" else 600 <= n <= 800):
                raise ValueError(f"{split}: {n} rows")
            if set(stats["pillars"]) != set(PILLARS.values()) or len(set(stats["pillars"].values())) != 1:
                raise ValueError(f"{split}: pillar imbalance")
            if split == "train" and (n-stats["turns"].get(1, 0))*5 < n*2:
                raise ValueError("insufficient train follow-ups")
            manifest[split] = stats
            hashes[name] = sha256(path.read_bytes()).hexdigest()
        manifest["audit"] = dict(vietnamese_ai_slop_hits=0, banned_phrase_hits=0, placeholder_hits=0,
                                 unreviewed_ascii_spans=0, dropped_rows=0, repeated_messages=0,
                                 sft_v5_duplicate_messages=0, frozen_overlap_rows=dict.fromkeys(suites, 0),
                                 family_overlap=len(set(r["family_id"] for r in splits["train"]) &
                                                    set(r["family_id"] for r in splits["eval"])))
        if manifest["audit"]["family_overlap"]:
            raise ValueError("family leakage")
        manifest["sha256"] = hashes
        name = f"manifest_{SOURCE}.json"
        (stage / name).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8", newline="\n")
        for filename in (*hashes, name):
            (stage / filename).replace(target / filename)
    return manifest


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(build(), ensure_ascii=False, indent=2))
    for row in random.Random(5160).sample(read_rows(OUT / f"{SOURCE}.jsonl"), 8):
        print("\n" + row["family_id"])
        for m in row["messages"]:
            print(m["role"], m["content"], sep=": ")
