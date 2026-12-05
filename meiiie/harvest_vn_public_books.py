"""Harvest contiguous Vietnamese reading passages from the three pinned Wikimedia dumps, on CPU."""
import bz2
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from html import unescape
import json
from pathlib import Path
import re
import unicodedata
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

from tokenizers import Tokenizer

from meiiie.build_sft_data import IDENTITY_EVAL_PROMPTS
from meiiie.build_sft_v6 import ASSETS, FROZEN, TOKENIZER
from meiiie.curriculum_references import pre_v64
from meiiie.build_vn_deep_reasoning import MIDTRAIN, PINNED_REFERENCES, text_fields
from meiiie.chat_format import encode_multiturn_sft
from meiiie.dedup_audit import documents, file_sha256, grams, words

BOOKS = ASSETS / "public_books"
VERSION = "vn_public_books_sft_v1"
SOURCES = {"viwikisource": ("20261202", 600), "viwikibooks": ("20261201", 500),
           "viwikiquote": ("20261201", 300)}
DUMP_SHA = {
    "viwikisource": "c1b8e1b880fbd5027d7b511c1b0fa315f316f96a3768b4e79ab211a8afcc85cc",
    "viwikibooks": "940c5b94990dd6155a57de22d2560d171c5a755d0fa253b0be4659cccf0f695f",
    "viwikiquote": "ac9f666187c2d99654c762f3d2cd4361dfa8f2f4e54d1836f9f79d610724bcf1",
}
TOKENIZER_SHA = "f45a9dd7b38a165f714415b5a48d817aef477653ecc50a4acdd229cd076905a4"
SFT63 = {"train_sft.jsonl": "e544002fca4cbbd3fae3e22ae8c53f4fdd3c0a938300d93be95d6fdeca5fd26f",
         "eval_sft.jsonl": "cd118b468fb1d056616ec173b0f78d7fe421e43912eae5a904befc65bb62ab26"}
SEED = "BOOK-1/"
def digest(s):
    return sha256(s.encode()).hexdigest()


def line(row):
    return json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"


def triples(ws):
    return zip(ws, ws[1:], ws[2:])


class Screen:
    """Fixed-width fingerprints save RAM. A collision can only reject an extra candidate."""
    def __init__(self, tok):
        self.tok = tok
        self.exact, self.w8, self.t8, self.v3 = set(), set(), set(), set()
        self.lexicon = {}
        self.inventory = {}

    def add(self, text, ids=None, vivid=False):
        ids = self.tok.encode(text, add_special_tokens=False).ids if ids is None else ids
        self.t8.update(map(hash, grams(ids)))
        ws = words(text)
        if not ws:
            return
        self.exact.add(digest(" ".join(ws)))
        wi = [self.lexicon.setdefault(w, len(self.lexicon)+1) for w in ws]
        self.w8.update(map(hash, grams(wi)))
        if vivid:
            self.v3.update(triples(wi))

    def reason(self, text, ids=None):
        ws = words(text)
        wi = [self.lexicon.get(w, 0) for w in ws]
        if digest(" ".join(ws)) in self.exact:
            return "exact"
        if not self.v3.isdisjoint(triples(wi)):
            return "vivid_word3"
        if not self.w8.isdisjoint(map(hash, grams(wi))):
            return "word8"
        ids = self.tok.encode(text, add_special_tokens=False).ids if ids is None else ids
        if not self.t8.isdisjoint(map(hash, grams(ids))):
            return "token8"
        return None


def references(tok):
    sc = Screen(tok)
    identity = list(IDENTITY_EVAL_PROMPTS)
    key = "IDENTITY_EVAL_PROMPTS"
    check = sha256(json.dumps(identity, ensure_ascii=False).encode()).hexdigest()
    if check != PINNED_REFERENCES[key] or len(identity) != 8:
        raise ValueError(key)
    for p in identity:
        sc.add(p)
    sc.inventory[key] = dict(prompts=len(identity), sha256=check)
    names = [*FROZEN, *(n.removeprefix("assets/") for n in PINNED_REFERENCES if n.startswith("assets/sft_v5/")),
             *("sft_v6/"+n for n in SFT63)]
    for rel in names:
        path = pre_v64(ASSETS / rel)
        checksum = file_sha256(path)
        if checksum != (SFT63[path.name] if rel.startswith("sft_v6/") else PINNED_REFERENCES["assets/"+rel]):
            raise ValueError("Reference changed: "+rel)
        counts = Counter()
        seen = set()
        with path.open(encoding="utf8") as f:
            for record in f:
                r = json.loads(record)
                ps = r.get("turns") or [r.get("question") or r.get("prompt") or ""]
                choices = r.get("choices", [])
                bare = [re.sub(r"^[A-Z][.)]\s*", "", c) for c in choices]
                counts.update(records=1, prompts=len(ps) if rel in FROZEN else 0, choices=len(choices))
                vivid = "vivid_idioms" in rel
                if vivid:
                    for s in [*ps, *choices, *bare]:
                        sc.add(s, vivid=True)
                ms = [m["content"] for m in r.get("messages", [])]
                if ms:
                    packed = encode_multiturn_sft(tok,r["messages"],max_len=1 << 30)
                    if packed is not None:
                        sc.t8.update(map(hash, grams(packed[0])))
                fields = [*text_fields(r), *bare, " ".join(ps+bare), " ".join(ps),
                          " ".join(ms), " ".join(ms[::2]), " ".join(ms[1::2])]
                for s in fields:
                    if s and (key := digest(s)) not in seen:
                        seen.add(key)
                        sc.add(s)
        if rel in FROZEN and counts["prompts"] != FROZEN[rel]:
            raise ValueError((rel, counts))
        if ("vivid_idioms" in rel and counts["choices"] != 800) or ("vmlu_valid" in rel and counts["choices"] != 2949):
            raise ValueError((rel, counts))
        sc.inventory[rel] = dict(sha256=checksum, unique_fields=len(seen), **counts)
    key = MIDTRAIN.relative_to(ASSETS.parent).as_posix()
    checksum = file_sha256(MIDTRAIN)
    if checksum != PINNED_REFERENCES[key]:
        raise ValueError(key)
    n = 0
    eos = tok.token_to_id("<eos>")
    tail = []
    for _, arr in documents(MIDTRAIN, tok.get_vocab_size()):
        ids = arr.tolist()
        decoded = tok.decode(ids)
        sc.add(decoded, ids)
        # Also cover raw binary windows ending in or crossing the document EOS.
        sc.t8.update(map(hash, grams(tail + ids[:7])))
        ending = tail + ids[-7:] + [eos]
        sc.t8.update(map(hash, grams(ending[-8:])))
        tail = ending[-7:]
        sc.t8.update(map(hash, grams(tok.encode(decoded, add_special_tokens=False).ids)))
        n += 1
    sc.inventory[key] = dict(sha256=checksum, documents=n)
    return sc


@dataclass
class Page:
    title: str
    page_id: str
    rev_id: str
    raw: str


def pages(path, counts):
    with bz2.open(path) as f:
        it = ET.iterparse(f, events=("start", "end"))
        _, root = next(it)
        for event, node in it:
            if event != "end" or not node.tag.endswith("}page"):
                continue
            counts["xml_pages"] += 1
            if node.findtext("{*}ns") != "0":
                counts["non_mainspace"] += 1
            elif node.find("{*}redirect") is not None:
                counts["redirect"] += 1
            else:
                yield Page(*(node.findtext(p) or "" for p in
                             ("{*}title", "{*}id", "{*}revision/{*}id", "{*}revision/{*}text")))
            root.remove(node)
            node.clear()


FRAME = re.compile(r"\{\{|\}\}|\{\||\|\}|\[\[|\]\]")
CLOSE = {"{{": "}}", "{|": "|}", "[[": "]]"}
BREAK = "\n\ufffd\n"
MEDIA = re.compile(r"^(?:file|image|category|thể loại|hình|tập tin|bản mẫu|đặc biệt|tác gia|chủ đề):", re.I)


def render(op, inner):
    if op == "{|":
        return BREAK
    name, *args = inner.split("|")
    name = name.strip()
    key = name.casefold().replace("_", " ")
    if op == "[[":
        if MEDIA.match(name.lstrip(":")) or name.startswith(("/", "../", "#")):
            return ""
        if args:
            return args[-1].strip()
        if ":" in name:
            return name.split(":", 1)[1] if key.startswith(("w:", "s:")) else ""
        return name
    if key in {"văn", "thơ", "prose", "poem", "center", "giữa", "căn giữa", "larger", "nhỏ", "small", "drop cap", "dropcap"} and len(args) == 1 and not args[0].lstrip().startswith(("style=", "class=")):
        return args[0]
    if key in {"w", "wikipedia link"} and args:
        return args[-1]
    if key in {"đầu đề", "header", "chú thích", "reflist", "danh sách tham khảo"} or key.startswith(("pd-", "chất lượng", "điều hướng")):
        return ""
    # An unknown inline template might carry a noun, equation or character.
    return BREAK


def unwind(s):
    stack, buf, pos = [], [], 0
    for m in FRAME.finditer(s):
        buf.append(s[pos:m.start()])
        t = m[0]
        if t in CLOSE:
            stack.append((t, buf))
            buf = []
        elif not stack or CLOSE[stack[-1][0]] != t:
            return BREAK
        else:
            op, parent = stack.pop()
            replacement = render(op, "".join(buf))
            # Quarantine both halves of a paragraph around an unknown inline body.
            if replacement == BREAK and op == "{{":
                replacement = "\ufffd"
            buf = parent
            buf.append(replacement)
        pos = m.end()
    return "".join(buf) + s[pos:] if not stack else BREAK


BLOCK = re.compile(r"<(ref|references|gallery|table|math|syntaxhighlight|source|pre|code|score|noinclude|timeline|mapframe|imagemap)\b[^>]*(?<!/)>(.*?)</\1\s*>", re.I | re.S)
TAG = re.compile(r"</?(?:span|div|p|b|i|strong|em|big|small|center|blockquote|poem|section|br|hr|u|sup|sub|font|templatestyles)\b[^>]*>", re.I)
END = re.compile(r"^(?:chú thích|liên kết ngoài|tham khảo|xem thêm|nguồn tham khảo|tài liệu tham khảo|đọc thêm|thiếu nguồn|không rõ nguồn)$", re.I)
DIRTY = re.compile(r"[{}\[\]|<>\\=_~\ufffd\u200b\ufeff\u3400-\u9fff]|https?://|www\.|&[#\w]+;|\b(?:wikimedia|wikibooks|wikisource|wikiquote|wikihow|wikipedia|hình bên|xem hình|nhấn vào|click here|mục lục)\b", re.I)
VI = re.compile("[ăđơưạ-ỹ]", re.I)
FOREIGN = re.compile(r"\b(?:the|this|with|that|which|their|from|pour|avec|cette|dans|vous)\b", re.I)
HOLE = re.compile(r"(?<=\w)[ \t\u00a0]{2,}(?=\w)|(?<=\w) +(?=[,.;!?])")
EXCLUDE = re.compile(r"^(?:trang chính|công báo|nghị (?:quyết|định)|quyết định|thông tư|(?:bộ )?luật\b|hiến pháp|pháp lệnh|tuyên bố|công ước|chỉ thị|thông cáo|danh mục|muggles|harry potter|hay day)|(?:mục lục|trang bìa|vũ khí|chất nổ|thuốc nổ|súng|chế bom|tấn công mạng)", re.I)


# Reviewed collections. The encyclopedia dumps also contain treaties, laws, fandom
# stubs, automatically translated taxon lists and unrelated current-affairs articles.
AUTHORS = set("""Thạch Lam|Ngô Tất Tố|Hồ Biểu Chánh|Phan Khôi|Nam Cao|Khái Hưng|Phạm Quỳnh|Nguyễn Huy Tưởng|Hoàng Ngọc Phách|Vũ Trọng Phụng|Phạm Đình Hổ|Phạm Duy Tốn|Trần Trọng Kim|Trương Vĩnh Ký|Nguyễn Bá Học|Nguyễn Trọng Thuật|Nguyễn Công Hoan|Lê Văn Trương|Nguyễn Tuân|Nguyễn Du|Tản Đà|Nguyễn Đình Chiểu|Nguyễn Bính|Nguyễn Trãi|Tú Xương|Trần Tế Xương|Hàn Mặc Tử|Nguyễn Nhược Pháp|Đông Hồ|Nguyễn Bỉnh Khiêm|Phan Châu Trinh|Phan Bội Châu|Nguyễn Trọng Quản|Huỳnh Thúc Kháng|Phan Kế Bính|Nguyễn Văn Vĩnh""".split("|"))
TEXTBOOKS = set("""Bách khoa thư về Động vật|Hệ sinh thái rừng tự nhiên chủ yếu ở Việt Nam|Từ điển Phát minh|Hóa học đại cương|Kiến thức về ngôi sao|Đất nước Ai Cập|Tìm hiểu Ấn Độ|Bách khoa toàn thư Lịch sử|Hình thành và phát triển Lịch|Lịch sử châu Âu|Kỹ thuật xây gạch đá|Tìm hiểu Mông Cổ|Học Python|Giáo dục Việt Nam Cộng hòa|Thiên văn học đại cương|Đổi mới phương pháp dạy học ở trường trung học phổ thông|Sách điện từ|Giải phẫu và Sinh lý học Động vật|Bảo vệ môi trường|Hình thành và phát triển Nhà Thương|Di sản thế giới|Lịch sử văn minh nhân loại|Địa lý đại cương về thế giới|Sách toán|Các vua và hoàng hậu của Anh|Khoa học tự nhiên 6|Sách điện|Sách điện thông tin|Các quốc gia|Vật lý đại cương|Hình thành và phát triển Nhà Hạ|Nhập môn Lượng giác|Sách điện tử|An toàn lao động và vệ sinh lao động trong xây dựng""".split("|"))

# Repeated transcription/translation defects seen in the actual export. Reject
# the unit; guessing the missing letters would change the source passage.
DAMAGE = re.compile(r"(?<=[^\W\d_])[,;!?](?=[^\W\d_])|(?<=[a-zà-ỹ])\.(?=[A-ZĐÀ-Ỹ])|"
                    r"\b(?:tưyền|thao lắo|nhất đinh|đối tợng|hơi hướn|thân thể nàng lướt hiện|chơi với Hạ viện|"
                    r"của của|được tiếp được|mỗi lúc môi|xã hội ai|nhu cầu tham quan|Hạ viện và Hạ viện|trùng trùng trùng|"
                    r"đá số|định cho những ngôi lớn|mở mắt ra thì nó|siêu khuẩn|virus|vi rút|vi-rút|xxx|"
                    r"hoa kỳ xâm lược ba lan|tổng thống (?:hiện tại|hiện nay)|nổ hạt nhân)\b", re.I)
NAV = re.compile(r"\b(?:xem (?:hình|bảng|sơ đồ|phần) (?:bên|dưới|trên)|hình (?:sau đây|minh họa bên)|"
                 r"mục bên (?:trên|dưới)|trang (?:chính|trước|kế tiếp)|đang được biên soạn|liên kết ngoài|"
                 r"nguyên liệu chế tạo bom|binh pháp chế tạo|điều chế ma túy)\b", re.I)
TAXON_LIST = re.compile(r"(?m)^(?:[A-Z][a-z]+(?:idae|inae|iformes|idae|oidea)|[A-Z][a-z]+ \([^()\n]+?\):).*?(?:Bao gồm|Khoảng \d+ loài)")
EXCLUDED_TOPICS = re.compile(r"(?:bom|vũ khí|tên lửa|đạn dược|súng|xe tăng|cung tên|lựu đạn|vi.?rút|virus|siêu khuẩn|chất độc|thuốc trừ sâu|chất nổ|phân hạch|tác chiến|khai thác lỗ hổng)", re.I)


# These collections mix sound passages with mistranslated history, implausible
# invention dates and machine-translated animal catalogs. Admit only read-back units.
REVIEW_ONLY = {"Lịch sử châu Âu","Các quốc gia","Từ điển Phát minh","Bách khoa thư về Động vật"}
REVIEWED_DOCUMENTS = {
    '5c376f832905b359d2e3d1b304ab6de9dc06ee1da2ad9a9ac4a0f1af3279a9f7',  # Lịch sử châu Âu/Châu Âu từ 1918 đến 1945
    '4d02177142df7c15436b9c6dc49bb8f55e35376a92fcddc3f0eebd2c1e974a21',  # Lịch sử châu Âu/Cuộc khủng hoảng của giai đoạn cuối Trung Cổ
    '64fe5fc2db1148f3e26e7a357078b9a02725249ac666b89ce04d7ee55dc261b9',  # Từ điển Phát minh/Máy đo nồng độ cồn
    '32133a2b7daeccec13bcc5642e1093b8dda0742b110cc63a9737e1a2a62e2bac',  # Bách khoa thư về Động vật/Mèo
    '86903f88bcfe41c0de66b061f1a6767560b6181a6dd7728a0168cb3cbf43fbad',  # Bách khoa thư về Động vật/Mèo
    'a13851b8a15256f3f5c7f6a69a995578ace6b09a91033df43e1d4d96228c5694',  # Bách khoa thư về Động vật/Mèo
    '3208f351c3170f98f72a069797217a42ff8b8817503af366eeb12e05a5340ccf',  # Bách khoa thư về Động vật/Sư tử
    '23343f21bdd82f3cc2d5801b2c9d935292a399f7b65ed8de5679d5de8f54225c',  # Bách khoa thư về Động vật/Ngựa
    '2f3262885b60ff6cb920a04b4955620e027f9f203dd4fa32be04f0b0e830b306',  # Bách khoa thư về Động vật/Lạc đà
    '6472ed356a4904f877e07d77a95d56de4380cd8fa3c11530a4885c57e74ca7b9',  # Bách khoa thư về Động vật/Voi
    '7baa7d48214b2aae9931d008b5fae2776d56b8c0e6dc9634d70f90b0f54ad603',  # Bách khoa thư về Động vật/Hươu cao cổ
    'a4ed8b96248806c581ccfa6f0278848c9da0eebc85ba766145427469c2795507',  # Bách khoa thư về Động vật/Cáo
    'ee6cee04b1dc293bd28b80ef530266444179ab0d03b515c5b7db839d15e31616',  # Bách khoa thư về Động vật/Chuột túi
}


READBACK_ERROR = re.compile(r"\x60|\b(?:thồi cậu|thi hỏng ái|mất ổ định|độ trắng|kế hoạch trẻ|xuống vịt|các ngôi lớn|"
                            r"bùn ba|thỉnh thỏang|dưới dất|đối tợng|chời búp bê|được ngủ đươc|cặp môi tươi, khiến cho chị cành|"
                            r"sự ấy chức đúng|sao thiếu thốn|thao lắo|của của|chậm rãi chậm rãi|lù lù mà bí mật như một con quái vật nó thường gặp ta|"
                            r"lão khâu trữ|trong hinduism|thành phần chrome|tây welsh)\b", re.I)


def blocks(raw):
    s = unicodedata.normalize("NFC", unescape(raw)).replace("\u00ad", "")
    s = re.sub(r"<!--.*?-->", "", s, flags=re.S)
    s = re.sub(r"<(?:ref|references)\b[^>]*?/\s*>", "", s, flags=re.I)
    s = re.sub(r"<nav\b[^>]*>.*?</nav\s*>", BREAK, s, flags=re.I | re.S)
    s = re.sub(r"<(div|section)\b[^>]*(?:class|id)=[\"'][^\"']*\b(?:navbox|navigation|toc|toccolours)\b[^\"']*[\"'][^>]*>.*?</\1\s*>",
               BREAK, s, flags=re.I | re.S)
    s = BLOCK.sub(lambda m: "" if m[1].lower() in ("ref", "references") else "\ufffd", s)
    # Linked entries on indexes can have long labels that read like sentences.
    s = re.sub(r"(?m)^\s*(?:\[\[(?![^\]\n]*(?:thể loại|tập tin):)[^\]\n]+\]\][ \t]*)+$", "\ufffd", s, flags=re.I)
    s = unwind(s)
    s = re.sub(r"\[(?:https?://|//)[^\s\]]+(?:\s+([^\]]+))?\]", lambda m:m[1] or "", s)
    s = re.sub(r"(?i)<br\s*/?>|</(?:p|div|poem)>", "\n", s)
    s = re.sub(r"'{2,5}", "", TAG.sub("", s))
    return s.splitlines()


def clean_line(s):
    s = s.strip()
    if not s or DIRTY.search(s) or HOLE.search(s) or re.search(r"\b(?:wiki\w+|chưa có nội dung)\b", s, re.I):
        return ""
    if re.match(r"^[-_*#=:;!]{2,}|^\d+\.\s*$", s):
        return ""
    return " ".join(s.split())


def vietnamese(s):
    ws = words(s)
    return (len(VI.findall(s)) >= max(1, len(ws)*0.17)
            and len(FOREIGN.findall(s)) < max(1, len(ws)*0.025))


def units(raw, minimum, discarded=None):
    """Pair adjacent physical paragraphs up to a reading-length unit. Never bridge rejected lines."""
    group = []
    separator = ""
    source_lines = blocks(raw)
    for index, src in enumerate([*source_lines, "\ufffd"]):
        if not src.strip():
            separator = "\n\n"
            continue
        h = src.strip(" =\t").strip()
        if src.lstrip().startswith("=") and END.fullmatch(h):
            break
        s = clean_line(src)
        if s and (s.startswith(("*", "#", ":", ";")) or not vietnamese(s)):
            s = ""
        if s and len(s.split()) < 6 and not s.startswith(("-", "—", "–")):
            s = ""
        if not s and discarded is not None and index < len(source_lines):
            if HOLE.search(src.strip()):
                discarded["ocr_spacing"] += 1
            elif DIRTY.search(src) or src.lstrip().startswith(("*","#",":",";","=")):
                discarded["markup_heading_or_list"] += 1
            elif not vietnamese(src):
                discarded["language"] += 1
            else:
                discarded["fragment"] += 1
        if s:
            if group:
                group.append(separator or "\n")
            group.append(s)
        separator = ""
        if not s or sum(map(len,group)) >= minimum:
            txt = "".join(group)
            if len(txt) >= minimum and re.search(r'[.!?…”»:](?:[”"’)]|$)', txt):
                yield txt
            group = []


def quotes(raw):
    """Read Vietnamese quote records with an explicit author AND a named work."""
    active = False
    # Each * metadata line governs just the following *: quotation. Stop at a
    # new item or heading, so bilingual equivalents never inherit attribution.
    citation = ""
    for row in raw.splitlines():
        row = row.strip()
        if row.startswith("="):
            heading = row.strip("= ").casefold()
            if heading in ("trích dẫn", "tiếng việt", "văn thơ", "văn xuôi", "thơ"):
                active = True
            elif heading in ("tiếng anh", "tiếng pháp", "thiếu nguồn", "liên kết ngoài", "không rõ nguồn"):
                active = False
            citation = ""
        elif active and re.match(r"^\*'{2,3}(?:~|\d{3,4})'{2,3}\s*,", row):
            fields = row.split(",",1)[1]
            citation = clean_line(" ".join(blocks(fields)))
            # A named old work linked to Wikisource avoids treating every
            # third-party quotation on Wikiquote as freely reusable.
            if (citation.split(",", 1)[0].strip() not in AUTHORS
                    or not re.search(r"\[\[:?s:", fields, re.I) or not 5 <= len(citation) <= 180):
                citation = ""
        elif active and citation and re.match(r"^\*:(?!:)", row):
            lines = [clean_line(s) for s in blocks(row[2:].strip())]
            if lines and all(lines):
                quote = "\n".join(lines)
                if vietnamese(quote) and len(quote) >= 35:
                    yield citation + "\n" + quote
            citation = ""
        elif row:
            citation = ""


def group_id(source, title, raw):
    work = title.split("/")[0].strip()
    m = re.search(r"(?im)^\s*\|\s*(?:tác giả|author)\s*=[ \t]*([^|}\n]*)", raw)
    author = (m[1].strip() if m else "")
    if re.search(r"[\[\]{}<>]", author):
        author = clean_line(unwind(author)) or ""
    author = " ".join(author.split())
    return work, author


def partition(source, work, author):
    family = source + "/" + " ".join(words(author or work))
    # Fix the literary salt by author inventory before deduplication. It reserves
    # whole authors while keeping the large Hồ Biểu Chánh collection for training.
    salt = SEED+"literature/6/" if source == "viwikisource" else SEED
    return "eval" if int(digest(salt+family)[:8], 16) % 8 == 0 else "train"


def corpus_name(source):
    return source.replace("viwiki", "vi_wiki") + "_clean.jsonl"


def harvest(stage, sc):
    summary = {}
    seen = set()
    for source, (date, minimum) in SOURCES.items():
        path = BOOKS / "raw" / f"{source}-{date}-pages-articles.xml.bz2"
        checksum = file_sha256(path)
        if checksum != DUMP_SHA[source]:
            raise ValueError("Input dump changed: "+path.name)
        stat, rejected, units_rejected, discarded = Counter(), Counter(), Counter(), Counter()
        target = stage / corpus_name(source)
        with target.open("w", encoding="utf8", newline="\n") as out, (stage/(source+".eval")).open("w",encoding="utf8",newline="\n") as held:
            for p in pages(path, stat):
                stat["mainspace_nonredirect"] += 1
                if not p.page_id or not p.rev_id:
                    raise ValueError(p.title)
                if EXCLUDE.search(p.title):
                    rejected["excluded_title"] += 1
                    continue
                work, author = group_id(source, p.title, p.raw)
                if ((source == "viwikisource" and author not in AUTHORS)
                        or (source == "viwikibooks" and work not in TEXTBOOKS)
                        or EXCLUDED_TOPICS.search(p.title)):
                    rejected["outside_book_collection"] += 1
                    continue
                split = partition(source, work, author)
                candidates = units(p.raw, minimum, discarded)
                if source == "viwikiquote":
                    cited = list(quotes(p.raw))
                    content_chars = sum(len(q.partition("\n")[2]) for q in cited)
                    candidates = ["\n\n".join(cited)] if content_chars >= minimum else []
                examined = kept = 0
                for i, s in enumerate(candidates):
                    examined += 1
                    if DAMAGE.search(s) or NAV.search(s) or TAXON_LIST.search(s) or READBACK_ERROR.search(s):
                        units_rejected["damaged_or_editorial"] += 1
                        continue
                    if source == "viwikibooks" and work in REVIEW_ONLY and digest(s) not in REVIEWED_DOCUMENTS:
                        units_rejected["unreviewed_mixed_quality_collection"] += 1
                        continue
                    ids = sc.tok.encode(s, add_special_tokens=False).ids
                    reason = sc.reason(s, ids)
                    key = digest(" ".join(words(s)))
                    if reason or key in seen:
                        units_rejected[reason or "duplicate"] += 1
                        continue
                    seen.add(key)
                    domain = source.removeprefix("vi")
                    row = dict(dump_source=path.name,page_id=p.page_id,rev_id=p.rev_id,title=p.title,
                               revision_url=f"https://vi.{domain}.org/w/index.php?oldid={p.rev_id}",
                               work=work,author=author,unit=i,split=split,tokens=len(ids),text=s)
                    (out if split == "train" else held).write(line(row))
                    stat[split+"_documents"] += 1
                    stat[split+"_tokens"] += len(ids)
                    kept += 1
                if kept:
                    stat["pages_with_survivors"] += 1
                else:
                    rejected["all_units_rejected" if examined else "no_substantial_clean_unit"] += 1
        summary[source] = dict(input=path.name,bytes=path.stat().st_size,sha256=checksum,
                               counts=stat, dropped_pages=rejected, dropped_units=units_rejected,
                               rejected_nonblank_lines=discarded,
                               output_sha256=file_sha256(target))
        print(source, stat, rejected, units_rejected, flush=True)
    return summary


def write_json(path, obj):
    path.write_bytes((json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True)+"\n").encode())


def rows(path):
    with path.open(encoding="utf8") as f:
        for record in f:
            yield json.loads(record)


READINGS = Path(__file__).with_name("public_book_readings.tsv")
QUOTAS = {"eval": {"viwikisource": 26, "viwikibooks": 14}, "train": {"viwikisource": 260, "viwikibooks": 140}}


def make_pack(stage, sc, readings=READINGS, quotas=QUOTAS):
    by_page = defaultdict(list)
    for record in readings.read_text("utf8").splitlines():
        page_id, key, excerpt, question, answer = record.split("\t")
        if not 150 <= len(excerpt) <= 900 or not question.endswith("?") or not answer.strip():
            raise ValueError(key)
        by_page[page_id].append((key, excerpt, question, answer))
    output = {}
    held = Screen(sc.tok)
    held_authors, held_works = set(), set()
    used = set()
    for split, targets in quotas.items():
        selected = []
        for source, target in targets.items():
            pool = {}
            path = stage/(source+".eval" if split=="eval" else corpus_name(source))
            for doc in rows(path):
                if split == "train" and (doc["work"] in held_works or doc["author"] in held_authors or held.reason(doc["text"])):
                    continue
                for key, excerpt, q, a in by_page.get(doc["page_id"], ()):
                    expected = digest(doc["dump_source"]+"|"+doc["page_id"]+"|"+excerpt)[:16]
                    start = doc["text"].find(excerpt)
                    if key != expected or start < 0:
                        continue
                    prompt = excerpt+"\n\n"+q
                    messages = [dict(role="user",content=prompt), dict(role="assistant",content=a)]
                    views = (excerpt,q,a,prompt,prompt+" "+a)
                    if any(sc.reason(s) or (split == "train" and held.reason(s)) for s in views):
                        continue
                    packed = encode_multiturn_sft(sc.tok,messages,max_len=768,require_complete_end=True)
                    if packed is None or len(packed[0])>768 or packed[0][-1]!=sc.tok.token_to_id("<eos>"):
                        raise ValueError("Incomplete SFT sequence: "+key)
                    windows = tuple(map(hash, grams(packed[0])))
                    if not sc.t8.isdisjoint(windows) or (split == "train" and not held.t8.isdisjoint(windows)):
                        continue
                    provenance = {k: doc[k] for k in ("dump_source","title","page_id","rev_id","revision_url","work","author","unit")}
                    pool[key] = dict(source=VERSION, family_id=source+"/"+doc["work"],split=split,**provenance,
                                     excerpt=excerpt, question=q, excerpt_start=start,
                                     document_sha256=digest(doc["text"]),tokens=len(packed[0]),messages=messages)
            taken = 0
            spans = defaultdict(list)
            for key in sorted(pool, key=lambda k:digest(SEED+k)):
                row = pool[key]
                excerpt_id = " ".join(words(row["excerpt"]))
                start = row["excerpt_start"]
                end = start + len(row["excerpt"])
                previous = spans[row["document_sha256"]]
                if excerpt_id in used or any(start < b and a < end for a,b in previous):
                    continue
                previous.append((start,end))
                used.add(excerpt_id)
                selected.append(row)
                taken += 1
                if split == "eval":
                    if row["author"]:
                        held_authors.add(row["author"])
                    held_works.add(row["work"])
                    encoded = encode_multiturn_sft(sc.tok,row["messages"],max_len=768)
                    held.t8.update(map(hash, grams(encoded[0])))
                    for field in (row["question"],row["excerpt"],*(m["content"] for m in row["messages"]),
                                  " ".join(m["content"] for m in row["messages"])):
                        held.add(field)
                if taken == target:
                    break
            if taken != target:
                raise ValueError(f"{split}/{source}: {taken} approved / {target} requested")
        output[split] = sorted(selected, key=lambda r:digest(r["excerpt"]))
    return output, held, held_works, held_authors


def finish(stage, sources, sc, output, held, held_works, held_authors):
    corpus_hashes = {}
    for source in SOURCES:
        path = stage/corpus_name(source)
        counts = sources[source]["counts"]
        document_ids = set()
        page_ids = set()
        removed = Counter()
        with path.with_suffix(".filtered").open("w",encoding="utf8",newline="\n") as f:
            for doc in rows(path):
                quoted_held = source == "viwikiquote" and any(
                    quote.split(",",1)[0] in held_authors for quote in doc["text"].split("\n\n"))
                reason = ("held_work_or_author" if quoted_held or doc["work"] in held_works or doc["author"] in held_authors
                          else held.reason(doc["text"]))
                if reason:
                    removed[reason] += 1
                    counts["train_documents"] -= 1
                    counts["train_tokens"] -= doc["tokens"]
                else:
                    f.write(line(doc))
                    document_ids.add(digest(doc["text"]))
                    page_ids.add(doc["page_id"])
        path.with_suffix(".filtered").replace(path)
        counts["published_pages"] = len(page_ids)
        sources[source]["heldout_filter"] = dict(removed)
        sources[source]["output_sha256"] = file_sha256(path)
        corpus_hashes[source] = document_ids
    sft_files = {}
    for split, batch in output.items():
        name = ("" if split=="train" else "eval_")+VERSION+".jsonl"
        with (stage/name).open("w",encoding="utf8",newline="\n") as f:
            for row in batch:
                source = row["dump_source"].split("-")[0]
                if split == "train" and row["document_sha256"] not in corpus_hashes[source]:
                    raise ValueError("Missing source document for "+row["title"])
                f.write(line(row))
        sft_files[name] = dict(rows=len(batch), works=len({r["family_id"] for r in batch}),
                               by_source=dict(Counter(r["dump_source"].split("-")[0] for r in batch)),
                               max_tokens=max(r["tokens"] for r in batch),sha256=file_sha256(stage/name))
    # Audit the bytes on disk, including all prompt/answer boundary views,
    # before publishing the manifests. Counts describe actual emitted fields.
    checked = Counter()
    overlaps = Counter(dict.fromkeys(("exact","word8","token8","vivid_word3"),0))
    def verify(text):
        reason = sc.reason(text)
        if reason:
            overlaps[reason] += 1
    for source in SOURCES:
        for doc in rows(stage/corpus_name(source)):
            verify(doc["text"])
            checked[source] += 1
    for filename in sft_files:
        for row in rows(stage/filename):
            turns = [m["content"] for m in row["messages"]]
            for text in (row["excerpt"],row["question"],*turns," ".join(turns)):
                verify(text)
                checked[filename] += 1
            ids = encode_multiturn_sft(sc.tok,row["messages"],max_len=768)[0]
            if not sc.t8.isdisjoint(map(hash,grams(ids))):
                overlaps["token8"] += 1
    if any(overlaps.values()):
        raise ValueError(f"Published-field overlap: {overlaps}")
    audit = dict(references=sc.inventory, tokenizer_sha256=TOKENIZER_SHA, sft_release="sft_v6.3",
                 scope="NFC casefold word-exact field, contiguous word8 and production token8; VIVID word3 in every training/eval text",
                 fields_rechecked=dict(checked), accepted_overlap=dict(overlaps))
    write_json(stage/"manifest_public_books_v1.json",dict(sources=sources,**audit,
               count_unit="32k BPE IDs of text, no domain tag/BOS/EOS",
               split="Hash author for literature, root book title for textbooks before dedup; omit reserved groups from midtrain."))
    name = "manifest_"+VERSION+".json"
    write_json(stage/name, dict(version=VERSION, files=sft_files, max_len=768, **audit,
               readings_sha256=file_sha256(READINGS), held_works=sorted(held_works),held_authors=sorted(held_authors),
               input_dumps={src:summary["sha256"] for src,summary in sources.items()},
               train_eval_common_works=0, train_eval_common_known_authors=0))
    for f in [*(corpus_name(s) for s in SOURCES),"manifest_public_books_v1.json"]:
        (stage/f).replace(BOOKS/f)
    for f in [*sft_files,name]:
        (stage/f).replace(ASSETS/"astra_curriculum"/f)
    return sft_files


def main():
    if file_sha256(TOKENIZER) != TOKENIZER_SHA:
        raise ValueError("Production tokenizer changed")
    tok = Tokenizer.from_file(str(TOKENIZER))
    sc = references(tok)
    with TemporaryDirectory(dir=BOOKS) as tmp:
        stage = Path(tmp)
        sources = harvest(stage, sc)
        output, held, works, authors = make_pack(stage, sc)
        print(finish(stage,sources,sc,output,held,works,authors),flush=True)


if __name__ == "__main__":
    main()
