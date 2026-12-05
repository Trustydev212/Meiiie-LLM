"""Shared source and dialogue checks for the two extractive Wikipedia curricula."""

import re

from meiiie.build_sft_v5 import TRANSLATED_OR_AI_NOISE_RE
from meiiie.data_clean import normalize_text
from meiiie.eval_vn import vietnamese_ai_slop_hits


NOISE = re.compile(
    r"[<>\[\]{}*_#`|\\/@=~\u0250-\u02af\u02c8\u02cc\u02d0\u200b-\u200f\ufffd]|"
    r"&(?:\w+|#\d+);|\b(?:https?:|www\.)|\b\w+\.(?:com|org|vn|net|edu|gov)\b|"
    r"\.{2,}|…|'{2,}|(?:thumb|nhỏ|trái|phải)\|", re.I
)
# Remove citations, labelled pronunciation and subject lifespan annotations.
# Keep other qualifiers intact by skipping the sentence.
ANNOTATION = re.compile(r"\[\d+\]| *\((?:IPA\s*:|phát âm\s*:)[^();]{1,100}\)", re.I)
DATE = r"(?:(?:ngày )?\d{1,2} tháng \d{1,2} (?:năm )?)?\d{3,4}"
CJK = r"[\u3400-\u9fff]+"
NAME = r"(?:[A-ZĐÀ-Ỹ][^\W\d_]* ){0,5}[A-ZĐÀ-Ỹ][^\W\d_]*"
BIO = re.compile(
    rf"^([^(),.;!?]{{1,80}}?) \( *(?:(?:chữ [Hh]án: *{CJK}|tên (?:khai sinh|thật)(?: là)?:? {NAME})"
    rf"(?:[,;] *)?)?(?:sinh (?:năm )?{DATE}|{DATE} *[–—-] *{DATE}) *\)(?=,| là )"
)
HAN_NAME = re.compile(rf" *\((?:chữ [Hh]án: *)?{CJK}\)")


def clean_lead(lead):
    text = HAN_NAME.sub("", BIO.sub(r"\1", ANNOTATION.sub("", lead)))
    return " ".join(text.split())


def answer_from_lead(lead, min_words=18):
    cleaned = clean_lead(re.sub(r" *\(\s*\)(?=[ ,.;])", "", lead))
    end = 0
    for _ in range(2):
        stop = re.search(r"[.!?](?= |$)", cleaned[end:])
        if not stop:
            return None
        end += stop.end()
        answer = cleaned[:end]
        # Reject initials, abbreviated titles and sentences fused by extraction.
        if (NOISE.search(answer) or re.search(r"[():]|(?<!\d)\.(?! |$)|\.(?=[^\d\s])", answer)
                or re.search(r"\b(?:[^\W\d_]|TS|ThS|GS|PGS|TP|St|Dr|Jr|Mr|v\.v)\.$", answer, re.I)
                or answer.count('"') % 2 or answer.count("“") != answer.count("”")
                or (end < len(cleaned) and not cleaned[end:].lstrip()[:1].isupper())):
            return None
        count = len(answer.split())
        if count > 85:
            return None
        if count >= min_words:
            return answer
    return None


CATALOG = re.compile(r"\b(?:tiểu hành tinh|vành đai chính|hành tinh nhỏ)\b|\(\d{3,6}\)", re.I)
CATALOG_NAME = re.compile(r"\b(?:(?:NGC|HD|IC|Gliese|Messier)\s*[- ]?\d+|Messier)\b", re.I)
MAJOR_SKY = {"mặt trời", "sao thủy", "sao kim", "trái đất", "sao hỏa", "sao mộc",
             "sao thổ", "sao thiên vương", "sao hải vương", "thiên hà tiên nữ", "ngân hà"}
FAMILIAR_ORGANISMS = {"lúa", "lúa nước", "ngô", "ong mật", "cá voi xanh", "hổ", "voi châu á", "gấu trúc lớn"}
TAXON = re.compile(r"\b(?:là (?:một |một trong các )?(?:phân )?(?:loài|chi|họ|phân họ|bộ côn trùng)\b|thuộc (?:chi|họ)\b)", re.I)
ADMIN = re.compile(r"\b(?:(?:từng|trước đây|vốn|nguyên) là (?:một )?(?:xã|phường|thị trấn|huyện|thị xã|quận|tỉnh)|"
                   r"là (?:một )?(?:(?:xã|phường|thị trấn|làng|thôn|ấp|bản|công xã)\b|đô thị thuộc tỉnh)|"
                   r"(?:xã|phường|thị trấn|huyện|thị xã|quận|tỉnh) (?:cũ|đã giải thể))\b", re.I)
JARGON = re.compile(r"\b(?:tuple|framework|algorithm|collective|excitation|software|hardware|function|"
                    r"jungle|sepsis|commensalism|invertebrata|vertebrata|reptilia|hypergiant|master|geographic information system|"
                    r"data encryption standard|storage area network|local area network|seismic reflection|hilbert space|"
                    r"hypertext preprocessor|big bang|not unix|compiler|interface|developer|server|client|source code|dataset|machine learning|computer|"
                    r"the|which|with|from|were|this|that|these|such|species|known as|based on)\b", re.I)
ASCII_WORD = re.compile(r"(?<!\w)[a-z]+(?!\w)")
# Lowercase ASCII can be Vietnamese (e.g. "hai con") or a unit. Vietnamese
# syllables have a single vowel nucleus and a limited set of onsets/codas.
SYLLABLE = re.compile(r"(?:ngh|ng|nh|gh|gi|kh|ch|th|tr|ph|qu|[bcdghklmnpqrstvx])?"
                      r"(?:[aeiouy]{1,3})(?:ch|ng|nh|[cmnpt])?$")
UNITS = {"km", "cm", "mm", "nm", "kg", "mg", "ml", "mol", "ms", "kmh", "db", "ha"}
# International names taught in Vietnamese (particles, chemical elements,
# mathematical terms), alongside SI units and one-letter variables.
SCIENCE_WORDS = set("""
    nano milimet hecta radon heli vanadi urani oxit oxy ozon cacbonat electron proton neutron lepton
    seleni protein enzym argon fluor chromi elip carbohydrat scandi ytri lympho radi alkadien hydrocarbon
    calci lipid manti actini cation anion hyperbol logarit curium fluorit carbonat thori ethanol lithi
    rheni vitamin tuabin nucleon niobi astatin iod benzen parabol magnesi amylase cellulose glucose
    virus laser transistor diesel internet gen ion byte bit mol pascal joule kelvin gigapascal
""".split())
ENGLISH_HOMOGRAPHS = {"been", "key", "cut", "tree", "ling", "teen", "hit", "by", "myself", "the"}
DIRTY = re.compile(r"\b(?:như hình|xem bên dưới|xem hình|xem ở dưới|tại đây|hình bên|xem bảng|xem phần)\b|[<>{}\[\]|\\=_#\ufffd]|https?://|www\.|\.{2,}|…|\(\s*[,;)]|[,;:]\s*[.!?]|"
                   r"\s[,;.?!]|\b(?:chú thích|cần dẫn nguồn|bản mẫu|liên kết ngoài|formula_\d+)\b", re.I)
AWKWARD = re.compile(r"\b(?:trường trường|xuất bản định kì xuất bản|tổng tống|thống đống|dựa tên seri|"
                     r"nhóm có tập của nó có|nơi một phần thông tin dừng lại|nhà nhà|nước nước|bang bang|khu khu|là là|đĩa đơn đĩa đơn|phát thành viên|công trinh|hóa hoc|đinh luật|loài loài|là một một|khu vực khu vực|nằm ở đâu của|quốc gia của|diễn cặp|"
                     r"quê hương của (?:ban nhạc|câu lạc bộ)|người chung với)\b", re.I)


def stub_reason(title, lead):
    text = title + "\n" + lead
    if CATALOG.search(text) or (CATALOG_NAME.search(text) and title.casefold() not in MAJOR_SKY):
        return "celestial_stub"
    if TAXON.search(text) and title.casefold() not in FAMILIAR_ORGANISMS:
        return "taxonomic_stub"
    if (ADMIN.search(text) or re.search(r"\b(?:từng|trước (?:đây|kia)|nguyên|vốn) là (?:một )?thành phố\b|"
                                       r"\blà (?:một )?(?:huyện|quận|thị xã)\b|"
                                       r"\blà (?:một )?(?:thành phố|tỉnh)\b[^.!?]{0,95}\b(?:cũ|trước đây|trước kia|đã giải thể)\b", text, re.I)):
        return "administrative_stub"
    return None


# Exact, case-sensitive names present in the pinned ViMQA source. A free
# English clause surrounding one of these names still goes through every check.
PROPER_NAMES = re.compile(r"(?<!\w)(?:The Beatles|The Rolling Stones|The Doors|The Black Eyed Peas|"
                          r"The Sound of Music|The Piano|Cage the Elephant|The Byrds|The White Stripes|"
                          r"The Yardbirds|The Korea Herald|The New Yorker|The Beach Boys|The Times|"
                          r"The Velvet Underground|The Supremes|The Weeknd|The Wall|The Killers|"
                          r"I Want It That Way|I Knew You Were Trouble|The Voice Within|The Red Tour|"
                          r"The Fame Monster|The Hurt Locker|The Black Keys|The Immaculate Collection)(?!\w)")


def english_leak(text):
    text = PROPER_NAMES.sub("Tên", text)
    for gloss in re.findall(r"\(([A-Za-z][A-Za-z -]{1,60})\)", text):
        # Capitalizing an English gloss does not turn it into a proper name.
        if re.search(r"\b[A-Z][a-z]{2,}\b", gloss) and gloss not in {
                "An Giang", "Sa Pa", "Caltech", "Eris", "Pluto", "Josh Radnor",
                "Jason Segel", "Cobie Smulders", "Alyson Hannigan", "Neil Patrick Harris"}:
            return True
    if JARGON.search(text):
        return True
    return any(w in ENGLISH_HOMOGRAPHS or (len(w) > 1 and not SYLLABLE.fullmatch(w)
               and w not in UNITS and w not in SCIENCE_WORDS) for w in ASCII_WORD.findall(text))


def bad_prose(text):
    return (DIRTY.search(text) or AWKWARD.search(text) or english_leak(text)
            or TRANSLATED_OR_AI_NOISE_RE.search(text) or vietnamese_ai_slop_hits(text))


def rich_paragraphs(text):
    if len(text.strip()) < 3500:
        return None
    lead, *rest = text.strip().splitlines()
    # A heading, caption, bullet or bibliography entry cannot fill a prose slot.
    paragraphs = []
    second = None
    for index, line in enumerate([lead, *rest]):
        line = line.strip()
        # Only the first prose paragraph after the lead can supply turn two.
        # Skipping a heading is fine; skipping a dirty narrative paragraph can
        # silently change the referent of the next sentence.
        if index and second is None and len(line.split()) >= 9 and re.search(r"[.!?]", line):
            second = normalize_text(line)
        if (line and line[0].isupper() and line.endswith((".", "!", "?", ".”", '."'))
                and len(line.split()) >= 10 and line not in paragraphs and not bad_prose(line)
                and re.search(r"[à-ỹđ]", line, re.I)):
            paragraphs.append(normalize_text(line))
            if len(paragraphs) == 4:
                return normalize_text(lead.strip()), paragraphs, second
    return None


# Each question asks for a relation that the extracted sentence actually states.
# This also allows a question anchored to a complete sentence after a noisy lead.
FACETS = (
    (r"\b(?:được (?:dùng|sử dụng|ứng dụng) (?:để|trong)|ứng dụng (?:trong|của))\b",
     "Người ta dùng {subject} vào việc gì?", "Nó được dùng vào việc gì?"),
    (r"\b(?:cấu tạo (?:từ|bởi|gồm)|bao gồm|được (?:chia|phân chia) (?:làm|thành)|gồm (?:hai|ba|bốn|năm|có))\b",
     "{title} gồm những phần nào?", "Cụ thể thì gồm những phần nào?"),
    (r"\b(?:bắt nguồn từ|có nguồn gốc (?:từ|ở)|ra đời (?:tại|ở|vào|từ))\b",
     "{title} bắt nguồn từ đâu?", "Nguồn gốc của nó thế nào?"),
    (r"\b(?:được (?:thành lập|xây dựng|khởi công|khánh thành|phát hiện|phát minh)|thành lập vào)\b.{0,100}\b(?:năm|thế k[ỷỉ])\b",
     "Mốc nào gắn với sự ra đời của {subject}?", "Có thể kể rõ hơn về mốc thời gian đó không?"),
    (r"\b(?:nổi tiếng (?:với|về|nhờ)|được biết đến (?:với|nhờ)|nổi bật (?:với|nhờ))\b",
     "{title} được biết đến nhiều nhất nhờ điều gì?", "Điều gì khiến người ta nhớ đến vậy?"),
)
FACETS = [(re.compile(rx, re.I), opening, follow) for rx, opening, follow in FACETS]


def followup(paragraph, first, title, topic):
    if not paragraph or paragraph == first:
        return []
    # Take only the opening complete sentence or sentence pair. Do not splice
    # around a damaged clause or train a dangling anaphor from a later paragraph.
    a = answer_from_lead(paragraph)
    if (not a or not paragraph.startswith(a) or a in first or bad_prose(a)
            or stub_reason(title, a) or re.match(r"^(?:Tuy nhiên|Ngoài ra|Do đó|Vì vậy|Trong đó|Theo đó|Sau đó|Từ đó|Bên cạnh đó|Điều này|Cũng|Nhưng)\b", a)):
        return []
    for rx, _, question in FACETS:
        match = rx.search(a)
        if match:
            if question == "Cụ thể thì gồm những phần nào?":
                if a.startswith("Nguyên nhân") and topic == "medicine":
                    question = "Bệnh này có thể do những nguyên nhân nào?"
                elif "gia đình" in a and re.search(r"anh chị em|anh em|chị em", a):
                    question = "Bạn kể thêm về gia đình được không?"
                elif "giải thưởng" in a or "nhận được nhiều giải" in a:
                    question = "Đã nhận được những giải nào?"
                elif a.startswith(title + " sử dụng nhiều ngành"):
                    question = "Lĩnh vực này kết hợp những ngành nào?"
                elif "các thành phần có thể thực hiện" in a:
                    question = "Các bộ phận bên trong có thể làm gì?"
                elif not (a.casefold().startswith(title.partition(" (")[0].casefold() + " ")
                          and re.search(r"gồm|chia", a)
                          and re.search(r", | và | là ", a[match.end():])):
                    continue
            if question == "Nó được dùng vào việc gì?" and "thuật ngữ" in a:
                question = "Thuật ngữ này được dùng như thế nào?"
            if "mốc thời gian đó" in question:
                question = "Sự kiện đó diễn ra vào thời điểm nào?" if re.search(r"\b(?:thành lập|xây dựng|phát hiện)\b", first) else "Có mốc thời gian nào đáng chú ý?"
            return [{"role": "user", "content": question}, {"role": "assistant", "content": a}]
    person = re.search(r"(?:^|[. ] )(?:ông|bà)\b", a, re.I) or re.match(r"^(?:Ông|Bà|Anh|Chị) ", a)
    if person and re.search(r"\b(?:sinh (?:ra |ngày |năm |tại |trong )|quê (?:ở|tại|quán))", a, re.I):
        question = "Bạn kể thêm về xuất thân được không?"
    elif re.search(r"\b(?:ông|bà) (?:từng|đã|được|tham gia|bắt đầu|giữ|làm|là|viết|sáng tác)", a, re.I):
        question = "Còn về sự nghiệp thì sao?"
    elif re.search(r"\b(?:năm \d{3,4}|thế k[ỷỉ] [IVX]+)\b", a, re.I):
        question = "Có mốc thời gian nào đáng chú ý?"
    elif re.search(r"\b(?:nằm (?:ở|trên|trong)|giáp (?:với|phía)|chảy qua|tọa lạc|toạ lạc)\b", a, re.I):
        question = "Bạn nói rõ hơn về vị trí được không?"
    elif re.search(r"\b(?:đặc điểm|đặc trưng|khác với|phân biệt|có thể nhận biết)\b", a, re.I):
        question = "Có đặc điểm nào giúp mình nhận ra không?"
    elif re.search(r"\bnguyên nhân\b", a, re.I):
        question = "Nguyên nhân của nó là gì?"
    elif ("hiện tượng" in first.casefold()
          and re.search(r"\b(?:do|nhờ|vì) (?:sự|các|những)|\b(?:dẫn đến|khiến cho)\b", a, re.I)):
        question = "Bạn giải thích thêm hiện tượng này được không?"
    elif re.search(r"(?<!rối loạn )\bchức năng\b|\b(?:có vai trò|giúp cho|có tác dụng|cho phép)\b", a, re.I):
        question = "Nó có vai trò gì?"
    elif re.search(r"\b(?:tác phẩm|sáng tác|bài thơ|tiểu thuyết|tập thơ|thi phẩm)\b", a, re.I) and topic in {"vn_literature", "vn_culture"}:
        question = "Bạn nói thêm về phần sáng tác được không?"
    elif re.search(r"\b(?:ghi nhận|trao tặng|giải thưởng|phong tặng|tôn vinh)\b", a, re.I):
        question = "Những đóng góp đó được ghi nhận thế nào?"
    elif topic in {"vn_culture", "vn_history", "vn_literature", "vn_society"} and person:
        question = "Bạn kể tiếp được không?"
    else:
        return []
    return [{"role": "user", "content": question}, {"role": "assistant", "content": a}]
