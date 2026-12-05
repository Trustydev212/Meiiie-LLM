"""Locate intact prose paragraphs in the unused pretraining shards."""
import re
from hashlib import sha256

import pyarrow.parquet as pq

from meiiie.data_clean import CN_WEBNOVEL_RE, clean_document
from meiiie.pack_midtrain import MENU_NOISE_RE, clean_shard_title, stable_bucket


NOISE = re.compile(
    r"https?://|www\.|\S+@\S+|\.(?:vn|com|net)\b|\|\s*phụ nữ|"
    r"giờ ra sao|tỷ đồng|ubnd|công an|bắt giữ|tai nạn|bóng đá|giá vàng|"
    r"chương\s+\d|truyện tranh|truyện dịch|huyết mạch|lão gia|thiếu gia|tiểu thư|"
    r"vương gia|công tử|nô tỳ|đại nhân|hắc y|đại ca|lão tử|converter|edit(?:or)?\s*:|"
    r"đọc tiếp|sản phẩm|đăng nhập|đăng ký|giỏ hàng|tin tức|xem thêm|tư vấn|"
    r"phóng viên|truyền thông|thủ tướng|hội nghị|đại biểu|lượt xem", re.I)
# A matching detail gives the question one verifiable answer.
DETAILS = (
    ("âm thanh", r"tiếng (?:chim|gà|ve|dế|sóng|suối|mưa|gió|võng|guốc|chổi|chân|hát|ru|cười|khóc|thở|trống|chuông|gọi|reo|lá|nước)"),
    ("mùi hương", r"mùi (?:thơm|đất|rơm|khói|hoa|cỏ|bùn|hương|mồ hôi|nồng)|hương (?:bưởi|cau|lúa|thơm|hoa)|thoang thoảng"),
    ("ánh sáng", r"ánh (?:nắng|trăng|đèn|lửa)|tia nắng|vệt nắng|nắng (?:chiều|sớm|vàng)|lấp lánh|le lói"),
    ("màu sắc", r"xanh (?:biếc|ngắt|rì|thẳm|mướt|rờn)|đỏ (?:rực|thắm|ối|au)|trắng (?:xóa|muốt|ngần)|vàng (?:ươm|óng|ruộm)"),
    ("kỷ niệm", r"tôi (?:còn nhớ|vẫn nhớ|nhớ mãi|chợt nhớ)|ngày ấy|ngày còn nhỏ|hồi nhỏ|thuở (?:ấy|nhỏ)"),
)
DETAILS = [(name, re.compile(r"\b(?:" + pat + r")\b", re.I)) for name, pat in DETAILS]
DOMAINS = {"Books_and_Literature", "People_and_Society", "Arts_and_Entertainment",
           "Hobbies_and_Leisure", "Travel_and_Transportation", "Jobs_and_Education"}
BAD_LINE = re.compile(r'[\d|@/<>{}\[\]“”"…:*_=]|\.\.\.|[\u3400-\u9fff]|\b(?:bài viết|nhân vật|tác giả|độc giả|bài thơ|tác phẩm|chúng ta|du khách|các bạn|được biết|bạn đọc|bộ phim|ca sĩ|đạo diễn|người dùng|học sinh|hãy|phân tích|có thể thấy|chiếc xe hơi)\b', re.I)


LITERARY_SOURCE = re.compile(r"\b(?:truyện ngắn|tản văn|tùy bút|tuỳ bút|bút ký|hồi ký|hồi ức|văn nghệ quân đội|văn chương|văn học nghệ thuật|trang văn học|ký sự|tạp bút|tạp ghi|tản mạn|truyện dài|gió đầu mùa|hai đứa trẻ|thạch lam|nam cao|nguyễn ngọc tư|nguyễn nhật ánh|tô hoài|sơn nam|bình nguyên lộc)\b", re.I)
BAD_SOURCE = re.compile(r"soạn bài|văn mẫu|phân tích|cảm nhận|giáo án|đề thi|trắc nghiệm|tóm tắt|ngữ văn|top \d|wattpad|đam mỹ|review|hướng dẫn|mua sách|lớp \d|trắc nghiệm|du lịch|tuyển tập đề|soạn văn|đề bài|dàn ý", re.I)


def iter_candidates(shard, limit, offsets=None):
    offset = 0
    for batch in pq.ParquetFile(shard).iter_batches(batch_size=2048, columns=["domain", "text"]):
        end = min(limit, offset + len(batch))
        positions = range(offset, end) if offsets is None else sorted(n for n in offsets if offset <= n < end)
        for row in positions:
            domain = batch.column(0)[row - offset].as_py()
            raw = batch.column(1)[row - offset].as_py()
            if domain not in DOMAINS or not raw or not LITERARY_SOURCE.search(raw.split("\n", 1)[0][:220]) or BAD_SOURCE.search(raw[:350]):
                continue
            if NOISE.search(raw) or MENU_NOISE_RE.search(raw) or CN_WEBNOVEL_RE.search(raw) or clean_shard_title(raw) is None:
                continue
            doc = clean_document(raw, domain, drop_cn_webnovel=True)
            if not doc.kept or doc.split == "eval" or stable_bucket(doc.doc_hash) < 25:
                continue
            title = raw.strip().splitlines()[0]
            for n, line in enumerate(doc.text.splitlines()):
                if not 250 <= len(line) <= 700 or not line[0].isupper() or not line.endswith(".") or BAD_LINE.search(line):
                    continue
                ss = re.split(r"(?<=[.!?])\s+", line)
                if not 2 <= len(ss) <= 5 or any(not s[0].isupper() or len(s.split()) < 4 for s in ss):
                    continue
                detail = answer = None
                for label, pattern in DETAILS:
                    matches = [s for s in ss if pattern.search(s)]
                    if len(matches) == 1:
                        detail, answer = label, matches[0]
                        break
                yield dict(shard=shard.name, row=row, paragraph=n, domain=domain,
                           doc_key=doc.doc_hash, title=title, passage=line, detail=detail,
                           answer=answer, passage_sha256=sha256(line.encode()).hexdigest())

        offset += len(batch)
        if offset >= limit:
            break
