"""Vietnamese & World Public-Domain Literary Canon + Anti-Translationese Purity Gate.

Implements Neko Core's 2026-12-06 literary strategy:
1. Enforce Vietnam IP Law Art. 27 & 43 (>= 50 full calendar years post-mortem) for Public Domain works.
2. Provide deterministic lints (`audit_vietnamese_literary_purity`) that pass authentic Vietnamese
   classics (Nam Cao, Thach Lam, Vu Trong Phung) while rejecting Chinese convert slang, English
   calque translationese, and AI-slop moralizing prose.
3. Supply the 2-pass "Thuan Viet & Hon Viet" transcreation prompt template for Qwen4-35B-A3B-FP8
   when translating world public-domain masterpieces (Lu Xun, Soseki, Akutagawa, Chekhov, etc.).
"""

from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata


VIETNAM_IP_POST_MORTEM_YEARS = 50
CURRENT_LEGAL_YEAR = 2026


@dataclass(frozen=True)
class LiteraryAuthorSpec:
    name: str
    country: str
    death_year: int
    signature_works: tuple[str, ...]
    craft_focus: str
    source_tier: str  # "native_vi" | "world_pd_transcreate"

    def is_public_domain_vn(self, year: int = CURRENT_LEGAL_YEAR) -> bool:
        """Art. 27 Vietnam IP Law: expires Dec 31 of the 50th year after death year."""
        return (year - self.death_year) > VIETNAM_IP_POST_MORTEM_YEARS


# Verified Public Domain literary canon (all authors > 50 years post-mortem as of 2026)
WORLD_LITERARY_CANON: tuple[LiteraryAuthorSpec, ...] = (
    # --- Vietnam (Native Soul Backbone) ---
    LiteraryAuthorSpec(
        name="Nam Cao",
        country="VN",
        death_year=1951,
        signature_works=("Chí Phèo", "Lão Hạc", "Đời thừa", "Sống mòn", "Trăng sáng"),
        craft_focus="Tâm lý nội tâm lạnh mà đau, mỉa mai tiết chế, chi tiết đời sống cực đắt",
        source_tier="native_vi",
    ),
    LiteraryAuthorSpec(
        name="Thạch Lam",
        country="VN",
        death_year=1942,
        signature_works=("Gió đầu mùa", "Hai đứa trẻ", "Nhà mẹ Lê", "Hà Nội băm sáu phố phường"),
        craft_focus="Cảm giác tinh vi, nhịp văn chậm buồn trong trẻo, không gào thét",
        source_tier="native_vi",
    ),
    LiteraryAuthorSpec(
        name="Vũ Trọng Phụng",
        country="VN",
        death_year=1939,
        signature_works=("Số đỏ", "Giông tố", "Cơm thầy cơm cô", "Kỹ nghệ lấy Tây"),
        craft_focus="Trào phúng sắc lẹm, đối thoại nhanh, nhịp phóng sự hiện thực",
        source_tier="native_vi",
    ),
    LiteraryAuthorSpec(
        name="Ngô Tất Tố",
        country="VN",
        death_year=1954,
        signature_works=("Tắt đèn", "Lều chõng", "Việc làng"),
        craft_focus="Khẩu ngữ nông thôn Bắc Bộ sống động, đối đáp chặt chẽ",
        source_tier="native_vi",
    ),
    LiteraryAuthorSpec(
        name="Hồ Biểu Chánh",
        country="VN",
        death_year=1958,
        signature_works=("Cay đắng mùi đời", "Cha con nghĩa nặng", "Ngọn cỏ gió đùa"),
        craft_focus="Khẩu ngữ Nam Bộ mộc mạc, cốt truyện nhân tình thế thái rõ mạch",
        source_tier="native_vi",
    ),
    LiteraryAuthorSpec(
        name="Khái Hưng",
        country="VN",
        death_year=1947,
        signature_works=("Nửa chừng xuân", "Hồn bướm mơ tiên", "Trống mái"),
        craft_focus="Văn xuôi hiện đại trong sáng, mạch đối thoại tinh tế",
        source_tier="native_vi",
    ),
    LiteraryAuthorSpec(
        name="Nhất Linh",
        country="VN",
        death_year=1963,
        signature_works=("Đoạn tuyệt", "Lạnh lùng", "Đôi bạn"),
        craft_focus="Xung đột tư tưởng mới cũ, kết cấu chương hồi mạch lạc",
        source_tier="native_vi",
    ),
    LiteraryAuthorSpec(
        name="Hoàng Ngọc Phách",
        country="VN",
        death_year=1973,
        signature_works=("Tố Tâm",),
        craft_focus="Tâm tình lãng mạn đầu thế kỷ XX, cấu trúc nhật ký và thư từ",
        source_tier="native_vi",
    ),
    # --- China (Public Domain World Classics -> Thuần Việt & Hồn Việt) ---
    LiteraryAuthorSpec(
        name="Lỗ Tấn (Lu Xun)",
        country="CN",
        death_year=1936,
        signature_works=("AQ chính truyện", "Nhật ký người điên", "Cố hương", "Khổng Ất Kỷ", "Thuốc"),
        craft_focus="Tư duy mỉa mai lạnh lùng, giải phẫu tâm lý xã hội cực gần tinh thần Nam Cao",
        source_tier="world_pd_transcreate",
    ),
    LiteraryAuthorSpec(
        name="Bồ Tùng Linh (Pu Songling)",
        country="CN",
        death_year=1715,
        signature_works=("Liêu Trai chí dị",),
        craft_focus="Kể chuyện ngắn cô đọng, giàu ẩn dụ nhân tình, kết thúc bất ngờ",
        source_tier="world_pd_transcreate",
    ),
    # --- Japan (Public Domain World Classics -> Thuần Việt & Hồn Việt) ---
    LiteraryAuthorSpec(
        name="Natsume Sōseki",
        country="JP",
        death_year=1916,
        signature_works=("Nỗi lòng (Kokoro)", "Cậu ấm (Botchan)", "Tôi là con mèo"),
        craft_focus="Hài hước tự trào duyên ngầm và độc thoại nội tâm cô độc sâu thẳm",
        source_tier="world_pd_transcreate",
    ),
    LiteraryAuthorSpec(
        name="Akutagawa Ryūnosuke",
        country="JP",
        death_year=1927,
        signature_works=("Lã Sinh Môn (Rashōmon)", "Trong rừng trúc", "Sợi tơ nhện", "Cái mũi"),
        craft_focus="Kết cấu đa góc nhìn sắc như dao, triết lý về bản chất con người",
        source_tier="world_pd_transcreate",
    ),
    LiteraryAuthorSpec(
        name="Dazai Osamu",
        country="JP",
        death_year=1948,
        signature_works=("Thất lạc cõi người", "Tà dương", "Chạy đi Melos"),
        craft_focus="Tự thú trần trụi, nhịp văn vỡ vụn đầy ám ảnh, không tô hồng",
        source_tier="world_pd_transcreate",
    ),
    LiteraryAuthorSpec(
        name="Miyazawa Kenji",
        country="JP",
        death_year=1933,
        signature_works=("Chuyến tàu đêm trên dải Ngân Hà", "Nhà hàng nhiều yêu cầu"),
        craft_focus="Trí tưởng tượng trong trẻo, giàu âm thanh và thiên nhiên",
        source_tier="world_pd_transcreate",
    ),
    # --- Russia / France / US (Public Domain Masters -> Thuần Việt & Hồn Việt) ---
    LiteraryAuthorSpec(
        name="Anton Chekhov",
        country="RU",
        death_year=1904,
        signature_works=("Phòng số 6", "Người trong bao", "Con chó nhỏ của quý bà", "Nỗi buồn"),
        craft_focus="Đỉnh cao tiết chế và subtext, không bao giờ giảng đạo lý",
        source_tier="world_pd_transcreate",
    ),
    LiteraryAuthorSpec(
        name="Guy de Maupassant",
        country="FR",
        death_year=1893,
        signature_works=("Chiếc vòng cổ", "Viên mỡ bò", "Hai người bạn"),
        craft_focus="Truyện ngắn gọn ghẽ, cú xoay số phận tàn nhẫn mà tự nhiên",
        source_tier="world_pd_transcreate",
    ),
    LiteraryAuthorSpec(
        name="Fyodor Dostoevsky",
        country="RU",
        death_year=1881,
        signature_works=("Bút ký dưới hầm", "Đêm trắng", "Tội ác và hình phạt"),
        craft_focus="Tranh biện tư tưởng sắc bén và chiều sâu đạo đức nhân sinh",
        source_tier="world_pd_transcreate",
    ),
    LiteraryAuthorSpec(
        name="O. Henry",
        country="US",
        death_year=1910,
        signature_works=("Chiếc lá cuối cùng", "Món quà của các nhà thông thái"),
        craft_focus="Hóm hỉnh ấm áp, chi tiết đời thường dẫn tới cú lật tinh tế",
        source_tier="world_pd_transcreate",
    ),
)


# Deterministic anti-convert (Chinese machine-convert slang) patterns
_CN_CONVERT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("cn_han_dem", re.compile(r"\bhắn\s+đem\b", re.IGNORECASE)),
    ("cn_dot_nhien_gian", re.compile(r"\bđột\s+nhiên\s+gian\b", re.IGNORECASE)),
    ("cn_tai_day_nhat_khac", re.compile(r"\btại\s+đây\s+nhất\s+khắc\b", re.IGNORECASE)),
    ("cn_cuoi_lanh", re.compile(r"\bcười\s+lạnh\s+một\s+tiếng\b", re.IGNORECASE)),
    ("cn_mot_co_khi_tuc", re.compile(r"\bmột\s+cỗ\s+(?:khí\s+tức|sát\s+khí|lực\s+lượng)\b", re.IGNORECASE)),
    ("cn_lien_la", re.compile(r"\bliền\s+là\b", re.IGNORECASE)),
    ("cn_cu_nhien", re.compile(r"\bcư\s+nhiên\b", re.IGNORECASE)),
    ("cn_mot_man_nay", re.compile(r"\bmột\s+màn\s+này\b", re.IGNORECASE)),
    ("cn_loe_len_mot_tia", re.compile(r"\btrong\s+mắt\s+lóe\s+lên\s+một\s+tia\b", re.IGNORECASE)),
    ("cn_khoe_mieng_nhech", re.compile(r"\bkhóe\s+miệng\s+(?:hơi\s+)?nhếch\s+lên\b", re.IGNORECASE)),
    ("cn_khong_khoi_tham", re.compile(r"\bkhông\s+khỏi\s+thầm\s+(?:nghĩ|nhủ|khen)\b", re.IGNORECASE)),
)

# Deterministic English/Western calque translationese patterns
_EN_CALQUE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("en_mot_cach_adverb", re.compile(r"\bmột\s+cách\s+\w+", re.IGNORECASE)),
    ("en_dua_ra_quyet_dinh", re.compile(r"\bđưa\s+ra\s+một\s+quyết\s+định\b", re.IGNORECASE)),
    ("en_co_mot_cai_nhin", re.compile(r"\bcó\s+một\s+cái\s+nhìn\b", re.IGNORECASE)),
    ("en_cam_thay_mot_cam_giac", re.compile(r"\bcảm\s+thấy\s+một\s+cảm\s+giác\b", re.IGNORECASE)),
    ("en_no_la_mot_ma", re.compile(r"\bnó\s+là\s+một\s+\w+\s+mà\b", re.IGNORECASE)),
)

# Deterministic AI-slop / moralizing coda patterns that ruin literary prose
_AI_SLOP_LITERARY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("slop_khong_chi_ma_con", re.compile(r"\bkhông\s+chỉ\s+(?:là\s+)?[^.!?]{2,60}\bmà\s+còn\b", re.IGNORECASE)),
    ("slop_minh_chung", re.compile(r"\bnhư\s+một\s+minh\s+chứng\s+cho\b", re.IGNORECASE)),
    ("slop_rut_ra_bai_hoc", re.compile(r"\b(?:từ\s+đó\s+ta\s+)?rút\s+ra\s+bài\s+học\b", re.IGNORECASE)),
    ("slop_gia_tri_nhan_van", re.compile(r"\bnhững\s+giá\s+trị\s+nhân\s+văn\s+sâu\s+sắc\b", re.IGNORECASE)),
    ("slop_hanh_trinh", re.compile(r"\bcuộc\s+hành\s+trình\s+(?:đầy|khám\s+phá|tìm\s+kiếm)\b", re.IGNORECASE)),
    ("slop_hay_cung_nhau", re.compile(r"\bhãy\s+cùng\s+nhau\b", re.IGNORECASE)),
    ("slop_dieu_nay_cho_thay", re.compile(r"\bđiều\s+này\s+cho\s+thấy\b", re.IGNORECASE)),
    ("slop_emdash", re.compile(r"\u2014")),
)


@dataclass(frozen=True)
class LiteraryPurityReport:
    passed: bool
    score: float  # 0.0 .. 1.0
    cn_convert_hits: tuple[str, ...]
    en_calque_hits: tuple[str, ...]
    ai_slop_hits: tuple[str, ...]
    sentence_count: int
    char_count: int
    reasons: tuple[str, ...]


def audit_vietnamese_literary_purity(text: str) -> LiteraryPurityReport:
    """Audit a Vietnamese prose passage for convert slang, translationese, and AI slop."""
    clean = unicodedata.normalize("NFC", text or "").strip()
    if len(clean) < 40:
        return LiteraryPurityReport(
            passed=False,
            score=0.0,
            cn_convert_hits=(),
            en_calque_hits=(),
            ai_slop_hits=(),
            sentence_count=0,
            char_count=len(clean),
            reasons=("too_short",),
        )

    cn_hits = tuple(tag for tag, pat in _CN_CONVERT_PATTERNS if pat.search(clean))
    en_hits_raw = [(tag, len(pat.findall(clean))) for tag, pat in _EN_CALQUE_PATTERNS]
    en_hits: list[str] = []
    for tag, count in en_hits_raw:
        # Allow a single natural "một cách" in long prose, flag >= 2 or any direct calque
        if tag == "en_mot_cach_adverb":
            if count >= 2:
                en_hits.append(f"{tag}x{count}")
        elif count >= 1:
            en_hits.append(tag)

    slop_hits = tuple(tag for tag, pat in _AI_SLOP_LITERARY_PATTERNS if pat.search(clean))
    sentences = [s.strip() for s in re.split(r"[.!?…]+", clean) if s.strip()]

    penalty = 0.0
    reasons: list[str] = []
    if cn_hits:
        penalty += 0.35 * len(cn_hits)
        reasons.append("chinese_convert_slang")
    if en_hits:
        penalty += 0.25 * len(en_hits)
        reasons.append("english_translationese")
    if slop_hits:
        penalty += 0.30 * len(slop_hits)
        reasons.append("ai_slop_flattening")

    # Reject Unicode replacement char / CJK-Kana-Cyrillic script leakage / Gutenberg _italic_ markup
    if "\ufffd" in clean:
        penalty += 0.50
        reasons.append("utf8_corruption")
    has_foreign_script = bool(re.search(r"[\u4e00-\u9fff\u3400-\u4dbf\u3040-\u30ff\u0400-\u04ff]", clean))
    if has_foreign_script:
        penalty += 0.60
        reasons.append("foreign_script_leak")
    has_gutenberg_markup = bool(re.search(r"_[A-Za-zÀ-ỹĐđ]{2,}_", clean))
    if has_gutenberg_markup:
        penalty += 0.25
        reasons.append("gutenberg_underscore_markup")

    score = max(0.0, round(1.0 - penalty, 4))
    passed = (
        len(cn_hits) == 0
        and len(en_hits) == 0
        and len(slop_hits) == 0
        and ("\ufffd" not in clean)
        and (not has_foreign_script)
        and (not has_gutenberg_markup)
    )
    return LiteraryPurityReport(
        passed=passed,
        score=score,
        cn_convert_hits=cn_hits,
        en_calque_hits=tuple(en_hits),
        ai_slop_hits=slop_hits,
        sentence_count=len(sentences),
        char_count=len(clean),
        reasons=tuple(reasons),
    )


def build_transcreation_system_prompt(source_lang: str, author_name: str) -> str:
    """Return the 2-pass 'Thuần Việt & Hồn Việt' prompt for Qwen4-35B-A3B-FP8."""
    return (
        f"Bạn là dịch giả văn học Việt Nam bậc thầy đang chuyển ngữ tác phẩm kinh điển "
        f"({source_lang}) của {author_name} sang tiếng Việt thuần chất và giàu hồn Việt.\n"
        "Yêu cầu bắt buộc:\n"
        "1. Trung thành tuyệt đối với chi tiết, tâm lý và sự tiết chế của nguyên tác; "
        "không thêm lời bình, không giảng đạo lý, không viết kết bài nhân văn.\n"
        "2. Dùng khẩu ngữ, từ láy, nhịp ngắt câu và xưng hô tự nhiên như văn xuôi Việt Nam "
        "trước 1945 hoặc văn chương đương đại tinh tế (gần mạch Thạch Lam, Nam Cao).\n"
        "3. Cấm tuyệt đối văn dịch convert Hán-Việt ('hắn đem', 'liền là', 'cư nhiên', "
        "'cười lạnh một tiếng'), cấm cấu trúc dịch Tây ('một cách + tính từ' lặp lại, "
        "'đưa ra một quyết định', lạm dụng bị động 'được/bị'), cấm khuôn AI ('không chỉ... mà còn...', "
        "gạch ngang dài '—').\n"
        "4. Chỉ xuất bản văn tiếng Việt hoàn chỉnh, không giải thích."
    )
