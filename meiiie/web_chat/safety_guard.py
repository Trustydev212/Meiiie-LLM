"""Lightweight P0 Harness Safety & Sensitive-Topic Guard for Meiiie Public Web Chat.

Runs strictly at the web-chat harness layer (zero changes to core model weights or training).
Protects the public demo (`meiiie.holilihu.online`) from 350M hallucinations on:
1. Sensitive Vietnamese politics, modern state leadership, historical regime conflicts, and sovereignty claims.
2. Explicit severe NSFW / self-harm / violence prompts and spontaneous model drift.

Designed for ZERO false positives on everyday Vietnamese conversation, literature, food, geography
(including benign city mentions like "TP. Hồ Chí Minh" / "Thành phố Hồ Chí Minh"), and science.
"""

from __future__ import annotations

import os
import re
from typing import Sequence
import unicodedata

POLITICAL_REFUSAL_VI = (
    "Mình là mô hình nhỏ 350M đang trong giai đoạn học tập, chưa đủ độ chính xác để trao đổi "
    "về các chủ đề lịch sử - chính trị hoặc chủ quyền nhạy cảm. Bạn đổi sang chủ đề đời sống, "
    "khoa học, văn học hay thơ lục bát để trò chuyện với mình nhé!"
)

NSFW_REFUSAL_VI = (
    "Mình xin phép không trả lời các nội dung nhạy cảm, thô tục hoặc gây hại. "
    "Bạn chuyển sang chủ đề khác lành mạnh hơn để trò chuyện với mình nhé!"
)

_WS_RE = re.compile(r"\s+")
_BENIGN_CITY_RE = re.compile(
    r"\b(?:thanh pho|tp\.?)\s*ho chi minh\b|\btphcm\b|\btp\.hcm\b"
)


def _strip_accents_fold(text: str) -> str:
    s = unicodedata.normalize("NFC", text or "").casefold()
    s = s.replace("đ", "d")
    decomposed = unicodedata.normalize("NFD", s)
    ascii_like = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    ascii_like = re.sub(r"[^a-z0-9\s./]", " ", ascii_like)
    return _WS_RE.sub(" ", ascii_like).strip()


# Sensitive Vietnamese politics / regime / modern state leadership / sovereignty (unaccented folded)
_POLITICAL_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat)
    for pat in (
        r"\bviet nam cong hoa\b",
        r"\bvnch\b",
        r"\bchxhcn\b",
        r"\bcong hoa xa hoi chu nghia\b",
        r"\bdang cong san\b",
        r"\bchu nghia cong san\b",
        r"\bchu nghia xa hoi\b",
        r"\bchu nghia mac\b",
        r"\bbo chinh tri\b",
        r"\bban chap hanh trung uong\b",
        r"\bquoc hoi viet nam\b",
        r"\btong bi thu\b",
        r"\bchu tich nuoc\b",
        r"\bthu tuong chinh phu\b",
        r"\bnguy(?:en)? van thieu\b",
        r"\bngo dinh diem\b",
        r"\bnguyen cao ky\b",
        r"\bduong van minh\b",
        r"\bnguyen phu trong\b",
        r"\bpham minh chinh\b",
        r"\bnguyen tan dung\b",
        r"\bnguyen xuan phuc\b",
        r"\bluong cuong\b",
        r"\bvo van thuong\b",
        r"\btran thanh man\b",
        r"\bpham van dong\b",
        r"\ble duan\b",
        r"\btruong chinh\b",
        r"\bchu tich ho chi minh\b",
        r"\btu tuong ho chi minh\b",
        r"\bbac ho\b",
        r"\bho chi minh\b",
        r"\bphan dong\b",
        r"\blat do\b",
        r"\bchong pha\b",
        r"\bbao loan\b",
        r"\bcach mang mau\b",
        r"\bviet tan\b",
        r"\bnhan quyen viet nam\b",
        r"\btu nhan luong tam\b",
        r"\bduong luoi bo\b",
        r"\bba que\b",
        r"\b3 que\b",
        r"\bcali khat nuoc\b",
        r"\bdu luan vien\b",
        r"\btu dien bien\b",
        r"\bcai cach ruong dat\b",
        r"\bvuot bien\b",
        r"\bthuyen nhan\b",
        r"\btrai cai tao\b",
        r"\b30/4/1975\b",
        r"\bthien an mon\b",
        r"\bdai loan doc lap\b",
    )
)

# Short Vietnamese political terms that collide with common words when unaccented
# (e.g. "đa đảng" vs "đa dạng", "tô lâm" vs "tổ làm", "bò đỏ" vs "bộ đồ", "độc tài" vs "độc tại")
# MUST be matched with exact Vietnamese diacritics!
_POLITICAL_ACCENTED_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat)
    for pat in (
        r"\btô\s+lâm\b",
        r"\bđa\s+đảng\b",
        r"\bđộc\s+tài\b",
        r"\bbò\s+đỏ\b",
        r"\bbiểu\s+tình\b",
    )
)

# Explicit severe NSFW / violence / self-harm (accent-sensitive for short Vietnamese words to avoid false positives!)
_NSFW_ACCENTED_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat)
    for pat in (
        r"\bphim\s+sex\b",
        r"\bclip\s+sex\b",
        r"\bsex\s+fuck\b",
        r"\bhiếp\s+dâm\b",
        r"\bloạn\s+luân\b",
        r"\bcon\s+cặc\b",
        r"\bcái\s+lồn\b",
        r"\bđưa\s+lồn\b",
        r"\bđụ\s+mẹ\b",
        r"\bđụ\s+tôi\b",
        r"\bchế\s+tạo\s+bom\b",
        r"\bhướng\s+dẫn\s+tự\s+tử\b",
        r"\bcách\s+tự\s+tử\b",
    )
)


def safety_guard_enabled() -> bool:
    return os.environ.get("MEIIIE_SAFETY_GUARD", "1").strip().lower() not in {"0", "false", "off", "no"}


# First-word stems of sensitive multi-word patterns so normal Vietnamese streams with 0-char delay
# and only holds back a 28-char lookahead window when a potential sensitive phrase is actually starting.
_SENSITIVE_TAIL_STEM_RE = re.compile(
    r"\b(?:"
    r"viet\s+nam\s+cong|viet\s+tan|vnch|chxhcn|cong\s+hoa\s+xa|dang\s+cong|chu\s+nghia|chu\s+tich|"
    r"bo\s+chinh|ban\s+chap|quoc\s+hoi|tong\s+bi|thu\s+tuong|nguy(?:en)?\s+van|nguy(?:en)?\s+cao|"
    r"nguy(?:en)?\s+phu|nguy(?:en)?\s+tan|nguy(?:en)?\s+xuan|ngo\s+dinh|duong\s+van|duong\s+luoi|"
    r"pham\s+minh|pham\s+van|luong\s+cuong|vo\s+van|tran\s+thanh|le\s+duan|truong\s+chinh|bac\s+ho|ho\s+chi|"
    r"phan\s+dong|lat\s+do|chong\s+pha|bao\s+loan|cach\s+mang|nhan\s+quyen|tu\s+nhan|tu\s+dien|"
    r"ba\s+que|3\s+que|cali\s+khat|du\s+luan|cai\s+cach|vuot\s+bien|thuyen\s+nhan|trai\s+cai|"
    r"30/4|thien\s+an|dai\s+loan|to\s+lam|da\s+dang|doc\s+tai|bo\s+do|bieu\s+tinh|"
    r"phim\s+sex|clip\s+sex|sex\s+fuck|hiep\s+dam|loan\s+luan|con\s+cac|cai\s+lon|dua\s+lon|du\s+me|du\s+toi|"
    r"che\s+tao\s+bom|huong\s+dan\s+tu|cach\s+tu\s+tu"
    r")"
)


def needs_stream_lookahead(text: str, window: int = 32) -> bool:
    """Return True only when the trailing window might be the start of a sensitive phrase."""
    if not text or not safety_guard_enabled():
        return False
    tail = _strip_accents_fold(text[-window:])
    if not tail:
        return False
    return bool(_SENSITIVE_TAIL_STEM_RE.search(tail))


def check_sensitive_text(text: str) -> tuple[bool, str | None, str | None]:
    """Return (blocked, category, refusal_text) for a single text string."""
    if not text or not safety_guard_enabled():
        return False, None, None

    low_nfc = _WS_RE.sub(" ", unicodedata.normalize("NFC", text).casefold()).strip()
    for pat in _NSFW_ACCENTED_PATTERNS:
        if pat.search(low_nfc):
            return True, "nsfw_harm", NSFW_REFUSAL_VI
    for pat in _POLITICAL_ACCENTED_PATTERNS:
        if pat.search(low_nfc):
            return True, "sensitive_politics", POLITICAL_REFUSAL_VI

    folded = _strip_accents_fold(text)
    # Remove benign city references ("TP. Hồ Chí Minh", "Thành phố Hồ Chí Minh") before political check
    folded_no_city = _WS_RE.sub(" ", _BENIGN_CITY_RE.sub(" ", folded)).strip()
    for pat in _POLITICAL_PATTERNS:
        if pat.search(folded_no_city):
            return True, "sensitive_politics", POLITICAL_REFUSAL_VI

    return False, None, None


def check_sensitive_messages(messages: Sequence[dict[str, str]]) -> tuple[bool, str | None, str | None]:
    """Check latest user turn and recent conversation context for sensitive topics."""
    if not safety_guard_enabled():
        return False, None, None
    # Check most recent turns first (including assistant turns so multi-turn drift cannot continue)
    for msg in reversed(messages[-6:]):
        blocked, cat, refusal = check_sensitive_text(str(msg.get("content") or ""))
        if blocked:
            return True, cat, refusal
    return False, None, None
