"""SQLite persistence, tiered SaaS plan quotas, rate limiting, and feedback ledger for Meiiie Web Chat."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
import threading
import time
import uuid

VN_TZ = timezone(timedelta(hours=7))


@dataclass(frozen=True)
class PlanSpec:
    id: str
    name: str
    badge: str
    price_label: str
    tagline: str
    daily_token_limit: int      # 0 = unlimited
    daily_message_limit: int    # 0 = unlimited
    rpm_limit: int              # requests per minute
    max_output_tokens: int
    allowed_tiers: tuple[str, ...]
    features: tuple[str, ...]


PLANS: dict[str, PlanSpec] = {
    "free": PlanSpec(
        id="free",
        name="Miễn phí",
        badge="Free",
        price_label="0đ / tháng",
        tagline="Trải nghiệm trò chuyện, làm thơ lục bát và viết lách tiếng Việt hằng ngày.",
        daily_token_limit=15_000,
        daily_message_limit=30,
        rpm_limit=12,
        max_output_tokens=224,
        allowed_tiers=("free",),
        features=(
            "15.000 token tiếng Việt mỗi ngày (làm mới lúc 00:00 giờ VN)",
            "Tối đa 30 lượt hỏi đáp mỗi ngày",
            "Dùng không giới hạn các mẫu Meiiie miễn phí (160M, 160M Gọn, 60M Nhanh)",
            "Lưu lịch sử hội thoại, ghim, tìm kiếm và xuất bản ghi",
        ),
    ),
    "plus": PlanSpec(
        id="plus",
        name="Cộng tác",
        badge="Plus",
        price_label="99.000đ / tháng (mô phỏng)",
        tagline="Hạn mức cao gấp 8 lần cho viết văn dài, tra cứu và trải nghiệm sớm thế hệ mới.",
        daily_token_limit=120_000,
        daily_message_limit=250,
        rpm_limit=30,
        max_output_tokens=384,
        allowed_tiers=("free", "plus"),
        features=(
            "120.000 token tiếng Việt mỗi ngày",
            "Tối đa 250 lượt hỏi đáp mỗi ngày, câu trả lời dài hơn",
            "Ưu tiên mở khóa sớm Meiiie 160M v2.5 và Meiiie 350M v3",
            "Bật tra cứu dữ kiện Việt Nam 2026 kèm nguồn đối chiếu",
        ),
    ),
    "local": PlanSpec(
        id="local",
        name="Cục bộ",
        badge="Local",
        price_label="Chạy trên máy bạn",
        tagline="Không giới hạn hạn mức ngày, dành cho chủ máy chạy trực tiếp checkpoint nội bộ.",
        daily_token_limit=0,
        daily_message_limit=0,
        rpm_limit=60,
        max_output_tokens=512,
        allowed_tiers=("free", "plus", "local"),
        features=(
            "Không giới hạn số token và số lượt nhắn mỗi ngày",
            "Truy cập toàn bộ checkpoint cục bộ đang có trên máy",
            "100% riêng tư, dữ liệu hội thoại lưu ngay trong SQLite nội bộ",
            "Tự động ghi phiếu đánh giá phục vụ huấn luyện cải thiện Meiiie",
        ),
    ),
}


def now_iso() -> str:
    return datetime.now(VN_TZ).isoformat(timespec="seconds")


def today_vn() -> str:
    return datetime.now(VN_TZ).strftime("%Y-%m-%d")


def next_reset_iso() -> str:
    now = datetime.now(VN_TZ)
    tomorrow = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return tomorrow.isoformat(timespec="seconds")


def plan_to_dict(plan: PlanSpec) -> dict:
    d = asdict(plan)
    d["allowed_tiers"] = list(plan.allowed_tiers)
    d["features"] = list(plan.features)
    return d


def make_auto_title(text: str, max_len: int = 54) -> str:
    cleaned = " ".join((text or "").strip().split())
    if not cleaned:
        return "Cuộc trò chuyện mới"
    if len(cleaned) <= max_len:
        return cleaned
    cut = cleaned[:max_len].rsplit(" ", 1)[0].strip()
    return (cut or cleaned[:max_len]).rstrip(".,;:!?") + "…"


class SlidingWindowRateLimiter:
    """Simple per-user requests-per-minute sliding window limiter."""

    def __init__(self, window_seconds: float = 60.0) -> None:
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check_and_record(self, user_id: str, limit: int) -> tuple[bool, int]:
        if limit <= 0:
            return True, 0
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            q = self._hits.setdefault(user_id, deque())
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= limit:
                retry_after = max(1, int(self.window_seconds - (now - q[0])) + 1)
                return False, retry_after
            q.append(now)
            return True, 0


class ChatStore:
    """Thread-safe SQLite store for users, conversations, messages, daily token usage, and human votes."""

    DEFAULT_USER_ID = "default"

    def __init__(
        self,
        db_path: Path,
        votes_jsonl_path: Path | None = None,
        default_plan: str = "free",
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.votes_jsonl_path = Path(votes_jsonl_path) if votes_jsonl_path else None
        self.default_plan = default_plan if default_plan in PLANS else "free"
        self._lock = threading.RLock()
        self.rate_limiter = SlidingWindowRateLimiter(window_seconds=60.0)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    email TEXT NOT NULL DEFAULT '',
                    plan_id TEXT NOT NULL DEFAULT 'free',
                    theme TEXT NOT NULL DEFAULT 'light',
                    preferred_model_id TEXT NOT NULL DEFAULT '',
                    preferred_mode TEXT NOT NULL DEFAULT 'chat',
                    fact_bank_enabled INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    title TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    mode TEXT NOT NULL DEFAULT 'chat',
                    pinned INTEGER NOT NULL DEFAULT 0,
                    archived INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_conv_user_updated
                    ON conversations(user_id, pinned DESC, updated_at DESC);

                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    model_id TEXT NOT NULL DEFAULT '',
                    mode TEXT NOT NULL DEFAULT 'chat',
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    latency_ms INTEGER NOT NULL DEFAULT 0,
                    tokens_per_sec REAL NOT NULL DEFAULT 0.0,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_msg_conv_created
                    ON messages(conversation_id, created_at ASC);

                CREATE TABLE IF NOT EXISTS usage_daily (
                    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    day_vn TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    messages_count INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (user_id, day_vn)
                );

                CREATE TABLE IF NOT EXISTS feedback (
                    id TEXT PRIMARY KEY,
                    message_id TEXT NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
                    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    rating TEXT NOT NULL CHECK(rating IN ('up', 'down')),
                    note TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    UNIQUE(message_id, user_id)
                );
                """
            )
            now = now_iso()
            conn.execute(
                """
                INSERT OR IGNORE INTO users (
                    id, display_name, email, plan_id, theme, preferred_model_id,
                    preferred_mode, fact_bank_enabled, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    self.DEFAULT_USER_ID,
                    "Bạn đọc",
                    "local@meiiie.vn",
                    self.default_plan,
                    "light",
                    "",
                    "chat",
                    1,
                    now,
                    now,
                ),
            )

    # ── User & Plan ───────────────────────────────────────────────────────
    def get_user(self, user_id: str = DEFAULT_USER_ID) -> dict:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
            if row is None:
                raise KeyError(f"Unknown user: {user_id}")
            d = dict(row)
            d["fact_bank_enabled"] = bool(d["fact_bank_enabled"])
            if d["plan_id"] not in PLANS:
                d["plan_id"] = "free"
            return d

    def update_user(
        self,
        user_id: str = DEFAULT_USER_ID,
        *,
        display_name: str | None = None,
        theme: str | None = None,
        preferred_model_id: str | None = None,
        preferred_mode: str | None = None,
        fact_bank_enabled: bool | None = None,
    ) -> dict:
        updates: list[str] = []
        values: list[object] = []
        if display_name is not None:
            cleaned = " ".join(display_name.strip().split())[:48]
            if cleaned:
                updates.append("display_name = ?")
                values.append(cleaned)
        if theme in {"light", "dark"}:
            updates.append("theme = ?")
            values.append(theme)
        if preferred_model_id is not None:
            updates.append("preferred_model_id = ?")
            values.append(preferred_model_id.strip()[:64])
        if preferred_mode in {"chat", "poem", "essay", "continue"}:
            updates.append("preferred_mode = ?")
            values.append(preferred_mode)
        if fact_bank_enabled is not None:
            updates.append("fact_bank_enabled = ?")
            values.append(1 if fact_bank_enabled else 0)
        if updates:
            updates.append("updated_at = ?")
            values.append(now_iso())
            values.append(user_id)
            with self._lock, self._connect() as conn:
                conn.execute(f"UPDATE users SET {', '.join(updates)} WHERE id = ?", values)
        return self.get_user(user_id)

    def set_plan(self, plan_id: str, user_id: str = DEFAULT_USER_ID) -> dict:
        if plan_id not in PLANS:
            raise ValueError(f"Gói không hợp lệ: {plan_id}")
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE users SET plan_id = ?, updated_at = ? WHERE id = ?",
                (plan_id, now_iso(), user_id),
            )
        return self.get_user(user_id)

    # ── Daily Token Quota & Usage Metering ────────────────────────────────
    def get_usage_snapshot(self, user_id: str = DEFAULT_USER_ID, day: str | None = None) -> dict:
        user = self.get_user(user_id)
        plan = PLANS[user["plan_id"]]
        day_vn = day or today_vn()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT prompt_tokens, completion_tokens, messages_count FROM usage_daily WHERE user_id = ? AND day_vn = ?",
                (user_id, day_vn),
            ).fetchone()
            totals = conn.execute(
                "SELECT COALESCE(SUM(prompt_tokens + completion_tokens), 0) AS all_tokens, "
                "COALESCE(SUM(messages_count), 0) AS all_messages FROM usage_daily WHERE user_id = ?",
                (user_id,),
            ).fetchone()
        prompt_toks = int(row["prompt_tokens"]) if row else 0
        comp_toks = int(row["completion_tokens"]) if row else 0
        used_toks = prompt_toks + comp_toks
        used_msgs = int(row["messages_count"]) if row else 0
        tok_limit = plan.daily_token_limit
        msg_limit = plan.daily_message_limit
        unlimited = tok_limit <= 0 and msg_limit <= 0
        remaining_toks = None if tok_limit <= 0 else max(0, tok_limit - used_toks)
        remaining_msgs = None if msg_limit <= 0 else max(0, msg_limit - used_msgs)
        pct_tokens = 0.0 if tok_limit <= 0 else min(100.0, round((used_toks / tok_limit) * 100.0, 1))
        return {
            "day_vn": day_vn,
            "resets_at": next_reset_iso(),
            "plan": plan_to_dict(plan),
            "unlimited": unlimited,
            "prompt_tokens_today": prompt_toks,
            "completion_tokens_today": comp_toks,
            "tokens_used_today": used_toks,
            "tokens_limit_today": tok_limit,
            "tokens_remaining_today": remaining_toks,
            "tokens_percent": pct_tokens,
            "messages_used_today": used_msgs,
            "messages_limit_today": msg_limit,
            "messages_remaining_today": remaining_msgs,
            "lifetime_tokens": int(totals["all_tokens"]) if totals else 0,
            "lifetime_messages": int(totals["all_messages"]) if totals else 0,
        }

    def check_quota_for_request(
        self,
        *,
        user_id: str = DEFAULT_USER_ID,
        model_tier: str = "free",
        estimated_prompt_tokens: int = 0,
    ) -> tuple[bool, str | None, int]:
        user = self.get_user(user_id)
        plan = PLANS[user["plan_id"]]
        if model_tier not in plan.allowed_tiers:
            return (
                False,
                f"Mẫu này thuộc nhóm {model_tier.upper()}. Hãy chuyển sang gói Cộng tác hoặc Cục bộ trong mục Gói & Hạn mức để sử dụng.",
                403,
            )
        allowed_rpm, retry_after = self.rate_limiter.check_and_record(user_id, plan.rpm_limit)
        if not allowed_rpm:
            return (
                False,
                f"Bạn gửi hơi nhanh (giới hạn {plan.rpm_limit} lượt/phút). Vui lòng đợi khoảng {retry_after} giây rồi thử lại.",
                429,
            )
        snap = self.get_usage_snapshot(user_id)
        if plan.daily_message_limit > 0 and snap["messages_used_today"] >= plan.daily_message_limit:
            return (
                False,
                f"Bạn đã dùng hết {plan.daily_message_limit} lượt nhắn hôm nay của gói {plan.name}. Bạn có thể đợi 00:00 làm mới hoặc đổi sang gói Cục bộ (không giới hạn).",
                429,
            )
        if plan.daily_token_limit > 0 and (snap["tokens_used_today"] + max(0, estimated_prompt_tokens)) > plan.daily_token_limit:
            rem = snap["tokens_remaining_today"] or 0
            return (
                False,
                f"Hạn mức hôm nay của gói {plan.name} chỉ còn {rem:,} token (không đủ cho lượt này). Hãy đổi gói trong mục Gói & Hạn mức hoặc thử tin ngắn hơn.",
                429,
            )
        return True, None, 200

    def record_usage(
        self,
        *,
        prompt_tokens: int,
        completion_tokens: int,
        messages_delta: int = 1,
        user_id: str = DEFAULT_USER_ID,
        day: str | None = None,
    ) -> dict:
        day_vn = day or today_vn()
        now = now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO usage_daily (user_id, day_vn, prompt_tokens, completion_tokens, messages_count, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id, day_vn) DO UPDATE SET
                    prompt_tokens = prompt_tokens + excluded.prompt_tokens,
                    completion_tokens = completion_tokens + excluded.completion_tokens,
                    messages_count = messages_count + excluded.messages_count,
                    updated_at = excluded.updated_at
                """,
                (user_id, day_vn, max(0, prompt_tokens), max(0, completion_tokens), max(0, messages_delta), now),
            )
        return self.get_usage_snapshot(user_id, day=day_vn)

    # ── Conversations CRUD ────────────────────────────────────────────────
    def create_conversation(
        self,
        *,
        model_id: str,
        mode: str = "chat",
        title: str = "Cuộc trò chuyện mới",
        user_id: str = DEFAULT_USER_ID,
    ) -> dict:
        conv_id = uuid.uuid4().hex[:16]
        now = now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO conversations (id, user_id, title, model_id, mode, pinned, archived, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, 0, 0, ?, ?)
                """,
                (conv_id, user_id, title.strip() or "Cuộc trò chuyện mới", model_id, mode, now, now),
            )
        return self.get_conversation(conv_id, include_messages=False)

    def list_conversations(
        self,
        *,
        user_id: str = DEFAULT_USER_ID,
        query: str = "",
        limit: int = 100,
    ) -> list[dict]:
        q = query.strip()
        with self._lock, self._connect() as conn:
            if q:
                like = f"%{q}%"
                rows = conn.execute(
                    """
                    SELECT DISTINCT c.*, (
                        SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id
                    ) AS message_count
                    FROM conversations c
                    LEFT JOIN messages m ON m.conversation_id = c.id
                    WHERE c.user_id = ? AND c.archived = 0
                      AND (c.title LIKE ? OR m.content LIKE ?)
                    ORDER BY c.pinned DESC, c.updated_at DESC
                    LIMIT ?
                    """,
                    (user_id, like, like, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT c.*, (
                        SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id
                    ) AS message_count
                    FROM conversations c
                    WHERE c.user_id = ? AND c.archived = 0
                    ORDER BY c.pinned DESC, c.updated_at DESC
                    LIMIT ?
                    """,
                    (user_id, limit),
                ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["pinned"] = bool(d["pinned"])
            d["archived"] = bool(d["archived"])
            out.append(d)
        return out

    def get_conversation(self, conv_id: str, *, include_messages: bool = True) -> dict | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM conversations WHERE id = ?", (conv_id,)).fetchone()
            if row is None:
                return None
            conv = dict(row)
            conv["pinned"] = bool(conv["pinned"])
            conv["archived"] = bool(conv["archived"])
            if include_messages:
                msg_rows = conn.execute(
                    """
                    SELECT m.*, f.rating AS feedback_rating, f.note AS feedback_note
                    FROM messages m
                    LEFT JOIN feedback f ON f.message_id = m.id AND f.user_id = ?
                    WHERE m.conversation_id = ?
                    ORDER BY m.created_at ASC, m.rowid ASC
                    """,
                    (conv["user_id"], conv_id),
                ).fetchall()
                msgs = []
                for mr in msg_rows:
                    md = dict(mr)
                    try:
                        md["metadata"] = json.loads(md.pop("metadata_json") or "{}")
                    except json.JSONDecodeError:
                        md["metadata"] = {}
                    msgs.append(md)
                conv["messages"] = msgs
            return conv

    def update_conversation(
        self,
        conv_id: str,
        *,
        title: str | None = None,
        pinned: bool | None = None,
        model_id: str | None = None,
        mode: str | None = None,
    ) -> dict | None:
        updates: list[str] = []
        values: list[object] = []
        if title is not None:
            cleaned = " ".join(title.strip().split())[:100]
            if cleaned:
                updates.append("title = ?")
                values.append(cleaned)
        if pinned is not None:
            updates.append("pinned = ?")
            values.append(1 if pinned else 0)
        if model_id is not None:
            updates.append("model_id = ?")
            values.append(model_id)
        if mode is not None:
            updates.append("mode = ?")
            values.append(mode)
        if updates:
            updates.append("updated_at = ?")
            values.append(now_iso())
            values.append(conv_id)
            with self._lock, self._connect() as conn:
                conn.execute(f"UPDATE conversations SET {', '.join(updates)} WHERE id = ?", values)
        return self.get_conversation(conv_id, include_messages=False)

    def delete_conversation(self, conv_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))
            return cur.rowcount > 0

    # ── Messages CRUD ─────────────────────────────────────────────────────
    def add_message(
        self,
        *,
        conversation_id: str,
        role: str,
        content: str,
        model_id: str = "",
        mode: str = "chat",
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        latency_ms: int = 0,
        tokens_per_sec: float = 0.0,
        metadata: dict | None = None,
    ) -> dict:
        msg_id = uuid.uuid4().hex[:16]
        now = now_iso()
        meta_json = json.dumps(metadata or {}, ensure_ascii=False)
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO messages (
                    id, conversation_id, role, content, model_id, mode,
                    prompt_tokens, completion_tokens, latency_ms, tokens_per_sec,
                    metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    msg_id,
                    conversation_id,
                    role,
                    content,
                    model_id,
                    mode,
                    int(prompt_tokens),
                    int(completion_tokens),
                    int(latency_ms),
                    float(tokens_per_sec),
                    meta_json,
                    now,
                ),
            )
            conn.execute(
                "UPDATE conversations SET updated_at = ?, model_id = COALESCE(NULLIF(?, ''), model_id), mode = ? WHERE id = ?",
                (now, model_id, mode, conversation_id),
            )
        return {
            "id": msg_id,
            "conversation_id": conversation_id,
            "role": role,
            "content": content,
            "model_id": model_id,
            "mode": mode,
            "prompt_tokens": int(prompt_tokens),
            "completion_tokens": int(completion_tokens),
            "latency_ms": int(latency_ms),
            "tokens_per_sec": float(tokens_per_sec),
            "metadata": metadata or {},
            "feedback_rating": None,
            "feedback_note": None,
            "created_at": now,
        }

    def truncate_from_message(self, conversation_id: str, message_id: str, *, inclusive: bool = True) -> int:
        """Delete messages from `message_id` onward (for Edit & Resend or Regenerate)."""
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT rowid FROM messages WHERE id = ? AND conversation_id = ?",
                (message_id, conversation_id),
            ).fetchone()
            if row is None:
                return 0
            op = ">=" if inclusive else ">"
            cur = conn.execute(
                f"DELETE FROM messages WHERE conversation_id = ? AND rowid {op} ?",
                (conversation_id, int(row["rowid"])),
            )
            conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now_iso(), conversation_id))
            return cur.rowcount

    # ── Human Feedback (SQLite + SimPO-ready JSONL) ───────────────────────
    def save_feedback(
        self,
        *,
        message_id: str,
        rating: str,
        note: str = "",
        user_id: str = DEFAULT_USER_ID,
    ) -> dict:
        if rating not in {"up", "down"}:
            raise ValueError("Đánh giá phải là 'up' hoặc 'down'")
        now = now_iso()
        with self._lock, self._connect() as conn:
            msg = conn.execute("SELECT rowid, * FROM messages WHERE id = ?", (message_id,)).fetchone()
            if msg is None:
                raise KeyError("Không tìm thấy tin nhắn")
            conv_id = msg["conversation_id"]
            fb_id = uuid.uuid4().hex[:16]
            conn.execute(
                """
                INSERT INTO feedback (id, message_id, conversation_id, user_id, rating, note, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(message_id, user_id) DO UPDATE SET
                    rating = excluded.rating,
                    note = excluded.note,
                    created_at = excluded.created_at
                """,
                (fb_id, message_id, conv_id, user_id, rating, note.strip()[:400], now),
            )
            prev_user = conn.execute(
                """
                SELECT content FROM messages
                WHERE conversation_id = ? AND role = 'user' AND rowid < ?
                ORDER BY rowid DESC LIMIT 1
                """,
                (conv_id, msg["rowid"]),
            ).fetchone()
        record = {
            "timestamp": now,
            "source": "meiiie_web_chat",
            "conversation_id": conv_id,
            "message_id": message_id,
            "model_id": msg["model_id"],
            "mode": msg["mode"],
            "rating": rating,
            "note": note.strip()[:400],
            "prompt": prev_user["content"] if prev_user else "",
            "response": msg["content"],
        }
        if self.votes_jsonl_path is not None:
            self.votes_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            with self._lock:
                with self.votes_jsonl_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return {"ok": True, "message_id": message_id, "rating": rating, "note": record["note"]}

    # ── Export Helpers ────────────────────────────────────────────────────
    def export_markdown(self, conv_id: str) -> str | None:
        conv = self.get_conversation(conv_id, include_messages=True)
        if conv is None:
            return None
        lines = [
            f"# {conv['title']}",
            "",
            f"- Mô hình: `{conv['model_id']}`",
            f"- Chế độ: `{conv['mode']}`",
            f"- Cập nhật: {conv['updated_at']}",
            "",
            "---",
            "",
        ]
        for msg in conv.get("messages", []):
            speaker = "Bạn" if msg["role"] == "user" else "Meiiie"
            lines.append(f"### {speaker}")
            lines.append("")
            lines.append(msg["content"])
            lines.append("")
        return "\n".join(lines).strip() + "\n"
