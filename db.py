"""Layer 3: SQLite storage (aiosqlite, raw SQL).

DB path: DB_PATH env var (from .env or the shell), default ./opportunity_bot.db.
It is read on every connection, so tests can point it at a temp file.
List fields are stored as JSON arrays in TEXT columns; dates as ISO 'YYYY-MM-DD' text.
"""
import json
import re
import os
from contextlib import asynccontextmanager
from datetime import date, timedelta

import aiosqlite

import config  # noqa: F401  -- importing it loads .env into os.environ
from models import MatchResult, OpportunityData, UserProfile

DEFAULT_DB_PATH = "./opportunity_bot.db"
JSON_COLUMNS = ("benefits", "eligible_countries", "education_level", "eligible_fields", "filter_failures")
BOOL_COLUMNS = ("is_opportunity", "passed_hard_filters")

SCHEMA = """
CREATE TABLE IF NOT EXISTS opportunities (
    id                       INTEGER PRIMARY KEY,
    title                    TEXT NOT NULL,
    type                     TEXT,
    deadline_raw             TEXT,
    deadline_parsed          DATE,
    source_channel           TEXT,
    country                  TEXT,
    apply_url                TEXT,
    application_fee          TEXT,
    summary                  TEXT,
    benefits                 TEXT,  -- JSON array
    eligible_countries       TEXT,  -- JSON array
    education_level          TEXT,  -- JSON array
    eligible_fields          TEXT,  -- JSON array
    eligibility_requirements TEXT,
    funding_details          TEXT,
    original_language        TEXT,
    is_opportunity           BOOLEAN,
    raw_text                 TEXT,
    created_at               TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Dedup on (title, deadline_raw, country). An expression index instead of a table-level
-- UNIQUE(...) because SQLite treats NULLs as distinct in UNIQUE: two identical posts with
-- no deadline would otherwise both be inserted.
CREATE UNIQUE INDEX IF NOT EXISTS opportunities_dedup
    ON opportunities (title, COALESCE(deadline_raw, ''), COALESCE(country, ''));
CREATE INDEX IF NOT EXISTS opportunities_raw_text ON opportunities (raw_text);

CREATE TABLE IF NOT EXISTS match_results (
    id                  INTEGER PRIMARY KEY,
    opportunity_id      INTEGER REFERENCES opportunities(id),
    user_id             TEXT DEFAULT 'seva',
    relevance_score     INTEGER,
    match_explanation   TEXT,
    education_flag      TEXT,
    action              TEXT,
    passed_hard_filters BOOLEAN,
    filter_failures     TEXT,  -- JSON array
    created_at          TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    -- + the MATCH_RESULT_COLUMNS below (added by init_db, so older databases get them too)
);

-- Eligibility read from the official page (eligibility.py), cached per post and per "situation"
-- (age/education/country): the same post is checked once, not on every rescore or per user.
CREATE TABLE IF NOT EXISTS eligibility_checks (
    opportunity_id INTEGER REFERENCES opportunities(id),
    situation      TEXT,
    eligibility    TEXT CHECK (eligibility IN ('eligible', 'not_eligible', 'unclear')),
    reason         TEXT,
    quote          TEXT,
    source_url     TEXT,
    checked_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (opportunity_id, situation)
);

CREATE TABLE IF NOT EXISTS user_actions (
    id             INTEGER PRIMARY KEY,
    opportunity_id INTEGER REFERENCES opportunities(id),
    user_id        TEXT DEFAULT 'seva',
    action         TEXT CHECK (action IN ('saved', 'dismissed', 'applied', 'snoozed')),
    notes          TEXT,
    created_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS user_profiles (
    user_id      TEXT PRIMARY KEY,
    profile_data TEXT,  -- full UserProfile as JSON
    created_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- One row per opportunity the user was notified about. "Seen before" means "notified", not "scored":
-- a post that scored low once can still be sent after a rescore. Also the base for learning from
-- feedback: notified + no action = ignored.
CREATE TABLE IF NOT EXISTS notifications (
    id               INTEGER PRIMARY KEY,
    opportunity_id   INTEGER REFERENCES opportunities(id),
    user_id          TEXT,
    match_result_id  INTEGER REFERENCES match_results(id),
    source           TEXT CHECK (source IN ('live', 'backfill')),
    channel_username TEXT,
    message_id       INTEGER,
    created_at       TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (user_id, opportunity_id)
);

-- Feedback events that aren't a saved/dismissed state: e.g. 'details_viewed' (detail = 'button' | 'chat').
CREATE TABLE IF NOT EXISTS interaction_events (
    id             INTEGER PRIMARY KEY,
    opportunity_id INTEGER REFERENCES opportunities(id),
    user_id        TEXT,
    event          TEXT CHECK (event IN ('details_viewed')),
    detail         TEXT,
    created_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Agent conversation, for short-term memory ("save it" after "tell me about #26").
CREATE TABLE IF NOT EXISTS chat_messages (
    id         INTEGER PRIMARY KEY,
    user_id    TEXT,
    role       TEXT CHECK (role IN ('user', 'assistant')),
    text       TEXT,
    tool       TEXT,  -- for assistant turns: the tool that produced the reply
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS chat_messages_user ON chat_messages (user_id, id);

-- Semantic search: one embedding per opportunity (float32 BLOB, L2-normalised), per model.
CREATE TABLE IF NOT EXISTS opportunity_embeddings (
    opportunity_id INTEGER REFERENCES opportunities(id),
    model          TEXT,
    vector         BLOB,
    PRIMARY KEY (opportunity_id, model)
);

-- Reminders. kind 'deadline' = automatic alert for a SAVED opportunity (one row per milestone, so each
-- alert is sent once); kind 'custom' = "remind me about #26 on Friday". sent_at NULL = still pending.
CREATE TABLE IF NOT EXISTS reminders (
    id             INTEGER PRIMARY KEY,
    user_id        TEXT,
    opportunity_id INTEGER REFERENCES opportunities(id),
    kind           TEXT CHECK (kind IN ('deadline', 'custom')),
    remind_on      DATE,     -- custom: the day to send it; deadline: the deadline it was about
    days_before    INTEGER,  -- deadline only: the milestone (7, 3, 1, 0)
    note           TEXT,
    sent_at        TIMESTAMP,
    created_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE UNIQUE INDEX IF NOT EXISTS reminders_deadline_once
    ON reminders (user_id, opportunity_id, remind_on, days_before) WHERE kind = 'deadline';
CREATE INDEX IF NOT EXISTS reminders_pending ON reminders (sent_at, remind_on);

-- Long-term memory: short facts about the user ("already applied to Livops", "prefers online
-- programs") that go into the agent and scoring prompts. The user sees and deletes them with /memory.
CREATE TABLE IF NOT EXISTS user_memories (
    id         INTEGER PRIMARY KEY,
    user_id    TEXT,
    text       TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS user_memories_user ON user_memories (user_id, id);

-- Newest post processed per channel (live or scan), so startup can catch up on posts published while
-- the bot was off (monitor.catch_up).
CREATE TABLE IF NOT EXISTS channel_progress (
    channel_username TEXT PRIMARY KEY COLLATE NOCASE,
    last_message_id  INTEGER,
    updated_at       TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS monitored_channels (
    id               INTEGER PRIMARY KEY,
    user_id          TEXT,
    channel_username TEXT COLLATE NOCASE,  -- Telegram usernames are case-insensitive
    added_at         TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (user_id, channel_username)
);
"""

# Opportunities whose MOST RECENT action by this user is 'saved'
# (saved and later dismissed/applied -> no longer counts as saved).
SAVED_OPPORTUNITIES_SQL = """
SELECT o.*, ua.created_at AS saved_at, ua.notes AS saved_notes
FROM opportunities o
JOIN user_actions ua ON ua.opportunity_id = o.id
WHERE ua.user_id = :user_id
  AND ua.action = 'saved'
  AND ua.id = (
      SELECT MAX(id) FROM user_actions
      WHERE opportunity_id = o.id AND user_id = :user_id
  )
"""


def _db_path() -> str:
    return os.environ.get("DB_PATH", DEFAULT_DB_PATH)


@asynccontextmanager
async def _connect():
    async with aiosqlite.connect(_db_path()) as db:
        db.row_factory = aiosqlite.Row
        await db.execute("PRAGMA foreign_keys = ON")  # SQLite doesn't enforce REFERENCES without this
        yield db


def _row_to_dict(row: aiosqlite.Row) -> dict:
    data = dict(row)
    for col in JSON_COLUMNS:
        if col in data and data[col] is not None:
            data[col] = json.loads(data[col])
    for col in BOOL_COLUMNS:
        if col in data and data[col] is not None:
            data[col] = bool(data[col])
    return data


# Columns added to match_results after the first release: (name, type). init_db adds missing ones.
MATCH_RESULT_COLUMNS = (("fit_score", "INTEGER"), ("eligibility", "TEXT"), ("eligibility_reason", "TEXT"),
                        ("eligibility_source", "TEXT"), ("eligibility_quote", "TEXT"))


async def init_db() -> None:
    async with _connect() as db:
        await db.executescript(SCHEMA)
        async with db.execute("PRAGMA table_info(match_results)") as cur:
            existing = {row["name"] for row in await cur.fetchall()}
        for name, sql_type in MATCH_RESULT_COLUMNS:
            if name not in existing:
                await db.execute(f"ALTER TABLE match_results ADD COLUMN {name} {sql_type}")
        await db.commit()


async def store_opportunity(opp: OpportunityData, raw_text: str, source_channel: str | None) -> int:
    """Insert an opportunity and return its id. Duplicates return the existing id without inserting.

    Duplicate = exact same raw_text, or same (title, deadline_raw, country).
    The raw_text check matters because extraction can word a title slightly differently on a
    second run (e.g. when a fallback model answers), which would slip past the field-based check.
    """
    async with _connect() as db:
        async with db.execute("SELECT id FROM opportunities WHERE raw_text = ?", (raw_text,)) as cur:
            if row := await cur.fetchone():
                return row["id"]

        cur = await db.execute(
            """
            INSERT INTO opportunities (
                title, type, deadline_raw, deadline_parsed, source_channel, country, apply_url,
                application_fee, summary, benefits, eligible_countries, education_level,
                eligible_fields, eligibility_requirements, funding_details, original_language,
                is_opportunity, raw_text
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT DO NOTHING
            """,
            (
                opp.title, opp.type, opp.deadline_raw,
                opp.deadline_parsed.isoformat() if opp.deadline_parsed else None,
                source_channel or opp.source_channel, opp.country, opp.apply_url,
                opp.application_fee, opp.summary, json.dumps(opp.benefits, ensure_ascii=False),
                json.dumps(opp.eligible_countries, ensure_ascii=False),
                json.dumps(opp.education_level, ensure_ascii=False),
                json.dumps(opp.eligible_fields, ensure_ascii=False),
                opp.eligibility_requirements, opp.funding_details, opp.original_language,
                opp.is_opportunity, raw_text,
            ),
        )
        if cur.rowcount == 1:
            await db.commit()
            return cur.lastrowid

        async with db.execute(  # conflict on the dedup index: fetch the existing row
            """
            SELECT id FROM opportunities
            WHERE title = ? AND COALESCE(deadline_raw, '') = COALESCE(?, '')
              AND COALESCE(country, '') = COALESCE(?, '')
            """,
            (opp.title, opp.deadline_raw, opp.country),
        ) as cur:
            row = await cur.fetchone()
        return row["id"]


async def store_match_result(opp_id: int, result: MatchResult, user_id: str) -> int:
    async with _connect() as db:
        cur = await db.execute(
            """
            INSERT INTO match_results (
                opportunity_id, user_id, relevance_score, match_explanation, education_flag,
                action, passed_hard_filters, filter_failures,
                fit_score, eligibility, eligibility_reason, eligibility_source, eligibility_quote
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                opp_id, user_id, result.relevance_score, result.match_explanation,
                result.education_flag, result.action, result.passed_hard_filters,
                json.dumps(result.filter_failures, ensure_ascii=False),
                result.fit_score, result.eligibility, result.eligibility_reason,
                result.eligibility_source, result.eligibility_quote,
            ),
        )
        await db.commit()
        return cur.lastrowid


async def record_action(opp_id: int, user_id: str, action: str, notes: str | None = None) -> int:
    """action must be one of: saved, dismissed, applied, snoozed (enforced by a CHECK constraint)."""
    async with _connect() as db:
        cur = await db.execute(
            "INSERT INTO user_actions (opportunity_id, user_id, action, notes) VALUES (?, ?, ?, ?)",
            (opp_id, user_id, action, notes),
        )
        await db.commit()
        return cur.lastrowid


async def get_saved_opportunities(user_id: str) -> list[dict]:
    async with _connect() as db:
        async with db.execute(
            SAVED_OPPORTUNITIES_SQL + " ORDER BY ua.created_at DESC, ua.id DESC", {"user_id": user_id}
        ) as cur:
            return [_row_to_dict(row) for row in await cur.fetchall()]


async def get_upcoming_deadlines(user_id: str, days: int) -> list[dict]:
    """Saved opportunities whose deadline_parsed is between today and today + `days` (inclusive)."""
    today = date.today()
    async with _connect() as db:
        async with db.execute(
            SAVED_OPPORTUNITIES_SQL
            + " AND o.deadline_parsed BETWEEN :start AND :end ORDER BY o.deadline_parsed",
            {"user_id": user_id, "start": today.isoformat(), "end": (today + timedelta(days=days)).isoformat()},
        ) as cur:
            return [_row_to_dict(row) for row in await cur.fetchall()]


async def get_opportunity_by_id(opp_id: int) -> dict | None:
    async with _connect() as db:
        async with db.execute("SELECT * FROM opportunities WHERE id = ?", (opp_id,)) as cur:
            row = await cur.fetchone()
    return _row_to_dict(row) if row else None


async def store_user_profile(user_id: str, profile: UserProfile) -> None:
    """Insert or replace the user's profile; created_at is kept, updated_at is refreshed."""
    async with _connect() as db:
        await db.execute(
            """
            INSERT INTO user_profiles (user_id, profile_data) VALUES (?, ?)
            ON CONFLICT (user_id) DO UPDATE SET
                profile_data = excluded.profile_data,
                updated_at   = CURRENT_TIMESTAMP
            """,
            (user_id, profile.model_dump_json()),
        )
        await db.commit()


async def get_user_profile(user_id: str) -> UserProfile | None:
    async with _connect() as db:
        async with db.execute("SELECT profile_data FROM user_profiles WHERE user_id = ?", (user_id,)) as cur:
            row = await cur.fetchone()
    return UserProfile.model_validate_json(row["profile_data"]) if row else None


# ---------------------------------------------------------------- Layer 4: agent search

SEARCH_SQL = """
WITH latest_match AS (       -- the user's most recent score for each opportunity
    SELECT m.* FROM match_results m
    WHERE m.user_id = :user_id
      AND m.id = (SELECT MAX(id) FROM match_results
                  WHERE opportunity_id = m.opportunity_id AND user_id = :user_id)
),
latest_action AS (           -- the user's most recent action (saved/dismissed/...) on each
    SELECT a.opportunity_id, a.action FROM user_actions a
    WHERE a.user_id = :user_id
      AND a.id = (SELECT MAX(id) FROM user_actions
                  WHERE opportunity_id = a.opportunity_id AND user_id = :user_id)
)
SELECT o.id, o.title, o.type, o.deadline_raw, o.deadline_parsed, o.country, o.apply_url,
       o.application_fee, o.summary, o.eligible_fields, o.source_channel, o.benefits, o.eligibility_requirements,
       lm.relevance_score, lm.education_flag, lm.fit_score, lm.eligibility, lm.eligibility_reason,
       la.action AS user_action
FROM opportunities o
JOIN latest_match lm ON lm.opportunity_id = o.id
LEFT JOIN latest_action la ON la.opportunity_id = o.id
WHERE lm.relevance_score >= :min_score          -- NULL (failed hard filters) never matches
  AND (la.action IS NULL OR la.action != 'dismissed')
  AND (:type IS NULL OR o.type = :type)
  AND (:channel IS NULL OR o.source_channel = :channel COLLATE NOCASE)
  AND ({keyword_clause})
ORDER BY lm.relevance_score DESC, o.deadline_parsed
LIMIT :limit
"""
SEARCH_COLUMNS = ("o.title", "o.summary", "o.type", "o.eligible_fields", "o.benefits", "o.eligibility_requirements")


def search_terms(query: str) -> list[str]:
    """Split into keywords; crude plural strip so 'internships' matches 'internship'."""
    terms = []
    for word in re.findall(r"\w+", query.lower()):
        if len(word) > 3 and word.endswith("s"):
            word = word[:-1]
        terms.append(word.replace("%", "").replace("_", ""))
    return [t for t in terms if t]


def normalize_channel(channel: str | None) -> str | None:
    """'Abror1600', '@abror1600 ' -> '@Abror1600'-style username with a leading '@' (None/'' -> None)."""
    channel = (channel or "").strip().lstrip("@")
    return f"@{channel}" if channel else None


async def search_opportunities(
    user_id: str, query: str, type: str | None = None, min_score: int = 50, limit: int = 5,
    channel: str | None = None,
) -> list[dict]:
    """Opportunities matching ANY keyword (case-insensitive) in title/summary/fields/etc.,
    scored >= min_score for this user, not dismissed, best score first. Empty query = no keyword filter.
    channel (e.g. '@EduGrandsUz', case-insensitive) limits results to posts from that channel."""
    params: dict = {"user_id": user_id, "type": type, "min_score": min_score, "limit": limit,
                    "channel": normalize_channel(channel)}
    clauses = []
    for i, term in enumerate(search_terms(query)):
        params[f"t{i}"] = f"%{term}%"
        clauses.append("(" + " OR ".join(f"{col} LIKE :t{i}" for col in SEARCH_COLUMNS) + ")")
    sql = SEARCH_SQL.format(keyword_clause=" OR ".join(clauses) or "1 = 1")
    async with _connect() as db:
        async with db.execute(sql, params) as cur:
            return [_row_to_dict(row) for row in await cur.fetchall()]


async def count_channel_opportunities(channel: str) -> int:
    """How many posts from this channel have been processed and stored (any score)."""
    async with _connect() as db:
        async with db.execute(
            "SELECT COUNT(*) AS n FROM opportunities WHERE source_channel = ? COLLATE NOCASE",
            (normalize_channel(channel),),
        ) as cur:
            return (await cur.fetchone())["n"]


# ---------------------------------------------------------------- Layer 5: monitored channels
# channel_username is stored with a leading "@", e.g. "@EduGrandsUz"; comparisons ignore case.


async def add_channel(user_id: str, channel_username: str) -> bool:
    """Returns True if added, False if the user already monitors it."""
    async with _connect() as db:
        cur = await db.execute(
            "INSERT INTO monitored_channels (user_id, channel_username) VALUES (?, ?) ON CONFLICT DO NOTHING",
            (user_id, channel_username),
        )
        await db.commit()
        return cur.rowcount == 1


async def remove_channel(user_id: str, channel_username: str) -> bool:
    """Returns True if removed, False if it wasn't monitored."""
    async with _connect() as db:
        cur = await db.execute(
            "DELETE FROM monitored_channels WHERE user_id = ? AND channel_username = ?",
            (user_id, channel_username),
        )
        await db.commit()
        return cur.rowcount > 0


async def get_user_channels(user_id: str) -> list[str]:
    async with _connect() as db:
        async with db.execute(
            "SELECT channel_username FROM monitored_channels WHERE user_id = ? ORDER BY added_at, id",
            (user_id,),
        ) as cur:
            return [row["channel_username"] for row in await cur.fetchall()]


async def get_all_monitored_channels() -> list[str]:
    """Unique channels across all users (what the Telethon monitor listens to)."""
    async with _connect() as db:
        async with db.execute(
            "SELECT MIN(channel_username) AS channel_username FROM monitored_channels "
            "GROUP BY channel_username ORDER BY channel_username"
        ) as cur:
            return [row["channel_username"] for row in await cur.fetchall()]


async def get_channel_subscribers(channel_username: str) -> list[str]:
    """user_ids monitoring this channel (a new post is processed once per subscriber)."""
    async with _connect() as db:
        async with db.execute(
            "SELECT user_id FROM monitored_channels WHERE channel_username = ? ORDER BY id",
            (channel_username,),
        ) as cur:
            return [row["user_id"] for row in await cur.fetchall()]


# ---------------------------------------------------------------- embeddings (semantic search)


async def opportunities_without_embedding(ids: list[int], model: str) -> list[dict]:
    """Rows (id + text fields) among `ids` that have no embedding for `model` yet."""
    if not ids:
        return []
    marks = ",".join("?" * len(ids))
    async with _connect() as db:
        async with db.execute(
            f"""
            SELECT o.id, o.title, o.type, o.summary, o.eligible_fields, o.benefits, o.eligibility_requirements
            FROM opportunities o
            WHERE o.id IN ({marks})
              AND NOT EXISTS (SELECT 1 FROM opportunity_embeddings e WHERE e.opportunity_id = o.id AND e.model = ?)
            """,
            (*ids, model),
        ) as cur:
            return [_row_to_dict(r) for r in await cur.fetchall()]


async def store_embeddings(model: str, vectors: dict[int, bytes]) -> None:
    async with _connect() as db:
        await db.executemany(
            "INSERT OR REPLACE INTO opportunity_embeddings (opportunity_id, model, vector) VALUES (?, ?, ?)",
            [(opp_id, model, blob) for opp_id, blob in vectors.items()],
        )
        await db.commit()


async def load_embeddings(ids: list[int], model: str) -> dict[int, bytes]:
    if not ids:
        return {}
    marks = ",".join("?" * len(ids))
    async with _connect() as db:
        async with db.execute(
            f"SELECT opportunity_id, vector FROM opportunity_embeddings WHERE model = ? AND opportunity_id IN ({marks})",
            (model, *ids),
        ) as cur:
            return {r["opportunity_id"]: r["vector"] for r in await cur.fetchall()}


# ---------------------------------------------------------------- agent chat memory


async def add_chat_message(user_id: str, role: str, text: str, tool: str | None = None) -> None:
    async with _connect() as db:
        await db.execute("INSERT INTO chat_messages (user_id, role, text, tool) VALUES (?, ?, ?, ?)",
                         (user_id, role, text, tool))
        await db.commit()


async def get_recent_chat(user_id: str, limit: int = 10, max_age_minutes: int = 24 * 60) -> list[dict]:
    """The user's last `limit` messages (both roles) from the last `max_age_minutes`, oldest first.
    The age limit keeps an old conversation from leaking into a new one."""
    async with _connect() as db:
        async with db.execute(
            """
            SELECT role, text, tool, created_at FROM chat_messages
            WHERE user_id = ? AND created_at >= datetime('now', ?)
            ORDER BY id DESC LIMIT ?
            """,
            (user_id, f"-{int(max_age_minutes)} minutes", limit),
        ) as cur:
            rows = [dict(r) for r in await cur.fetchall()]
    return rows[::-1]


# ---------------------------------------------------------------- notifications + feedback events

DISMISS_REASONS = ("field", "cost", "eligibility", "known")  # not my field / too expensive / not eligible / seen it


async def claim_notification(opportunity_id: int, user_id: str, match_result_id: int | None, source: str,
                             channel_username: str | None = None, message_id: int | None = None) -> bool:
    """Reserve the right to notify this user about this opportunity. True = go ahead and send;
    False = already notified (a repost, a re-scan, or the live monitor and a backfill racing).
    Call release_notification() if sending then fails, so it can be retried later."""
    async with _connect() as db:
        cur = await db.execute(
            """
            INSERT INTO notifications (opportunity_id, user_id, match_result_id, source, channel_username, message_id)
            VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING
            """,
            (opportunity_id, user_id, match_result_id, source, channel_username, message_id),
        )
        await db.commit()
        return cur.rowcount == 1


async def release_notification(opportunity_id: int, user_id: str) -> None:
    async with _connect() as db:
        await db.execute("DELETE FROM notifications WHERE opportunity_id = ? AND user_id = ?", (opportunity_id, user_id))
        await db.commit()


async def was_notified(opportunity_id: int, user_id: str) -> bool:
    async with _connect() as db:
        async with db.execute(
            "SELECT 1 FROM notifications WHERE opportunity_id = ? AND user_id = ?", (opportunity_id, user_id)
        ) as cur:
            return await cur.fetchone() is not None


async def record_event(opportunity_id: int, user_id: str, event: str, detail: str | None = None) -> int:
    """event must be 'details_viewed' (CHECK constraint)."""
    async with _connect() as db:
        cur = await db.execute(
            "INSERT INTO interaction_events (opportunity_id, user_id, event, detail) VALUES (?, ?, ?, ?)",
            (opportunity_id, user_id, event, detail),
        )
        await db.commit()
        return cur.lastrowid


async def get_feedback_examples(user_id: str, limit: int = 10, exclude_opportunity_id: int | None = None) -> list[dict]:
    """The user's most recent relevance feedback, newest first: opportunities whose LATEST action is
    'saved' or 'dismissed' (with a reason). 'Seen it already' dismissals are left out: they say nothing
    about relevance. exclude_opportunity_id keeps a post out of its own examples (rescans, evals)."""
    async with _connect() as db:
        async with db.execute(
            """
            SELECT o.id, o.title, o.type, o.eligible_fields, o.country, o.application_fee,
                   a.action, a.notes, a.created_at
            FROM user_actions a JOIN opportunities o ON o.id = a.opportunity_id
            WHERE a.user_id = :user_id
              AND a.id = (SELECT MAX(id) FROM user_actions WHERE opportunity_id = a.opportunity_id
                          AND user_id = :user_id)
              AND (a.action = 'saved' OR (a.action = 'dismissed' AND COALESCE(a.notes, '') != 'reason:known'))
              AND (:exclude IS NULL OR o.id != :exclude)
            ORDER BY a.id DESC LIMIT :limit
            """,
            {"user_id": user_id, "exclude": exclude_opportunity_id, "limit": limit},
        ) as cur:
            rows = [_row_to_dict(r) for r in await cur.fetchall()]
    for row in rows:
        notes = row.pop("notes") or ""
        row["reason"] = notes.removeprefix("reason:") if notes.startswith("reason:") else None
    return rows


async def set_dismiss_reason(opportunity_id: int, user_id: str, reason: str) -> bool:
    """Store why the user dismissed it, on their most recent 'dismissed' action. False if there is none."""
    if reason not in DISMISS_REASONS:
        raise ValueError(f"Unknown dismiss reason {reason!r}")
    async with _connect() as db:
        cur = await db.execute(
            """
            UPDATE user_actions SET notes = ?
            WHERE id = (SELECT MAX(id) FROM user_actions
                        WHERE opportunity_id = ? AND user_id = ? AND action = 'dismissed')
            """,
            (f"reason:{reason}", opportunity_id, user_id),
        )
        await db.commit()
        return cur.rowcount == 1


# ---------------------------------------------------------------- reminders


async def saved_with_deadlines(today: date) -> list[dict]:
    """Every user's saved opportunities whose deadline_parsed is today or later (for deadline alerts)."""
    async with _connect() as db:
        async with db.execute(
            """
            SELECT o.id, o.title, o.deadline_raw, o.deadline_parsed, o.apply_url,
                   ua.user_id, ua.created_at AS saved_at
            FROM opportunities o JOIN user_actions ua ON ua.opportunity_id = o.id
            WHERE ua.action = 'saved'
              AND ua.id = (SELECT MAX(id) FROM user_actions
                           WHERE opportunity_id = o.id AND user_id = ua.user_id)
              AND o.deadline_parsed >= ?
            ORDER BY ua.user_id, o.deadline_parsed
            """,
            (today.isoformat(),),
        ) as cur:
            return [dict(r) for r in await cur.fetchall()]


async def claim_deadline_alert(user_id: str, opportunity_id: int, deadline: str, days_before: int) -> int | None:
    """Reserve one deadline alert. Returns the reminder id (go ahead and send), or None if this
    milestone was already sent. release_reminder(id) if sending fails."""
    async with _connect() as db:
        cur = await db.execute(
            """
            INSERT INTO reminders (user_id, opportunity_id, kind, remind_on, days_before, sent_at)
            VALUES (?, ?, 'deadline', ?, ?, CURRENT_TIMESTAMP) ON CONFLICT DO NOTHING
            """,
            (user_id, opportunity_id, deadline, days_before),
        )
        await db.commit()
        return cur.lastrowid if cur.rowcount == 1 else None


async def add_reminder(user_id: str, remind_on: date, opportunity_id: int | None, note: str | None) -> int:
    async with _connect() as db:
        cur = await db.execute(
            "INSERT INTO reminders (user_id, opportunity_id, kind, remind_on, note) VALUES (?, ?, 'custom', ?, ?)",
            (user_id, opportunity_id, remind_on.isoformat(), note),
        )
        await db.commit()
        return cur.lastrowid


REMINDER_SQL = """
SELECT r.id, r.user_id, r.opportunity_id, r.remind_on, r.note, r.created_at,
       o.title, o.deadline_raw, o.deadline_parsed, o.apply_url
FROM reminders r LEFT JOIN opportunities o ON o.id = r.opportunity_id
WHERE r.kind = 'custom' AND r.sent_at IS NULL
"""


async def get_pending_reminders(user_id: str) -> list[dict]:
    """The user's custom reminders that haven't been sent yet, soonest first."""
    async with _connect() as db:
        async with db.execute(REMINDER_SQL + " AND r.user_id = ? ORDER BY r.remind_on, r.id", (user_id,)) as cur:
            return [dict(r) for r in await cur.fetchall()]


async def due_reminders(today: date) -> list[dict]:
    """All users' unsent custom reminders for today or earlier (earlier = the bot was offline that day)."""
    async with _connect() as db:
        async with db.execute(REMINDER_SQL + " AND r.remind_on <= ? ORDER BY r.remind_on, r.id",
                              (today.isoformat(),)) as cur:
            return [dict(r) for r in await cur.fetchall()]


async def claim_reminder(reminder_id: int) -> bool:
    """Mark a custom reminder as sent. False = someone else already sent (or cancelled) it."""
    async with _connect() as db:
        cur = await db.execute("UPDATE reminders SET sent_at = CURRENT_TIMESTAMP WHERE id = ? AND sent_at IS NULL",
                               (reminder_id,))
        await db.commit()
        return cur.rowcount == 1


async def release_reminder(reminder_id: int) -> None:
    """Sending failed: deadline alerts are deleted (re-claimed next run), custom ones become pending again."""
    async with _connect() as db:
        await db.execute("DELETE FROM reminders WHERE id = ? AND kind = 'deadline'", (reminder_id,))
        await db.execute("UPDATE reminders SET sent_at = NULL WHERE id = ? AND kind = 'custom'", (reminder_id,))
        await db.commit()


async def cancel_reminder(user_id: str, reminder_id: int) -> bool:
    """Delete one of the user's pending custom reminders. False if there is no such pending reminder."""
    async with _connect() as db:
        cur = await db.execute(
            "DELETE FROM reminders WHERE id = ? AND user_id = ? AND kind = 'custom' AND sent_at IS NULL",
            (reminder_id, user_id),
        )
        await db.commit()
        return cur.rowcount == 1


# ---------------------------------------------------------------- long-term memory


async def add_memory(user_id: str, text: str) -> int | None:
    """Store a note about the user. None if the same note (case-insensitive) is already stored."""
    async with _connect() as db:
        async with db.execute("SELECT 1 FROM user_memories WHERE user_id = ? AND lower(text) = lower(?)",
                              (user_id, text)) as cur:
            if await cur.fetchone():
                return None
        cur = await db.execute("INSERT INTO user_memories (user_id, text) VALUES (?, ?)", (user_id, text))
        await db.commit()
        return cur.lastrowid


async def get_memories(user_id: str, limit: int | None = None) -> list[dict]:
    """The user's notes, oldest first (with a limit: the newest `limit` of them, still oldest first)."""
    async with _connect() as db:
        async with db.execute(
            "SELECT id, text, created_at FROM user_memories WHERE user_id = ? ORDER BY id DESC LIMIT ?",
            (user_id, -1 if limit is None else limit),
        ) as cur:
            rows = [dict(r) for r in await cur.fetchall()]
    return rows[::-1]


async def delete_memory(user_id: str, memory_id: int) -> bool:
    async with _connect() as db:
        cur = await db.execute("DELETE FROM user_memories WHERE id = ? AND user_id = ?", (memory_id, user_id))
        await db.commit()
        return cur.rowcount == 1


# ---------------------------------------------------------------- eligibility cache


async def get_eligibility_check(opportunity_id: int, situation: str) -> dict | None:
    async with _connect() as db:
        async with db.execute(
            "SELECT eligibility, reason, quote, source_url, checked_at FROM eligibility_checks "
            "WHERE opportunity_id = ? AND situation = ?", (opportunity_id, situation),
        ) as cur:
            row = await cur.fetchone()
    return dict(row) if row else None


async def store_eligibility_check(opportunity_id: int, situation: str, eligibility: str, reason: str | None,
                                  quote: str | None, source_url: str | None) -> None:
    async with _connect() as db:
        await db.execute(
            """
            INSERT INTO eligibility_checks (opportunity_id, situation, eligibility, reason, quote, source_url)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT (opportunity_id, situation) DO UPDATE SET
                eligibility = excluded.eligibility, reason = excluded.reason, quote = excluded.quote,
                source_url = excluded.source_url, checked_at = CURRENT_TIMESTAMP
            """,
            (opportunity_id, situation, eligibility, reason, quote, source_url),
        )
        await db.commit()


async def get_latest_match(opportunity_id: int, user_id: str) -> dict | None:
    """The user's most recent match result for an opportunity (fit, eligibility, filters...)."""
    async with _connect() as db:
        async with db.execute(
            "SELECT * FROM match_results WHERE opportunity_id = ? AND user_id = ? ORDER BY id DESC LIMIT 1",
            (opportunity_id, user_id),
        ) as cur:
            row = await cur.fetchone()
    return _row_to_dict(row) if row else None


async def earlier_versions(opportunity_id: int, title: str) -> list[int]:
    """Other stored opportunities with the same title (case-insensitive): earlier posts about the same
    thing, e.g. before a deadline extension. Newest first."""
    async with _connect() as db:
        async with db.execute(
            "SELECT id FROM opportunities WHERE lower(trim(title)) = lower(trim(?)) AND id != ? ORDER BY id DESC",
            (title, opportunity_id),
        ) as cur:
            return [row["id"] for row in await cur.fetchall()]


async def latest_action(opportunity_id: int, user_id: str) -> str | None:
    async with _connect() as db:
        async with db.execute(
            "SELECT action FROM user_actions WHERE opportunity_id = ? AND user_id = ? ORDER BY id DESC LIMIT 1",
            (opportunity_id, user_id),
        ) as cur:
            row = await cur.fetchone()
    return row["action"] if row else None


async def get_opportunity_by_raw_text(raw_text: str) -> dict | None:
    """The stored opportunity for this exact post text (any channel, any user), or None."""
    async with _connect() as db:
        async with db.execute("SELECT * FROM opportunities WHERE raw_text = ? ORDER BY id LIMIT 1", (raw_text,)) as cur:
            row = await cur.fetchone()
    return _row_to_dict(row) if row else None


async def get_last_seen(channel_username: str) -> int | None:
    """Id of the newest post processed in this channel, or None if never tracked."""
    async with _connect() as db:
        async with db.execute("SELECT last_message_id FROM channel_progress WHERE channel_username = ?",
                              (channel_username,)) as cur:
            row = await cur.fetchone()
    return row["last_message_id"] if row else None


async def mark_seen(channel_username: str, message_id: int) -> None:
    """Record a processed post; keeps the highest id (processing order doesn't matter)."""
    async with _connect() as db:
        await db.execute(
            """
            INSERT INTO channel_progress (channel_username, last_message_id) VALUES (?, ?)
            ON CONFLICT (channel_username) DO UPDATE SET
                last_message_id = MAX(last_message_id, excluded.last_message_id), updated_at = CURRENT_TIMESTAMP
            """,
            (channel_username, message_id),
        )
        await db.commit()


async def recently_notified(user_id: str, days: int, exclude_id: int | None = None) -> list[dict]:
    """Opportunities this user was notified about in the last `days` days, newest first
    (duplicates.py compares a new post with them)."""
    async with _connect() as db:
        async with db.execute(
            """
            SELECT o.* FROM notifications n JOIN opportunities o ON o.id = n.opportunity_id
            WHERE n.user_id = ? AND n.created_at >= datetime('now', ?) AND o.id != COALESCE(?, -1)
            ORDER BY n.created_at DESC
            """,
            (user_id, f"-{int(days)} days", exclude_id),
        ) as cur:
            return [_row_to_dict(row) for row in await cur.fetchall()]
