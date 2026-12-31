"""Layer 3: SQLite storage (aiosqlite, raw SQL).

DB path: DB_PATH env var (from .env or the shell), default ./opportunity_bot.db.
It is read on every connection, so tests can point it at a temp file.
List fields are stored as JSON arrays in TEXT columns; dates as ISO 'YYYY-MM-DD' text.
"""
import json
import logging
import random
import re
import os
from contextlib import asynccontextmanager
from datetime import date, timedelta

import aiosqlite

import config  # noqa: F401  -- importing it loads .env into os.environ
from models import ROLLING_DAYS, MatchResult, OpportunityData, UserProfile, deadline_kind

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
-- A post that lists several opportunities: the post itself is stored once (a non-opportunity
-- 'reminder'), each listed opportunity as its own row; this links them, in the post's order.
CREATE TABLE IF NOT EXISTS post_items (
    post_id   INTEGER NOT NULL REFERENCES opportunities(id),
    item_id   INTEGER NOT NULL REFERENCES opportunities(id),
    position  INTEGER NOT NULL,
    PRIMARY KEY (post_id, item_id)
);

-- Every message the bot sent on its own (not chat replies), for the dashboard: is anyone flooded?
-- kind: notification (count = 1 or 2 Telegram messages: the post + the line under it), scan_summary,
-- reminder, digest, nudge, pause. Logged since 2026-12-31.
CREATE TABLE IF NOT EXISTS sent_messages (
    id         INTEGER PRIMARY KEY,
    user_id    TEXT,
    kind       TEXT,
    count      INTEGER DEFAULT 1,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS sent_messages_at ON sent_messages (created_at);

-- How far each person got in /start (bot.py), for the dashboard: where do people stop? step = the
-- question they were last asked (1..N, then 'channels'); finished_at set when setup completed.
CREATE TABLE IF NOT EXISTS setup_progress (
    user_id     TEXT PRIMARY KEY,
    step        INTEGER,
    step_name   TEXT,
    started_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    finished_at TIMESTAMP
);

-- Owner settings (e.g. 'stats_chat' = the private group that gets the daily stats line, set with /statshere).
CREATE TABLE IF NOT EXISTS settings (
    key   TEXT PRIMARY KEY,
    value TEXT
);

-- One row per day whose stats line was sent (analytics.send_daily_report): sent once.
CREATE TABLE IF NOT EXISTS daily_reports (
    day     TEXT PRIMARY KEY,
    sent_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Stored posts already re-read for a list split (pipeline.resplit_stored): never asked twice, whatever came out.
CREATE TABLE IF NOT EXISTS split_checks (
    opportunity_id INTEGER PRIMARY KEY REFERENCES opportunities(id),
    checked_at     TEXT NOT NULL DEFAULT (datetime('now'))
);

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
-- Weekly digest per user: which weekday (0 = Monday ... 6 = Sunday), on/off, and the last day one was
-- sent (claimed), so each week's digest goes out once.
CREATE TABLE IF NOT EXISTS digest_settings (
    user_id   TEXT PRIMARY KEY,
    weekday   INTEGER NOT NULL DEFAULT 6,
    enabled   INTEGER NOT NULL DEFAULT 1,
    last_sent DATE
);

-- Learning (learning.py): per-user notify threshold learned from feedback (NULL = the default) and
-- when the weekly learning last ran; learned_rejected = "Learned:" notes the user deleted (never re-added).
CREATE TABLE IF NOT EXISTS learning_state (
    user_id        TEXT PRIMARY KEY,
    threshold      INTEGER,
    updated_at     TIMESTAMP,
    feedback_count INTEGER
);
CREATE TABLE IF NOT EXISTS learned_rejected (
    user_id TEXT,
    text    TEXT,
    PRIMARY KEY (user_id, text)
);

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

-- "Stop sending for now" (pause.py): while a user has a row here, nothing automatic is sent to them.
-- until = the day it ends by itself (NULL = until they resume). Posts are still processed; matches
-- found meanwhile wait in held_notifications and are listed in one message when the pause ends.
CREATE TABLE IF NOT EXISTS notification_pause (
    user_id TEXT PRIMARY KEY,
    since   TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    until   DATE
);

-- People who joined with the invite link (t.me/<bot>?start=<INVITE_CODE>): allowed even when
-- TELEGRAM_ALLOWED_USERS doesn't list them. Changing the code stops NEW joins, these stay.
CREATE TABLE IF NOT EXISTS invited_users (
    user_id   TEXT PRIMARY KEY,
    joined_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Every Gemini request attempt (gemini.post_with_retries), for /stats: how much the bot uses, for whom,
-- how often Google rate-limits it (status 429), and tokens (what paid usage is billed by). users = the
-- Telegram ids the call served, comma-separated (a batch scoring call serves up to 8; a post extraction
-- serves nobody in particular: empty). Rows older than 90 days are pruned.
CREATE TABLE IF NOT EXISTS gemini_calls (
    id            INTEGER PRIMARY KEY,
    at            TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    purpose       TEXT,
    model         TEXT,
    status        INTEGER,
    users         TEXT,
    input_tokens  INTEGER,
    output_tokens INTEGER
);
CREATE INDEX IF NOT EXISTS gemini_calls_at ON gemini_calls (at);

-- The one "you haven't added any channels yet" reminder per user (reminders.send_channel_nudges).
CREATE TABLE IF NOT EXISTS channel_nudges (
    user_id TEXT PRIMARY KEY,
    sent_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- /feedback. Anonymous feedback is stored with user_id and name NULL: nothing links it to a person.
CREATE TABLE IF NOT EXISTS feedback (
    id         INTEGER PRIMARY KEY,
    user_id    TEXT,
    name       TEXT,
    text       TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS held_notifications (
    user_id          TEXT,
    opportunity_id   INTEGER REFERENCES opportunities(id),
    match_result_id  INTEGER,
    source           TEXT,
    channel_username TEXT,
    message_id       INTEGER,
    held_at          TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (user_id, opportunity_id)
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
    # timeout = busy timeout: with many users at once, a write waits up to 15 s for another one to finish
    # instead of failing with "database is locked" (WAL, set in init_db, lets reads run during writes).
    async with aiosqlite.connect(_db_path(), timeout=15) as db:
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
        await db.execute("PRAGMA journal_mode = WAL")  # stored in the file: readers don't block writers
        await db.executescript(SCHEMA)
        async with db.execute("PRAGMA table_info(match_results)") as cur:
            existing = {row["name"] for row in await cur.fetchall()}
        for name, sql_type in MATCH_RESULT_COLUMNS:
            if name not in existing:
                await db.execute(f"ALTER TABLE match_results ADD COLUMN {name} {sql_type}")
        async with db.execute("PRAGMA table_info(opportunities)") as cur:
            if "deadline_kind" not in {row["name"] for row in await cur.fetchall()}:
                await db.execute("ALTER TABLE opportunities ADD COLUMN deadline_kind TEXT")
        await _label_deadline_kinds(db)
        async with db.execute("PRAGMA table_info(notifications)") as cur:
            if "explore" not in {row["name"] for row in await cur.fetchall()}:  # bandit: a borderline post sent to learn
                await db.execute("ALTER TABLE notifications ADD COLUMN explore INTEGER DEFAULT 0")
        await db.commit()


async def _label_deadline_kinds(db) -> int:
    """Rows stored before deadline_kind existed get it (same code rule as new posts); idempotent."""
    async with db.execute("SELECT id, deadline_parsed, deadline_raw, raw_text FROM opportunities "
                          "WHERE deadline_kind IS NULL") as cur:
        rows = await cur.fetchall()
    for row in rows:
        kind = deadline_kind(row["deadline_parsed"], row["deadline_raw"], row["raw_text"])
        await db.execute("UPDATE opportunities SET deadline_kind = ? WHERE id = ?", (kind, row["id"]))
    return len(rows)


# Still open (SQL, alias o): a deadline today or later, or a rolling post stored in the last ROLLING_DAYS.
# No deadline stated ('none') = not open: reminders, ads and follow-ups don't show as open forever.
OPEN_SQL = ("(o.deadline_parsed >= :today OR (o.deadline_parsed IS NULL AND o.deadline_kind = 'rolling' "
            "AND o.created_at >= :rolling_since))")


def _open_params(today: date) -> dict:
    return {"today": today.isoformat(), "rolling_since": (today - timedelta(days=ROLLING_DAYS)).isoformat()}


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
                is_opportunity, raw_text, deadline_kind
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                opp.is_opportunity, raw_text, deadline_kind(opp.deadline_parsed, opp.deadline_raw, raw_text),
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
  AND (:include_closed OR {open_sql})
  AND ({keyword_clause})
  AND (:before IS NULL OR (o.deadline_parsed IS NOT NULL AND substr(o.deadline_parsed, 1, 10) <= :before))
  AND (:after IS NULL OR (o.deadline_parsed IS NOT NULL AND substr(o.deadline_parsed, 1, 10) >= :after))
ORDER BY CASE WHEN :before IS NOT NULL OR :after IS NOT NULL THEN o.deadline_parsed END,
         lm.relevance_score DESC, o.deadline_parsed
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
    channel: str | None = None, include_closed: bool = False,
    deadline_before: str | None = None, deadline_after: str | None = None,
) -> list[dict]:
    """Opportunities matching ANY keyword (case-insensitive) in title/summary/fields/etc.,
    scored >= min_score for this user, not dismissed, best score first. Empty query = no keyword filter.
    channel (e.g. '@EduGrandsUz', case-insensitive) limits results to posts from that channel.
    Only still-open posts (OPEN_SQL: deadline not passed, or rolling and recent; no deadline stated = not
    open) unless include_closed. deadline_before / deadline_after (ISO dates, inclusive): only posts with
    a set deadline in that range (no-deadline and rolling posts left out), soonest deadline first."""
    params: dict = {"user_id": user_id, "type": type, "min_score": min_score, "limit": limit,
                    "channel": normalize_channel(channel), "include_closed": int(bool(include_closed)),
                    "before": deadline_before, "after": deadline_after,
                    **_open_params(date.today())}
    clauses = []
    for i, term in enumerate(search_terms(query)):
        params[f"t{i}"] = f"%{term}%"
        clauses.append("(" + " OR ".join(f"{col} LIKE :t{i}" for col in SEARCH_COLUMNS) + ")")
    sql = SEARCH_SQL.format(keyword_clause=" OR ".join(clauses) or "1 = 1", open_sql=OPEN_SQL)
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
                             channel_username: str | None = None, message_id: int | None = None,
                             explore: bool = False) -> bool:
    """Reserve the right to notify this user about this opportunity. True = go ahead and send;
    False = already notified (a repost, a re-scan, or the live monitor and a backfill racing).
    Call release_notification() if sending then fails, so it can be retried later."""
    async with _connect() as db:
        cur = await db.execute(
            """
            INSERT INTO notifications (opportunity_id, user_id, match_result_id, source, channel_username, message_id,
                                       explore)
            VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING
            """,
            (opportunity_id, user_id, match_result_id, source, channel_username, message_id, int(explore)),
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
    'saved', 'applied' or 'dismissed' (with a reason). 'Seen it already' dismissals are left out: they say nothing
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
              AND (a.action IN ('saved', 'applied')
                   OR (a.action = 'dismissed' AND COALESCE(a.notes, '') != 'reason:known'))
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


LEARNED_PREFIX = "Learned: "  # notes written by learning.py (level 2)


async def delete_memory(user_id: str, memory_id: int) -> bool:
    """Delete a note. A deleted "Learned:" note is remembered as rejected, so learning never re-adds it."""
    async with _connect() as db:
        async with db.execute("SELECT text FROM user_memories WHERE id = ? AND user_id = ?", (memory_id, user_id)) as cur:
            row = await cur.fetchone()
        if row is None:
            return False
        await db.execute("DELETE FROM user_memories WHERE id = ? AND user_id = ?", (memory_id, user_id))
        if row["text"].startswith(LEARNED_PREFIX):
            await db.execute("INSERT INTO learned_rejected (user_id, text) VALUES (?, ?) ON CONFLICT DO NOTHING",
                             (user_id, row["text"].removeprefix(LEARNED_PREFIX)))
        await db.commit()
        return True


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


def _norm_text(text: str) -> str:
    """Letters and digits only, lowercase: forwarded/quoted text vs the stored raw_text (which has hidden
    link URLs made visible, "Havola (https://...)") still share their plain lines."""
    return re.sub(r"[\W_]+", "", text.lower())


QUOTE_LINES = 6        # first long lines of the quoted post that are compared
QUOTE_LINE_MIN = 15    # normalised chars for a line to count (skips "🔗", "@Channel", short labels)
QUOTE_SCAN_LIMIT = 3000  # newest stored posts searched when the channel is unknown


async def find_opportunity_by_text(text: str, channel: str | None = None) -> dict | None:
    """The stored post a quoted/forwarded channel post is (id, title, is_opportunity), or None. Looked up
    in code so the agent never has to guess an ID. Match: of the quote's first long lines, at least
    min(2, n) appear in the stored text; the post with most matching lines wins (newest on a tie)."""
    lines = [n for n in (_norm_text(line) for line in text.splitlines()) if len(n) >= QUOTE_LINE_MIN][:QUOTE_LINES]
    if not lines:
        return None
    sql = "SELECT id, title, type, is_opportunity, raw_text FROM opportunities WHERE raw_text IS NOT NULL "
    args: tuple = ()
    if channel:
        sql += "AND source_channel = ? COLLATE NOCASE "
        args = (normalize_channel(channel),)
    sql += f"ORDER BY id DESC LIMIT {QUOTE_SCAN_LIMIT}"
    async with _connect() as db:
        async with db.execute(sql, args) as cur:
            rows = await cur.fetchall()
    need, best, best_hits = min(2, len(lines)), None, 0
    for row in rows:
        stored = _norm_text(row["raw_text"])
        hits = sum(line in stored for line in lines)
        # a tie goes to the longer text: a whole list post beats the excerpt of one of its items
        if hits >= need and (hits > best_hits or (hits == best_hits and len(row["raw_text"]) > len(best["raw_text"]))):
            best, best_hits = row, hits
    if best is None:
        return None
    return {"id": best["id"], "title": best["title"], "type": best["type"],
            "is_opportunity": bool(best["is_opportunity"])}


SAME_ITEM_SCAN = 400  # newest stored posts of the channel compared with a list item
TITLE_STOPWORDS = {"the", "of", "and", "for", "in", "on", "a", "an", "to", "at", "program", "programme",
                   "programs", "dasturi", "dastur", "uchun", "va"}


def _norm_url(url: str | None) -> str:
    return re.sub(r"^https?://(www\.)?", "", (url or "").strip().lower()).rstrip("/")


def title_words(title: str) -> set[str]:
    """Meaningful words of a title: lowercase, no years/numbers, no filler, plural 's' dropped."""
    words = re.findall(r"[^\W\d_]+", (title or "").lower().replace("'", "").replace("’", ""))
    return {w[:-1] if len(w) > 4 and w.endswith("s") else w for w in words if w not in TITLE_STOPWORDS}


def same_titled(a: str, b: str) -> bool:
    """Every meaningful word of the shorter title is in the longer one (2+ words, covering at least 60%
    of the longer): "Lumiere Research Scholars Winter" = "Lumiere Research Scholar Program: Winter
    Cohort", but "IRA Global Essay Competition" != "Oxford Global Essay Competition"."""
    short, long_ = sorted((title_words(a), title_words(b)), key=len)
    return len(short) >= 2 and short <= long_ and len(short) >= 0.6 * len(long_)


async def find_listed_original(channel: str | None, title: str, apply_url: str | None,
                               before_id: int) -> dict | None:
    """A list post's item that the bot already stored from its own post in the same channel (seen:
    EduGrands' weekly "deadlines this week" list only names programs it posted earlier, with their
    deadlines). Match in code: the same apply_url (not a Telegram link), or the same title by
    `same_titled`. Newest wins, one with a deadline first. None if nothing matches."""
    if not channel:
        return None
    want_url = _norm_url(apply_url)
    async with _connect() as db:
        async with db.execute(
            # only rows with a deadline (date or rolling): a dateless one is no better than the item itself,
            # and items stored dateless by an earlier digest would otherwise be "found" forever
            "SELECT * FROM opportunities WHERE source_channel = ? COLLATE NOCASE AND is_opportunity = 1 AND id < ? "
            "AND COALESCE(deadline_kind, 'date') != 'none' "
            f"ORDER BY id DESC LIMIT {SAME_ITEM_SCAN}", (normalize_channel(channel), before_id)) as cur:
            rows = await cur.fetchall()
    matches = [row for row in rows
               if (want_url and "t.me/" not in want_url and _norm_url(row["apply_url"]) == want_url)
               or same_titled(title, row["title"] or "")]
    if not matches:
        return None
    return _row_to_dict(next((row for row in matches if row["deadline_parsed"]), matches[0]))


async def link_post_items(post_id: int, item_ids: list[int]) -> None:
    async with _connect() as db:
        await db.executemany("INSERT OR IGNORE INTO post_items (post_id, item_id, position) VALUES (?, ?, ?)",
                             [(post_id, item, i) for i, item in enumerate(item_ids) if item != post_id])
        await db.commit()


async def set_post_items(post_id: int, item_ids: list[int]) -> None:
    """Replace a list post's items (an item completed from its own post takes the old item's place)."""
    async with _connect() as db:
        await db.execute("DELETE FROM post_items WHERE post_id = ?", (post_id,))
        await db.executemany("INSERT OR IGNORE INTO post_items (post_id, item_id, position) VALUES (?, ?, ?)",
                             [(post_id, item, i) for i, item in enumerate(item_ids) if item != post_id])
        await db.commit()


async def log_sent(user_id: str, kind: str, count: int = 1) -> None:
    """Count a message the bot sent on its own (best effort: never breaks a send)."""
    try:
        async with _connect() as db:
            await db.execute("INSERT INTO sent_messages (user_id, kind, count) VALUES (?, ?, ?)",
                             (str(user_id), kind, count))
            await db.commit()
    except Exception:
        logging.getLogger(__name__).exception("Couldn't log a sent message")


async def record_setup_step(user_id: str, step: int, step_name: str, finished: bool = False) -> None:
    """/start progress: the step the person was just asked (a new /start starts over)."""
    async with _connect() as db:
        if step == 1:
            await db.execute("DELETE FROM setup_progress WHERE user_id = ?", (user_id,))
        await db.execute(
            "INSERT INTO setup_progress (user_id, step, step_name) VALUES (?, ?, ?) ON CONFLICT(user_id) DO UPDATE "
            "SET step = excluded.step, step_name = excluded.step_name, updated_at = CURRENT_TIMESTAMP",
            (user_id, step, step_name))
        if finished:
            await db.execute("UPDATE setup_progress SET finished_at = CURRENT_TIMESTAMP WHERE user_id = ?", (user_id,))
        await db.commit()


async def get_setting(key: str) -> str | None:
    async with _connect() as db:
        async with db.execute("SELECT value FROM settings WHERE key = ?", (key,)) as cur:
            row = await cur.fetchone()
            return row["value"] if row else None


async def set_setting(key: str, value: str | None) -> None:
    """value None deletes the setting."""
    async with _connect() as db:
        if value is None:
            await db.execute("DELETE FROM settings WHERE key = ?", (key,))
        else:
            await db.execute("INSERT INTO settings (key, value) VALUES (?, ?) "
                             "ON CONFLICT(key) DO UPDATE SET value = excluded.value", (key, value))
        await db.commit()


async def claim_daily_report(day: str) -> bool:
    async with _connect() as db:
        cur = await db.execute("INSERT INTO daily_reports (day) VALUES (?) ON CONFLICT DO NOTHING", (day,))
        await db.commit()
        return cur.rowcount == 1


async def release_daily_report(day: str) -> None:
    async with _connect() as db:
        await db.execute("DELETE FROM daily_reports WHERE day = ?", (day,))
        await db.commit()


async def split_checked(opportunity_id: int) -> bool:
    async with _connect() as db:
        async with db.execute("SELECT 1 FROM split_checks WHERE opportunity_id = ?", (opportunity_id,)) as cur:
            return await cur.fetchone() is not None


async def mark_split_checked(opportunity_id: int) -> None:
    async with _connect() as db:
        await db.execute("INSERT OR IGNORE INTO split_checks (opportunity_id) VALUES (?)", (opportunity_id,))
        await db.commit()


async def set_raw_text(opportunity_id: int, raw_text: str) -> None:
    """An old single-opportunity row of a list post gets its own lines as raw_text, so the full post text
    can become the list post's row (raw_text is the dedup / lookup key)."""
    async with _connect() as db:
        await db.execute("UPDATE opportunities SET raw_text = ? WHERE id = ?", (raw_text, opportunity_id))
        await db.commit()


async def get_post_items(post_id: int) -> list[dict]:
    """The opportunities a list post was split into (full rows, in the post's order); [] for a normal post."""
    async with _connect() as db:
        async with db.execute("SELECT o.* FROM post_items p JOIN opportunities o ON o.id = p.item_id "
                              "WHERE p.post_id = ? ORDER BY p.position", (post_id,)) as cur:
            return [_row_to_dict(row) for row in await cur.fetchall()]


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


# ---------------------------------------------------------------- weekly digest

DIGEST_DEFAULT_WEEKDAY = 6  # Sunday


async def all_user_ids() -> list[str]:
    async with _connect() as db:
        async with db.execute("SELECT user_id FROM user_profiles ORDER BY user_id") as cur:
            return [row["user_id"] for row in await cur.fetchall()]


async def get_digest_settings(user_id: str) -> dict:
    """{weekday, enabled, last_sent}; defaults (Sunday, on) if the user never changed them."""
    async with _connect() as db:
        async with db.execute("SELECT weekday, enabled, last_sent FROM digest_settings WHERE user_id = ?",
                              (user_id,)) as cur:
            row = await cur.fetchone()
    if row is None:
        return {"weekday": DIGEST_DEFAULT_WEEKDAY, "enabled": True, "last_sent": None}
    return {"weekday": row["weekday"], "enabled": bool(row["enabled"]), "last_sent": row["last_sent"]}


async def set_digest_settings(user_id: str, enabled: bool | None = None, weekday: int | None = None) -> dict:
    current = await get_digest_settings(user_id)
    enabled = current["enabled"] if enabled is None else bool(enabled)
    weekday = current["weekday"] if weekday is None else int(weekday)
    async with _connect() as db:
        await db.execute(
            """
            INSERT INTO digest_settings (user_id, weekday, enabled) VALUES (?, ?, ?)
            ON CONFLICT (user_id) DO UPDATE SET weekday = excluded.weekday, enabled = excluded.enabled
            """,
            (user_id, weekday, int(enabled)),
        )
        await db.commit()
    return await get_digest_settings(user_id)


async def claim_digest(user_id: str, due: date, today: date) -> bool:
    """Reserve this week's digest (due = the scheduled day). False = already sent since `due`."""
    async with _connect() as db:
        await db.execute("INSERT INTO digest_settings (user_id) VALUES (?) ON CONFLICT DO NOTHING", (user_id,))
        cur = await db.execute(
            "UPDATE digest_settings SET last_sent = ? WHERE user_id = ? AND (last_sent IS NULL OR last_sent < ?)",
            (today.isoformat(), user_id, due.isoformat()),
        )
        await db.commit()
        return cur.rowcount == 1


async def release_digest(user_id: str, previous: str | None) -> None:
    """Undo a claim after a failed send (network), so the next check retries."""
    async with _connect() as db:
        await db.execute("UPDATE digest_settings SET last_sent = ? WHERE user_id = ?", (previous, user_id))
        await db.commit()


async def undecided_notified(user_id: str, days: int, today: date) -> list[dict]:
    """Opportunities this user was notified about in the last `days` days and hasn't saved, dismissed
    or applied to, still open (deadline today or later, or none). Soonest deadline first."""
    async with _connect() as db:
        async with db.execute(
            """
            SELECT o.id, o.title, o.deadline_raw, o.deadline_parsed, o.apply_url, n.created_at AS notified_at
            FROM notifications n JOIN opportunities o ON o.id = n.opportunity_id
            WHERE n.user_id = :user_id AND n.created_at >= datetime('now', :since)
              AND NOT EXISTS (SELECT 1 FROM user_actions a WHERE a.opportunity_id = o.id AND a.user_id = n.user_id)
              AND """ + OPEN_SQL + """
            ORDER BY o.deadline_parsed IS NULL, o.deadline_parsed, n.created_at DESC
            """,
            {"user_id": user_id, "since": f"-{int(days)} days", **_open_params(today)},
        ) as cur:
            return [_row_to_dict(row) for row in await cur.fetchall()]


async def acted_on(user_id: str) -> list[dict]:
    """Opportunities this user saved, dismissed or applied to (any time): id, title, apply_url."""
    async with _connect() as db:
        async with db.execute(
            """
            SELECT DISTINCT o.id, o.title, o.apply_url FROM user_actions a JOIN opportunities o ON o.id = a.opportunity_id
            WHERE a.user_id = ?
            """,
            (user_id,),
        ) as cur:
            return [_row_to_dict(row) for row in await cur.fetchall()]


# ---------------------------------------------------------------- learning (learning.py)


async def get_learning_state(user_id: str) -> dict:
    async with _connect() as db:
        async with db.execute("SELECT threshold, updated_at, feedback_count FROM learning_state WHERE user_id = ?",
                              (user_id,)) as cur:
            row = await cur.fetchone()
    return dict(row) if row else {"threshold": None, "updated_at": None, "feedback_count": None}


async def save_learning_state(user_id: str, threshold: int | None, feedback_count: int) -> None:
    async with _connect() as db:
        await db.execute(
            """
            INSERT INTO learning_state (user_id, threshold, updated_at, feedback_count)
            VALUES (?, ?, CURRENT_TIMESTAMP, ?)
            ON CONFLICT (user_id) DO UPDATE SET threshold = excluded.threshold, updated_at = CURRENT_TIMESTAMP,
                                                feedback_count = excluded.feedback_count
            """,
            (user_id, threshold, feedback_count),
        )
        await db.commit()


async def rejected_learned(user_id: str) -> list[str]:
    async with _connect() as db:
        async with db.execute("SELECT text FROM learned_rejected WHERE user_id = ?", (user_id,)) as cur:
            return [row["text"] for row in await cur.fetchall()]


async def replace_learned_notes(user_id: str, notes: list[str]) -> None:
    """The weekly level-2 refresh: old "Learned:" notes out, the new ones in (the user's own notes stay)."""
    async with _connect() as db:
        await db.execute("DELETE FROM user_memories WHERE user_id = ? AND text LIKE ?", (user_id, LEARNED_PREFIX + "%"))
        for note in notes:
            await db.execute("INSERT INTO user_memories (user_id, text) VALUES (?, ?)", (user_id, LEARNED_PREFIX + note))
        await db.commit()


async def notified_decisions(user_id: str) -> list[dict]:
    """Every notification for this user with the score it was sent at, whether it was a bandit
    (explore) pick, and the user's latest decision on it (saved/applied/dismissed + reason, or None)."""
    async with _connect() as db:
        async with db.execute(
            """
            SELECT n.opportunity_id, COALESCE(n.explore, 0) AS explore,
                   COALESCE(m.relevance_score, (SELECT relevance_score FROM match_results
                                                WHERE opportunity_id = n.opportunity_id AND user_id = n.user_id
                                                ORDER BY id DESC LIMIT 1)) AS score,
                   (SELECT action FROM user_actions WHERE opportunity_id = n.opportunity_id AND user_id = n.user_id
                    ORDER BY id DESC LIMIT 1) AS action,
                   (SELECT notes FROM user_actions WHERE opportunity_id = n.opportunity_id AND user_id = n.user_id
                    ORDER BY id DESC LIMIT 1) AS notes
            FROM notifications n LEFT JOIN match_results m ON m.id = n.match_result_id
            WHERE n.user_id = ?
            """,
            (user_id,),
        ) as cur:
            return [dict(row) for row in await cur.fetchall()]


async def explored_today(user_id: str) -> bool:
    async with _connect() as db:
        async with db.execute(
            "SELECT 1 FROM notifications WHERE user_id = ? AND explore = 1 AND date(created_at) = date('now')",
            (user_id,),
        ) as cur:
            return await cur.fetchone() is not None


# ---------------------------------------------------------------- notification pause (pause.py)


async def set_pause(user_id: str, until: date | None = None) -> None:
    """Pause (or change the end of an existing pause; `since` stays the original start)."""
    async with _connect() as db:
        await db.execute(
            "INSERT INTO notification_pause (user_id, until) VALUES (?, ?) "
            "ON CONFLICT (user_id) DO UPDATE SET until = excluded.until",
            (user_id, until.isoformat() if until else None),
        )
        await db.commit()


async def get_pause(user_id: str) -> dict | None:
    async with _connect() as db:
        async with db.execute("SELECT * FROM notification_pause WHERE user_id = ?", (user_id,)) as cur:
            row = await cur.fetchone()
            return dict(row) if row else None


async def is_paused(user_id: str, today: date) -> bool:
    """Paused now: a pause row whose end day (if any) hasn't come yet."""
    pause = await get_pause(user_id)
    return pause is not None and (pause["until"] is None or today.isoformat() < str(pause["until"]))


async def clear_pause(user_id: str) -> bool:
    """End the pause. False = there was none."""
    async with _connect() as db:
        cur = await db.execute("DELETE FROM notification_pause WHERE user_id = ?", (user_id,))
        await db.commit()
        return cur.rowcount == 1


async def ended_pauses(today: date) -> list[str]:
    """Users whose pause reached its end day (resumed automatically by pause.resume_ended)."""
    async with _connect() as db:
        async with db.execute("SELECT user_id FROM notification_pause WHERE until IS NOT NULL AND until <= ?",
                              (today.isoformat(),)) as cur:
            return [row["user_id"] for row in await cur.fetchall()]


async def hold_notification(opportunity_id: int, user_id: str, match_result_id: int | None, source: str,
                            channel_username: str | None = None, message_id: int | None = None) -> None:
    async with _connect() as db:
        await db.execute(
            """
            INSERT INTO held_notifications (opportunity_id, user_id, match_result_id, source, channel_username,
                                            message_id)
            VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING
            """,
            (opportunity_id, user_id, match_result_id, source, channel_username, message_id),
        )
        await db.commit()


async def take_held(user_id: str) -> list[dict]:
    """The held matches (with title/deadline/link), removed from the table."""
    async with _connect() as db:
        async with db.execute(
            """
            SELECT h.*, o.id, o.title, o.deadline_parsed, o.deadline_raw, o.apply_url
            FROM held_notifications h JOIN opportunities o ON o.id = h.opportunity_id
            WHERE h.user_id = ? ORDER BY h.held_at
            """,
            (user_id,),
        ) as cur:
            rows = [dict(r) for r in await cur.fetchall()]
        await db.execute("DELETE FROM held_notifications WHERE user_id = ?", (user_id,))
        await db.commit()
    return rows


# ---------------------------------------------------------------- feedback (/feedback)


async def add_feedback(text: str, user_id: str | None = None, name: str | None = None) -> int:
    """user_id/name None = anonymous (nothing stored that identifies the sender)."""
    async with _connect() as db:
        cur = await db.execute("INSERT INTO feedback (user_id, name, text) VALUES (?, ?, ?)", (user_id, name, text))
        await db.commit()
        return cur.lastrowid


async def recent_feedback(limit: int = 20) -> list[dict]:
    async with _connect() as db:
        async with db.execute("SELECT * FROM feedback ORDER BY id DESC LIMIT ?", (limit,)) as cur:
            return [dict(r) for r in await cur.fetchall()]


# ---------------------------------------------------------------- invite link, /deletemydata, /stats


async def add_invited(user_id: str) -> None:
    async with _connect() as db:
        await db.execute("INSERT INTO invited_users (user_id) VALUES (?) ON CONFLICT DO NOTHING", (user_id,))
        await db.commit()


async def invited_user_ids() -> set[int]:
    async with _connect() as db:
        async with db.execute("SELECT user_id FROM invited_users") as cur:
            return {int(r["user_id"]) for r in await cur.fetchall() if str(r["user_id"]).lstrip("-").isdigit()}


# Every table with a user's own data (opportunities, embeddings, eligibility_checks and channel_progress
# are shared/public: no user in them). Anonymous feedback has no user_id, so it can't be (and isn't) found.
# Order matters: notifications point at match_results (foreign key), so they go first. Seen 2026-12-30:
# /deletemydata failed with "FOREIGN KEY constraint failed" for anyone who had ever been notified.
USER_TABLES = ("notifications", "held_notifications", "match_results", "user_actions", "interaction_events",
               "chat_messages", "reminders", "user_memories", "digest_settings", "learning_state", "learned_rejected",
               "monitored_channels", "notification_pause", "feedback", "invited_users", "channel_nudges", "setup_progress",
               "sent_messages",
               "user_profiles")


async def delete_user_data(user_id: str) -> dict[str, int]:
    """/deletemydata: remove everything stored about this user, in one transaction. Rows deleted per table."""
    deleted = {}
    async with _connect() as db:
        for table in USER_TABLES:
            cur = await db.execute(f"DELETE FROM {table} WHERE user_id = ?", (user_id,))
            deleted[table] = cur.rowcount
        # usage counts stay (they're the bot's own costs), but without this user's id
        cur = await db.execute(
            "UPDATE gemini_calls SET users = TRIM(REPLACE(',' || users || ',', ',' || ? || ',', ','), ',') "
            "WHERE ',' || users || ',' LIKE '%,' || ? || ',%'", (user_id, user_id))
        deleted["gemini_calls (id removed)"] = cur.rowcount
        await db.commit()
    return deleted


async def usage_stats(days: int = 7) -> dict:
    """/stats (owner): totals and per-user activity. per_user rows carry user_id for joining with
    gemini_usage(); /stats never displays it (users are numbered by join order)."""
    since = f"-{days} days"
    async with _connect() as db:
        async def one(sql: str, params=()):
            async with db.execute(sql, params) as cur:
                row = await cur.fetchone()
                return row[0] if row else 0

        totals = {
            "users": await one("SELECT COUNT(*) FROM user_profiles"),
            "joined": await one("SELECT COUNT(*) FROM user_profiles WHERE created_at >= datetime('now', ?)", (since,)),
            "active": await one(
                "SELECT COUNT(DISTINCT user_id) FROM (SELECT user_id, created_at FROM chat_messages WHERE role = 'user' "
                "UNION ALL SELECT user_id, created_at FROM user_actions "
                "UNION ALL SELECT user_id, created_at FROM interaction_events) WHERE created_at >= datetime('now', ?)",
                (since,)),
            "notified": await one("SELECT COUNT(*) FROM notifications WHERE created_at >= datetime('now', ?)", (since,)),
            "feedback": await one("SELECT COUNT(*) FROM feedback WHERE created_at >= datetime('now', ?)", (since,)),
        }
        for action in ("saved", "applied", "dismissed"):
            totals[action] = await one("SELECT COUNT(*) FROM user_actions WHERE action = ? AND created_at >= datetime('now', ?)",
                                       (action, since))
        async with db.execute(
            """
            SELECT p.user_id, p.created_at AS joined,
                   (SELECT COUNT(*) FROM monitored_channels c WHERE c.user_id = p.user_id) AS channels,
                   (SELECT COUNT(*) FROM notifications n WHERE n.user_id = p.user_id) AS notified,
                   (SELECT COUNT(*) FROM user_actions a WHERE a.user_id = p.user_id AND a.action = 'saved') AS saved,
                   (SELECT COUNT(*) FROM user_actions a WHERE a.user_id = p.user_id AND a.action = 'applied') AS applied,
                   (SELECT COUNT(*) FROM user_actions a WHERE a.user_id = p.user_id) AS taps,
                   (SELECT COUNT(*) FROM interaction_events e WHERE e.user_id = p.user_id) AS details,
                   (SELECT COUNT(*) FROM chat_messages m WHERE m.user_id = p.user_id AND m.role = 'user') AS messages,
                   (SELECT MAX(t) FROM (SELECT MAX(created_at) AS t FROM chat_messages WHERE user_id = p.user_id
                                        UNION ALL SELECT MAX(created_at) FROM user_actions WHERE user_id = p.user_id
                                        UNION ALL SELECT MAX(created_at) FROM interaction_events WHERE user_id = p.user_id))
                       AS last_active
            FROM user_profiles p ORDER BY p.created_at
            """
        ) as cur:
            users = [dict(r) for r in await cur.fetchall()]
    return {"days": days, **totals, "per_user": users}


async def users_without_channels(min_hours: int = 24) -> list[str]:
    """Set up at least `min_hours` ago, still no channel, and not reminded yet (channel_nudges)."""
    async with _connect() as db:
        async with db.execute(
            """
            SELECT p.user_id FROM user_profiles p
            WHERE p.created_at <= datetime('now', ?)
              AND NOT EXISTS (SELECT 1 FROM monitored_channels c WHERE c.user_id = p.user_id)
              AND NOT EXISTS (SELECT 1 FROM channel_nudges n WHERE n.user_id = p.user_id)
            """,
            (f"-{min_hours} hours",),
        ) as cur:
            return [r["user_id"] for r in await cur.fetchall()]


async def claim_channel_nudge(user_id: str) -> bool:
    async with _connect() as db:
        cur = await db.execute("INSERT INTO channel_nudges (user_id) VALUES (?) ON CONFLICT DO NOTHING", (user_id,))
        await db.commit()
        return cur.rowcount == 1


async def release_channel_nudge(user_id: str) -> None:
    async with _connect() as db:
        await db.execute("DELETE FROM channel_nudges WHERE user_id = ?", (user_id,))
        await db.commit()


# ---------------------------------------------------------------- Gemini usage (/stats)


async def record_gemini_call(purpose: str, model: str, status: int, users: list[str],
                             input_tokens: int | None, output_tokens: int | None) -> None:
    async with _connect() as db:
        await db.execute(
            "INSERT INTO gemini_calls (purpose, model, status, users, input_tokens, output_tokens) VALUES (?, ?, ?, ?, ?, ?)",
            (purpose, model, status, ",".join(users), input_tokens, output_tokens),
        )
        if random.random() < 0.02:  # now and then: keep 90 days
            await db.execute("DELETE FROM gemini_calls WHERE at < datetime('now', '-90 days')")
        await db.commit()


async def gemini_usage(days: int = 7) -> dict:
    """Totals for the last `days` days + per-user shares (a call serving n users counts 1/n for each)."""
    async with _connect() as db:
        async with db.execute(
            "SELECT date(at) AS day, purpose, status, users, input_tokens, output_tokens FROM gemini_calls "
            "WHERE at >= datetime('now', ?)", (f"-{days} days",)
        ) as cur:
            rows = [dict(r) for r in await cur.fetchall()]
    ok = [r for r in rows if r["status"] == 200]
    today = date.today().isoformat()  # (SQLite's date(at) is UTC; close enough for a daily count)
    per_user: dict[str, float] = {}
    for r in ok:
        users = [u for u in (r["users"] or "").split(",") if u]
        for u in users:
            per_user[u] = per_user.get(u, 0) + 1 / len(users)
    by_purpose: dict[str, int] = {}
    for r in ok:
        by_purpose[r["purpose"]] = by_purpose.get(r["purpose"], 0) + 1
    by_day: dict[str, int] = {}
    for r in ok:
        by_day[r["day"]] = by_day.get(r["day"], 0) + 1
    return {
        "days": days,
        "calls": len(ok),
        "today": sum(1 for r in ok if r["day"] == today),
        "busiest_day": max(by_day.values(), default=0),
        "rate_limited": sum(1 for r in rows if r["status"] == 429),
        "rate_limited_today": sum(1 for r in rows if r["status"] == 429 and r["day"] == today),
        "failed": sum(1 for r in rows if r["status"] not in (200, 429)),
        "input_tokens": sum(r["input_tokens"] or 0 for r in ok),
        "output_tokens": sum(r["output_tokens"] or 0 for r in ok),
        "by_purpose": dict(sorted(by_purpose.items(), key=lambda kv: -kv[1])),
        "shared": sum(1 for r in ok if not r["users"]),
        "per_user": per_user,
    }
