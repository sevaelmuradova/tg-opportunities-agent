"""Read-only product analytics for the owner: the private dashboard (dashboard.py) and the daily stats
line (reminders.run_forever -> send_daily_report). No Gemini calls, no writes except the daily-report
bookkeeping. Users are numbered by join order; no names or Telegram ids leave this module.

Days are LOCAL days (SQLite 'localtime' = the server's timezone, Asia/Tashkent): timestamps are stored UTC.
"""
import json
import logging
from datetime import date, datetime, timedelta

import db

logger = logging.getLogger(__name__)

import re

# Funding of a post, read in code from what extraction stored (benefits, funding_details, fee, summary).
_FULLY = re.compile(r"fully[\s-]*funded|full(y)?\s+(scholarship|funding|grant)|all expenses|all costs covered"
                    r"|to['‘’`]?liq\s+(moliyalashtir|grant|qoplan)|to['‘’`]?liq\s+homiylik|barcha xarajat"
                    r"|полностью\s+(финанс|оплач|покрыв)|полное\s+финансирование|все расходы|fully covered", re.I)
_PARTLY = re.compile(r"partial(ly)?\s+(funded|scholarship|funding)|partly funded|tuition (waiver|discount)|discount"
                     r"|scholarships? (are |is )?available|stipend|qisman|chegirma|частичн|скидк|стипенди", re.I)
_PAID = re.compile(r"\$\s?\d|\d\s?(usd|eur|€|\$)|tuition|program fee|participation fee|registration fee|self[\s-]funded"
                   r"|pullik|to['‘’`]?lov|so['‘’`]?m\b|платн|стоимост|взнос|оплат", re.I)
_FREE = re.compile(r"\bfree\b|bepul|бесплатн", re.I)


def funding_kind(row: dict) -> str:
    text = " ".join(str(row.get(k) or "") for k in ("benefits", "funding_details", "application_fee", "summary"))
    if _FULLY.search(text):
        return "fully funded"
    if _PARTLY.search(text):
        return "partly funded"
    if _PAID.search(text):
        return "paid"
    if _FREE.search(text):
        return "free (no funding needed)"
    return "not stated"


OUTCOMES = ("applied", "saved", "dismissed", "opened", "no reaction")  # strongest first
SCORE_BANDS = ((80, "80+"), (70, "70-79"), (60, "60-69"), (50, "50-59"), (0, "<50"))


async def _rows(sql: str, params=()) -> list[dict]:
    async with db._connect() as conn:
        async with conn.execute(sql, params) as cur:
            return [dict(r) for r in await cur.fetchall()]


def _outcome(actions: list[str], opened: bool) -> str:
    """What the user did with one notification. 'applied' anywhere wins; else their latest of
    saved/dismissed (a save undone by a dismiss = dismissed); else Details opened; else nothing."""
    if "applied" in actions:
        return "applied"
    decided = [a for a in actions if a in ("saved", "dismissed")]
    if decided:
        return decided[-1]
    return "opened" if opened else "no reaction"


def _band(score) -> str:
    if score is None:
        return "unknown"
    return next(label for low, label in SCORE_BANDS if score >= low)


def _rate(part: int, whole: int) -> float:
    return round(part / whole, 3) if whole else 0.0


async def notification_outcomes(days: int) -> list[dict]:
    """One row per notification sent in the last `days` days, with its match and what the user did."""
    since = f"-{days} days"
    rows = await _rows(
        """
        SELECT n.user_id, n.opportunity_id, date(n.created_at, 'localtime') AS day, n.source,
               COALESCE(n.channel_username, o.source_channel) AS channel, COALESCE(n.explore, 0) AS explore,
               COALESCE(m.fit_score, m.relevance_score) AS score, m.eligibility, o.type, o.deadline_kind,
               o.benefits, o.funding_details, o.application_fee, o.summary
        FROM notifications n
        LEFT JOIN match_results m ON m.id = n.match_result_id
        LEFT JOIN opportunities o ON o.id = n.opportunity_id
        WHERE n.created_at >= datetime('now', ?)
        """, (since,))
    actions: dict[tuple, list[str]] = {}
    for a in await _rows("SELECT user_id, opportunity_id, action FROM user_actions ORDER BY id"):
        actions.setdefault((str(a["user_id"]), a["opportunity_id"]), []).append(a["action"])
    opened = {(str(e["user_id"]), e["opportunity_id"])
              for e in await _rows("SELECT DISTINCT user_id, opportunity_id FROM interaction_events")}
    for r in rows:
        key = (str(r["user_id"]), r["opportunity_id"])
        r["outcome"] = _outcome(actions.get(key, []), key in opened)
        r["band"] = _band(r["score"])
        r["funding"] = funding_kind(r)
        for k in ("benefits", "funding_details", "application_fee", "summary"):
            r.pop(k, None)  # (only needed for the funding kind)
    return rows


def _group(rows: list[dict], key) -> list[dict]:
    """Outcome counts per group, biggest group first."""
    groups: dict = {}
    for r in rows:
        g = groups.setdefault(key(r), {o: 0 for o in OUTCOMES})
        g[r["outcome"]] += 1
    out = []
    for name, counts in groups.items():
        total = sum(counts.values())
        out.append({"name": name if name is not None else "unknown", "notified": total, **counts,
                    "save_rate": _rate(counts["saved"] + counts["applied"], total),
                    "dismiss_rate": _rate(counts["dismissed"], total),
                    "silent_rate": _rate(counts["no reaction"], total)})
    return sorted(out, key=lambda g: -g["notified"])


async def funnel() -> list[dict]:
    """Where people drop out, all time: each step = how many users reached it."""
    users = await _rows(
        """
        SELECT u.user_id,
               EXISTS (SELECT 1 FROM user_profiles p WHERE p.user_id = u.user_id) AS profile,
               (SELECT COUNT(*) FROM monitored_channels c WHERE c.user_id = u.user_id) AS channels,
               (SELECT COUNT(*) FROM notifications n WHERE n.user_id = u.user_id) AS notified,
               (SELECT COUNT(*) FROM user_actions a WHERE a.user_id = u.user_id) +
               (SELECT COUNT(*) FROM interaction_events e WHERE e.user_id = u.user_id) AS reactions,
               (SELECT COUNT(*) FROM user_actions a WHERE a.user_id = u.user_id AND a.action = 'saved') AS saved,
               (SELECT COUNT(*) FROM user_actions a WHERE a.user_id = u.user_id AND a.action = 'applied') AS applied,
               (SELECT COUNT(*) FROM chat_messages m WHERE m.user_id = u.user_id AND m.role = 'user') AS messages,
               (SELECT MIN(t) FROM (SELECT created_at AS t FROM user_profiles WHERE user_id = u.user_id
                                    UNION ALL SELECT joined_at FROM invited_users WHERE user_id = u.user_id)) AS joined,
               (SELECT MAX(t) FROM (SELECT MAX(created_at) AS t FROM chat_messages WHERE user_id = u.user_id AND role = 'user'
                                    UNION ALL SELECT MAX(created_at) FROM user_actions WHERE user_id = u.user_id
                                    UNION ALL SELECT MAX(created_at) FROM interaction_events WHERE user_id = u.user_id))
                   AS last_active
        FROM (SELECT user_id FROM user_profiles UNION SELECT user_id FROM invited_users) u
        """)
    week_ago = (datetime.utcnow() - timedelta(days=7)).strftime("%Y-%m-%d %H:%M:%S")  # stored times are UTC
    old = [u for u in users if u["joined"] and u["joined"] <= week_ago]
    # Cumulative: a step counts only users who also passed every step before it (someone can save from
    # chat without a notification, or remove their channels later; that must not make a step grow).
    conditions = [
        ("opened the bot (invite link or setup)", lambda u: True),
        ("finished the profile (/start)", lambda u: u["profile"]),
        ("added ≥ 1 channel (ever got one)", lambda u: u["channels"] or u["notified"]),
        ("got ≥ 1 notification", lambda u: u["notified"]),
        ("reacted ≥ once (button / Details)", lambda u: u["reactions"]),
        ("saved ≥ 1", lambda u: u["saved"] or u["applied"]),
        ("applied ≥ 1", lambda u: u["applied"]),
    ]
    steps, remaining = [], users
    for name, ok in conditions:
        remaining = [u for u in remaining if ok(u)]
        steps.append((name, len(remaining)))
    return [{"step": s, "users": n} for s, n in steps] + [{
        "step": f"joined > 7 days ago and active in the last 7 days ({len(old)} joined that early)",
        "users": sum(1 for u in old if u["last_active"] and u["last_active"] >= week_ago)}]


SENT_KINDS = ("notification", "scan_summary", "reminder", "digest", "nudge", "pause", "setup_reminder")


async def sent_messages(days: int) -> dict:
    """Telegram messages the bot sent on its own (sent_messages, logged since 2026-12-31): per day and
    kind, and per user (total, the busiest day). A notification is 2 messages (the post + the line under it)."""
    rows = await _rows("SELECT user_id, kind, date(created_at, 'localtime') AS day, SUM(count) AS n FROM sent_messages "
                       "WHERE created_at >= datetime('now', ?) GROUP BY user_id, kind, day", (f"-{days} days",))
    per_user: dict[str, dict] = {}
    for r in rows:
        u = per_user.setdefault(str(r["user_id"]), {"total": 0, "by_day": {}})
        u["total"] += r["n"]
        u["by_day"][r["day"]] = u["by_day"].get(r["day"], 0) + r["n"]
    user_days = [n for u in per_user.values() for n in u["by_day"].values()]
    busiest = max(((n, d) for u in per_user.values() for d, n in u["by_day"].items()), default=(0, None))
    today = date.today()
    daily = []
    for k in range(days - 1, -1, -1):
        d = (today - timedelta(days=k)).isoformat()
        daily.append({"day": d, **{kind: sum(r["n"] for r in rows if r["day"] == d and r["kind"] == kind)
                                   for kind in SENT_KINDS}})
    return {
        "total": sum(r["n"] for r in rows),
        "by_kind": {kind: sum(r["n"] for r in rows if r["kind"] == kind) for kind in SENT_KINDS},
        "avg_per_user_day": round(sum(user_days) / len(user_days), 1) if user_days else 0,
        "max_user_day": busiest[0], "max_user_day_date": busiest[1],
        "daily": daily,
        "per_user": {uid: {"total": u["total"], "max_day": max(u["by_day"].values())} for uid, u in per_user.items()},
    }


async def setup_dropoff() -> dict:
    """/start progress (recorded since 2026-12-31): how many started, finished, and where the others
    stopped (the question they were last asked)."""
    rows = await _rows("SELECT step, step_name, finished_at FROM setup_progress")
    stopped: dict[tuple, int] = {}
    for r in rows:
        if not r["finished_at"]:
            key = (r["step"], r["step_name"])
            stopped[key] = stopped.get(key, 0) + 1
    return {"started": len(rows), "finished": sum(1 for r in rows if r["finished_at"]),
            "stopped_at": [{"step": step, "question": name, "users": n} for (step, name), n in sorted(stopped.items())]}


async def countries() -> list[dict]:
    """Users per country (all profiles, all time). Read from each profile's location at query time, so
    profiles saved before country recognition ("sorry, it is uzbekistan", "Tashkent") are counted
    under their country too; anything unrecognised is shown as typed."""
    from matcher import country_name, find_country
    counts: dict[str, int] = {}
    for r in await _rows("SELECT profile_data FROM user_profiles"):
        try:
            typed = str((json.loads(r["profile_data"] or "{}")).get("location") or "").strip()
        except ValueError:
            typed = ""
        found = find_country(typed) if typed else None
        name = country_name(found) if found else (f"not recognised: {typed[:30]}" if typed else "not given")
        counts[name] = counts.get(name, 0) + 1
    return [{"country": c, "users": n} for c, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]


async def per_user(days: int) -> list[dict]:
    """One row per user (numbered by join date, no ids/names) with their stage and outcome mix."""
    outcomes = await notification_outcomes(days)
    usage = await db.usage_stats(days)
    calls = (await db.gemini_usage(days))["per_user"]
    sent = (await sent_messages(days))["per_user"]
    reasons = await _rows(
        "SELECT user_id, notes FROM user_actions WHERE action = 'dismissed' AND notes LIKE 'reason:%' "
        "AND created_at >= datetime('now', ?)", (f"-{days} days",))
    out = []
    for i, u in enumerate(usage["per_user"], 1):
        uid = str(u["user_id"])
        mine = [r for r in outcomes if str(r["user_id"]) == uid]
        counts = {o: sum(1 for r in mine if r["outcome"] == o) for o in OUTCOMES}
        stage = ("removed channels" if not u["channels"] and u["notified"] else "no channel" if not u["channels"]
                 else "no notification yet" if not u["notified"]
                 else "never reacted" if not (u["taps"] or u["details"]) else "reacting")
        top_reason = {}
        for r in reasons:
            if str(r["user_id"]) == uid:
                key = r["notes"].split(":", 1)[1]
                top_reason[key] = top_reason.get(key, 0) + 1
        out.append({"n": i, "joined": str(u["joined"])[:10], "channels": u["channels"], "stage": stage,
                    "notified_all_time": u["notified"], "notified": len(mine), **counts,
                    "save_rate": _rate(counts["saved"] + counts["applied"], len(mine)),
                    "messages": u["messages"], "calls": round(calls.get(uid, 0)),
                    "bot_msgs": sent.get(uid, {}).get("total", 0), "bot_msgs_max_day": sent.get(uid, {}).get("max_day", 0),
                    "dismiss_reasons": top_reason, "last_active": str(u["last_active"] or "")[:10]})
    return out


async def daily(days: int) -> list[dict]:
    """Per local day: users, notifications, reactions, AI calls."""
    since = f"-{days} days"

    async def by_day(sql: str) -> dict[str, int]:
        return {r["day"]: r["n"] for r in await _rows(sql, (since,))}
    new = await by_day("SELECT date(created_at, 'localtime') AS day, COUNT(*) AS n FROM user_profiles "
                       "WHERE created_at >= datetime('now', ?) GROUP BY day")
    active = await by_day(
        "SELECT day, COUNT(DISTINCT user_id) AS n FROM (SELECT user_id, date(created_at, 'localtime') AS day, created_at "
        "FROM chat_messages WHERE role = 'user' UNION ALL SELECT user_id, date(created_at, 'localtime'), created_at "
        "FROM user_actions UNION ALL SELECT user_id, date(created_at, 'localtime'), created_at FROM interaction_events) "
        "WHERE created_at >= datetime('now', ?) GROUP BY day")
    notified = await by_day("SELECT date(created_at, 'localtime') AS day, COUNT(*) AS n FROM notifications "
                            "WHERE created_at >= datetime('now', ?) GROUP BY day")
    acts = await _rows("SELECT date(created_at, 'localtime') AS day, action, COUNT(*) AS n FROM user_actions "
                       "WHERE created_at >= datetime('now', ?) GROUP BY day, action", (since,))
    calls = await _rows("SELECT date(at, 'localtime') AS day, status, COUNT(*) AS n FROM gemini_calls "
                        "WHERE at >= datetime('now', ?) GROUP BY day, status", (since,))
    today = date.today()
    out = []
    for k in range(days - 1, -1, -1):
        d = (today - timedelta(days=k)).isoformat()
        row = {"day": d, "new_users": new.get(d, 0), "active_users": active.get(d, 0), "notified": notified.get(d, 0)}
        for action in ("saved", "dismissed", "applied"):
            row[action] = sum(a["n"] for a in acts if a["day"] == d and a["action"] == action)
        row["ai_ok"] = sum(c["n"] for c in calls if c["day"] == d and c["status"] == 200)
        row["ai_429"] = sum(c["n"] for c in calls if c["day"] == d and c["status"] == 429)
        row["ai_failed"] = sum(c["n"] for c in calls if c["day"] == d and c["status"] not in (200, 429))
        out.append(row)
    return out


async def dismiss_reasons(days: int) -> list[dict]:
    rows = await _rows("SELECT notes FROM user_actions WHERE action = 'dismissed' AND created_at >= datetime('now', ?)",
                       (f"-{days} days",))
    counts: dict[str, int] = {}
    for r in rows:
        notes = r["notes"] or ""
        key = notes.split(":", 1)[1] if notes.startswith("reason:") else "no reason given"
        counts[key] = counts.get(key, 0) + 1
    return [{"reason": k, "count": v} for k, v in sorted(counts.items(), key=lambda kv: -kv[1])]


async def dashboard_data(days: int = 30) -> dict:
    rows = await notification_outcomes(days)
    total = len(rows)
    counts = {o: sum(1 for r in rows if r["outcome"] == o) for o in OUTCOMES}
    usage = await db.usage_stats(7)
    g = await db.gemini_usage(days)
    return {
        "days": days, "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "kpi": {"users": usage["users"], "active_7d": usage["active"], "notified": total, **counts,
                "save_rate": _rate(counts["saved"] + counts["applied"], total),
                "dismiss_rate": _rate(counts["dismissed"], total), "silent_rate": _rate(counts["no reaction"], total),
                "ai_calls": g["calls"], "ai_429": g["rate_limited"], "ai_failed": g["failed"],
                "input_tokens": g["input_tokens"], "output_tokens": g["output_tokens"]},
        "funnel": await funnel(),
        "setup": await setup_dropoff(),
        "countries": await countries(),
        "sent": await sent_messages(days),
        "daily": await daily(days),
        "by_band": sorted(_group(rows, lambda r: r["band"]),
                          key=lambda b: [lbl for _, lbl in SCORE_BANDS].index(b["name"]) if b["name"] in
                          [lbl for _, lbl in SCORE_BANDS] else 99),
        "by_channel": _group(rows, lambda r: r["channel"]),
        "by_eligibility": _group(rows, lambda r: r["eligibility"]),
        "by_type": _group(rows, lambda r: r["type"]),
        "by_funding": _group(rows, lambda r: r["funding"]),
        "by_source": _group(rows, lambda r: ("bandit pick" if r["explore"] else r["source"])),
        "dismiss_reasons": await dismiss_reasons(days),
        "ai_by_purpose": g["by_purpose"],
        "users": await per_user(days),
    }


# ---------------------------------------------------------------- daily line (private Telegram group)


async def daily_line(day: date) -> str:
    """One short message about `day` (local) + the 7-day save rate vs the week before."""
    d = day.isoformat()
    rows = await notification_outcomes(15)
    that_day = [r for r in rows if r["day"] == d]
    row = next((r for r in await daily(3) if r["day"] == d), None) or {}

    def week_rate(start: date, end: date) -> float:
        w = [r for r in rows if start.isoformat() <= r["day"] <= end.isoformat()]
        return _rate(sum(r["outcome"] in ("saved", "applied") for r in w), len(w))
    this_week = week_rate(day - timedelta(days=6), day)
    last_week = week_rate(day - timedelta(days=13), day - timedelta(days=7))
    saved = sum(r["outcome"] in ("saved", "applied") for r in that_day)
    silent = sum(r["outcome"] == "no reaction" for r in that_day)
    return (f"📊 {day.strftime('%a %d %b')}: {row.get('active_users', 0)} active · {row.get('new_users', 0)} new\n"
            f"{len(that_day)} notif → {saved} saved ({_rate(saved, len(that_day)):.0%}) · "
            f"{sum(r['outcome'] == 'dismissed' for r in that_day)} dismissed · {silent} no reaction · "
            f"{row.get('applied', 0)} applied\n"
            f"7-day save rate {this_week:.0%} (week before {last_week:.0%})\n"
            f"AI: {row.get('ai_ok', 0)} calls · {row.get('ai_429', 0)}×429 · {row.get('ai_failed', 0)} failed")


REPORT_HOUR = 9  # local time; the report is about yesterday


async def send_daily_report(bot, now: datetime | None = None) -> bool:
    """Once a day (from REPORT_HOUR), yesterday's line to the chat set with /statshere. True if sent."""
    now = now or datetime.now()
    chat = await db.get_setting("stats_chat")
    if not chat or now.hour < REPORT_HOUR:
        return False
    yesterday = now.date() - timedelta(days=1)
    if not await db.claim_daily_report(yesterday.isoformat()):
        return False
    try:
        await bot.send_message(chat_id=int(chat), text=await daily_line(yesterday))
        return True
    except Exception as exc:
        from telegram.error import NetworkError, BadRequest
        if isinstance(exc, NetworkError) and not isinstance(exc, BadRequest):
            await db.release_daily_report(yesterday.isoformat())  # try again next check
        logger.warning("Daily stats report not sent: %s", exc)
        return False
