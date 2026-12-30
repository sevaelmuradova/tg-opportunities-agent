"""Weekly digest: one message a week with what still needs a decision.

1. Opportunities the user was notified about in the last 7 days and hasn't saved, dismissed or
   applied to, still open (soonest deadline first, max MAX_UNDECIDED).
2. SAVED opportunities closing within SAVED_WINDOW days.
Built from the database only: no Gemini calls. Nothing to report -> nothing sent.

Schedule: each user's weekday (default Sunday) from REMINDER_HOUR, checked by reminders.run_forever.
If the bot was off that day, the digest still goes out up to LATE_DAYS later; older ones are skipped
(a Thursday "weekly" digest of last week would be noise). Users change it in chat (set_digest tool)
and get it on demand with /digest.
"""
import logging
import re
from datetime import date, datetime, timedelta

import db
from duplicates import normalise_url
from reminders import REMINDER_HOUR, _deliver

logger = logging.getLogger(__name__)

LOOKBACK_DAYS = 7
MAX_UNDECIDED = 5
SAVED_WINDOW = 14
LATE_DAYS = 2
WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")


def due_date(weekday: int, today: date) -> date:
    """The most recent scheduled day on or before today."""
    return today - timedelta(days=(today.weekday() - weekday) % 7)


def _line(opp: dict, today: date) -> str:
    line = f"• #{opp['id']} **{opp['title']}**"
    if opp.get("deadline_parsed"):
        days = (date.fromisoformat(str(opp["deadline_parsed"])) - today).days
        left = {0: "today!", 1: "tomorrow"}.get(days, f"{days} days left")
        line += f": deadline {opp['deadline_parsed']} ({left})"
    elif opp.get("deadline_raw"):
        line += f": deadline {opp['deadline_raw']}"
    return line


def same_keys(opp: dict) -> set[str]:
    """What makes two stored posts "obviously the same": the title without punctuation/case
    ("Zero to One: AI Hackathon" = "Zero to One AI Hackathon") or the same official link."""
    keys = {"t:" + re.sub(r"\W+", "", (opp.get("title") or "").lower())}
    if url := normalise_url(opp.get("apply_url")):
        keys.add("u:" + url)
    return keys


async def build_digest(user_id: str, today: date) -> str | None:
    """The digest text, or None if there's nothing to report."""
    undecided = await db.undecided_notified(user_id, LOOKBACK_DAYS, today)
    closing = [o for o in await db.get_upcoming_deadlines(user_id, SAVED_WINDOW)
               if str(o.get("deadline_parsed")) >= today.isoformat()]
    # Hide reposts of something already decided (e.g. a twin stored before duplicates.py existed) and
    # repeats within the list itself.
    seen = set().union(*(same_keys(o) for o in await db.acted_on(user_id)))
    unique = []
    for o in undecided:
        if not same_keys(o) & seen:
            unique.append(o)
        seen |= same_keys(o)
    undecided = unique
    if not undecided and not closing:
        return None
    parts = ["📬 **Your weekly digest**"]
    if undecided:
        lines = [_line(o, today) for o in undecided[:MAX_UNDECIDED]]
        if len(undecided) > MAX_UNDECIDED:
            lines.append(f"…and {len(undecided) - MAX_UNDECIDED} more from this week")
        parts.append("Still open, you haven't decided yet:\n" + "\n".join(lines))
    if closing:
        parts.append(f"Saved, closing in the next {SAVED_WINDOW} days:\n" + "\n".join(_line(o, today) for o in closing))
    parts.append('Reply e.g. "save #ID", "dismiss #ID" or "I applied to #ID".')
    return "\n\n".join(parts)


async def send_digests(bot, now: datetime | None = None) -> int:
    """Send this week's digest to every user whose day it is (or was, up to LATE_DAYS ago)."""
    now = now or datetime.now()
    if now.hour < REMINDER_HOUR:
        return 0
    today, sent = now.date(), 0
    for user_id in await db.all_user_ids():
        settings = await db.get_digest_settings(user_id)
        due = due_date(settings["weekday"], today)
        if not settings["enabled"] or (today - due).days > LATE_DAYS:
            continue
        if await db.is_paused(user_id, today):  # pause.py (not claimed: sent if it resumes within LATE_DAYS)
            continue
        if not await db.claim_digest(user_id, due, today):
            continue  # already sent this week
        text = await build_digest(user_id, today)
        if text is None:
            continue  # nothing to report: stays claimed, so it isn't rebuilt every 30 minutes
        status = await _deliver(bot, user_id, text, None, kind="digest")
        if status == "retry":
            await db.release_digest(user_id, settings["last_sent"])
        sent += status == "sent"
    if sent:
        logger.info("Sent %d weekly digest(s)", sent)
    return sent
