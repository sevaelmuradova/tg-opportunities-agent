"""Pausing notifications: "stop sending for now, I'll tell you when".

While a user is paused, nothing automatic is sent to them: no new-post notifications (live, catch-up,
backfill), no deadline alerts, no custom reminders, no weekly digest. Channels are still read and
posts still scored, so search and /saved keep working.
- Matches found meanwhile are held (db.held_notifications), not lost. On resume they're marked as
  notified and listed in ONE message (still-open ones, soonest deadline first), instead of a burst.
- Custom reminders that came due are sent at the next check after resuming (they stay unsent).
  Deadline alerts resume with the nearest milestone; the digest with the next scheduled one.
- A pause can end by itself ("pause until Monday" -> until = that day, from REMINDER_HOUR):
  resume_ended(), called from reminders.run_forever.
Used by the pause_notifications tool, /pause and /resume (bot.py) and monitor.py (hold_if_paused).
"""
import logging
from datetime import date

import db

logger = logging.getLogger(__name__)

MAX_LISTED = 10


async def hold_if_paused(result: dict, user_id: str, source: str, channel: str | None,
                         message_id: int | None, today: date | None = None) -> bool:
    """True = the user is paused: the match is held for the resume message (bandit picks are just
    dropped: they're only useful live) and must not be sent now."""
    if not await db.is_paused(user_id, today or date.today()):
        return False
    if not result.get("explore"):
        await db.hold_notification(result["opportunity_id"], user_id, result.get("match_result_id"),
                                   source, channel, message_id)
        logger.info("#%s held for %s (notifications paused)", result["opportunity_id"], user_id)
    return True


async def resume(user_id: str, today: date | None = None) -> dict:
    """End the pause. Returns {"was_paused", "missed": [opportunity dicts], "more": int}; the held
    matches that are still open count as notified from now on (digest, "seen before")."""
    today = today or date.today()
    was_paused = await db.clear_pause(user_id)
    missed = []
    for h in await db.take_held(user_id):
        if h.get("deadline_parsed") and str(h["deadline_parsed"]) < today.isoformat():
            continue  # closed while paused
        source = h["source"] if h["source"] in ("live", "backfill") else "live"
        if await db.claim_notification(h["opportunity_id"], user_id, h.get("match_result_id"), source,
                                       h.get("channel_username"), h.get("message_id")):
            missed.append({k: h.get(k) for k in ("id", "title", "deadline_parsed", "deadline_raw", "apply_url")})
    missed.sort(key=lambda o: (o["deadline_parsed"] is None, str(o["deadline_parsed"] or "")))
    return {"was_paused": was_paused, "missed": missed[:MAX_LISTED], "more": max(0, len(missed) - MAX_LISTED)}


def missed_text(resumed: dict, today: date) -> str:
    """The resume message's list of matches found during the pause."""
    if not resumed["missed"]:
        return "No new matches came in while notifications were paused."
    lines = ["While notifications were paused, these matched you:"]
    for o in resumed["missed"]:
        line = f"• #{o['id']} **{o['title']}**"
        if o.get("deadline_parsed"):
            days = (date.fromisoformat(str(o["deadline_parsed"])) - today).days
            left = {0: "today!", 1: "tomorrow"}.get(days, f"{days} days left")
            line += f": deadline {o['deadline_parsed']} ({left})"
        elif o.get("deadline_raw"):
            line += f": deadline {o['deadline_raw']}"
        lines.append(line)
    if resumed["more"]:
        lines.append(f"…and {resumed['more']} more")
    lines.append('Reply e.g. "details #ID" or "save #ID".')
    return "\n".join(lines)


async def resume_ended(bot, deliver, today: date | None = None) -> int:
    """Resume every pause whose end day has come and tell the user (deliver = reminders._deliver)."""
    today = today or date.today()
    done = 0
    for user_id in await db.ended_pauses(today):
        resumed = await resume(user_id, today)
        await deliver(bot, user_id, "▶️ Your pause has ended: notifications are back on.\n\n"
                      + missed_text(resumed, today), None, kind="pause")
        done += 1
    return done
