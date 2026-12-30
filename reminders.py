"""Reminders: the bot messages the user first.

1. Deadline alerts (automatic) for SAVED opportunities with a parsed deadline: when 7, 3 and 1 days
   are left, and on the day itself. Each milestone is sent once (db.claim_deadline_alert). If the bot
   was offline on a milestone day, the alert for the nearest milestone still goes out (e.g. "5 days left").
2. Custom reminders ("remind me about #26 on Friday"), created by the agent's set_reminder tool.
3. The weekly digest (digest.py), the weekly learning update (learning.py) and pauses ending
   (pause.py), in the same loop. Paused users get none of these until they resume.

run_forever() checks every CHECK_MINUTES, but sends only from REMINDER_HOUR (local time) onwards, so
nothing arrives at night; after a restart, anything due today is sent at the next check.
Dismissing or marking an opportunity applied stops its deadline alerts (it's no longer "saved").
"""
import asyncio
import logging
import os
from datetime import date, datetime, timedelta

from telegram import InlineKeyboardButton, InlineKeyboardMarkup
from telegram.constants import ParseMode
from telegram.error import BadRequest, Forbidden, NetworkError, TelegramError

import db
from bot import to_html

logger = logging.getLogger(__name__)

MILESTONES = (0, 1, 3, 7)  # days before the deadline
REMINDER_HOUR = int(os.environ.get("REMINDER_HOUR", "9"))
CHECK_MINUTES = 30
JUST_SAVED = timedelta(hours=12)  # no alert for something the user saved a moment ago


def milestone(days_left: int) -> int | None:
    """The alert a deadline `days_left` away belongs to: the smallest milestone >= days_left."""
    return next((m for m in MILESTONES if days_left <= m), None)


def _when(days_left: int) -> str:
    return {0: "closes TODAY", 1: "closes tomorrow"}.get(days_left, f"closes in {days_left} days")


def reminder_keyboard(opp_id: int) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([[InlineKeyboardButton("I applied", callback_data=f"applied:{opp_id}"),
                                  InlineKeyboardButton("Details", callback_data=f"details:{opp_id}")]])


def format_deadline_alert(opp: dict, days_left: int) -> str:
    lines = [f"⏰ Deadline: #{opp['id']} **{opp['title']}** {_when(days_left)} ({opp['deadline_parsed']})"]
    if opp.get("apply_url"):
        lines.append(opp["apply_url"])
    return "\n".join(lines)


def format_custom(rem: dict, today: date) -> str:
    lines = ["⏰ Reminder" + (f": {rem['note']}" if rem.get("note") else "")]
    if rem.get("opportunity_id"):
        line = f"#{rem['opportunity_id']} **{rem.get('title') or '(deleted)'}**"
        if rem.get("deadline_parsed"):
            days = (date.fromisoformat(rem["deadline_parsed"]) - today).days
            line += (f", deadline {rem['deadline_parsed']} ({days} days left)" if days >= 0
                     else f", deadline was {rem['deadline_parsed']}")
        elif rem.get("deadline_raw"):
            line += f", deadline: {rem['deadline_raw']}"
        lines.append(line)
        if rem.get("apply_url"):
            lines.append(rem["apply_url"])
    return "\n".join(lines)


async def _deliver(bot, user_id: str, text: str, markup, kind: str = "reminder") -> str:
    """'sent', 'retry' (network: release so the next check tries again) or 'drop' (e.g. the user
    blocked the bot: retrying every 30 minutes forever would be pointless)."""
    if not str(user_id).lstrip("-").isdigit():  # not a Telegram id (e.g. the old 'seva' test user)
        return "drop"
    try:
        try:
            await bot.send_message(chat_id=int(user_id), text=to_html(text), parse_mode=ParseMode.HTML,
                                   reply_markup=markup, disable_web_page_preview=True)
        except BadRequest:  # HTML Telegram won't accept: send it plain
            await bot.send_message(chat_id=int(user_id), text=text, reply_markup=markup,
                                   disable_web_page_preview=True)
        await db.log_sent(user_id, kind)
        return "sent"
    except BadRequest as exc:  # (a NetworkError subclass in PTB, so it must come first)
        logger.warning("Reminder to %s dropped: %s", user_id, exc)
        return "drop"
    except NetworkError as exc:  # includes TimedOut
        logger.warning("Reminder to %s not sent, will retry: %s", user_id, exc)
        return "retry"
    except (Forbidden, TelegramError) as exc:
        logger.warning("Reminder to %s dropped: %s: %s", user_id, type(exc).__name__, exc)
        return "drop"


async def send_deadline_alerts(bot, today: date, now: datetime | None = None) -> int:
    now = now or datetime.utcnow()  # saved_at is SQLite CURRENT_TIMESTAMP = UTC
    sent = 0
    for opp in await db.saved_with_deadlines(today):
        days_left = (date.fromisoformat(opp["deadline_parsed"]) - today).days
        m = milestone(days_left)
        if m is None:
            continue
        if now - datetime.fromisoformat(opp["saved_at"]) < JUST_SAVED:
            continue
        if await db.is_paused(opp["user_id"], today):  # pause.py: resumes with the nearest milestone
            continue
        reminder_id = await db.claim_deadline_alert(opp["user_id"], opp["id"], opp["deadline_parsed"], m)
        if reminder_id is None:  # this milestone was already sent
            continue
        status = await _deliver(bot, opp["user_id"], format_deadline_alert(opp, days_left), reminder_keyboard(opp["id"]))
        if status == "retry":
            await db.release_reminder(reminder_id)
        sent += status == "sent"
    return sent


CHANNEL_NUDGE = ("I'm not watching any channels for you yet, so I can't send you anything. Send me a channel's "
                 "@username or t.me link, or forward me any post from a channel you follow.")


async def send_channel_nudges(bot, today: date) -> int:
    """ONE reminder for users who finished /start a day ago or more but never added a channel (they'd
    otherwise never hear from the bot). Claimed before sending: never sent twice."""
    sent = 0
    for user_id in await db.users_without_channels(24):
        if await db.is_paused(user_id, today):
            continue
        if not await db.claim_channel_nudge(user_id):
            continue
        status = await _deliver(bot, user_id, CHANNEL_NUDGE, None, kind="nudge")
        if status == "retry":
            await db.release_channel_nudge(user_id)
        sent += status == "sent"
    return sent


async def send_custom_reminders(bot, today: date) -> int:
    sent = 0
    for rem in await db.due_reminders(today):
        if await db.is_paused(rem["user_id"], today):  # pause.py: stays due, sent after the resume
            continue
        if not await db.claim_reminder(rem["id"]):
            continue
        markup = reminder_keyboard(rem["opportunity_id"]) if rem.get("opportunity_id") else None
        status = await _deliver(bot, rem["user_id"], format_custom(rem, today), markup)
        if status == "retry":
            await db.release_reminder(rem["id"])
        sent += status == "sent"
    return sent


async def check_once(bot, now: datetime | None = None) -> int:
    now = now or datetime.now()
    if now.hour < REMINDER_HOUR:
        return 0
    today = now.date()
    sent = (await send_custom_reminders(bot, today) + await send_deadline_alerts(bot, today)
            + await send_channel_nudges(bot, today))
    if sent:
        logger.info("Sent %d reminder(s)", sent)
    return sent


async def run_forever(bot, threshold: int = 60) -> None:
    """Started by main.py as a background task in the same event loop as the bot and monitor."""
    import digest  # (digest.py imports this module)
    import learning
    import pause
    while True:
        if datetime.now().hour >= REMINDER_HOUR:  # "pause until Monday": ends by itself, in the morning
            try:
                await pause.resume_ended(bot, _deliver)
            except Exception:
                logger.exception("Ending pauses failed")
        try:
            await check_once(bot)
        except Exception:  # a DB/Telegram hiccup must not kill the loop
            logger.exception("Reminder check failed")
        try:
            await digest.send_digests(bot)
        except Exception:
            logger.exception("Weekly digest check failed")
        try:  # yesterday's stats line to the owner's private group (/statshere), once a day
            import analytics
            await analytics.send_daily_report(bot)
        except Exception:
            logger.exception("Daily stats report failed")
        if datetime.now().hour >= REMINDER_HOUR:  # weekly learning from feedback (learning.py)
            try:
                await learning.run_weekly(threshold)
            except Exception:
                logger.exception("Learning update failed")
        await asyncio.sleep(CHECK_MINUTES * 60)
