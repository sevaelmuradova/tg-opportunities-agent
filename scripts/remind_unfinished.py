"""One-time message to people who opened the bot (invite link) but never finished /start (owner's choice
2027-01-01, after the setup redesign went live). Run ON THE SERVER by the owner. Prints counts only, never
ids or names. Each person gets it once: sends are recorded in sent_messages (kind 'setup_reminder', also
on the dashboard), and anyone already recorded is skipped, so running --send twice is safe.

    .venv/bin/python scripts/remind_unfinished.py              # dry run: how many would get it, nothing sent
    .venv/bin/python scripts/remind_unfinished.py --preview    # send it only to you (TELEGRAM_OWNER_ID) to see it
    .venv/bin/python scripts/remind_unfinished.py --send       # send it to everyone who still hasn't finished

Who: in invited_users (opened the bot through the invite link), with no profile now, not sent before.
People who finished since, or deleted their data (/deletemydata removes the invite record), are left out.
A person who blocked the bot is skipped and counted (Telegram refuses; a later --send tries again, harmlessly).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # the bot's modules live in the repo root
import argparse
import asyncio
import os

from telegram import Bot
from telegram.constants import ParseMode
from telegram.error import BadRequest, Forbidden, RetryAfter, TelegramError

import config  # noqa: F401  -- loads .env (DB_PATH, TELEGRAM_BOT_TOKEN, TELEGRAM_OWNER_ID)
import db

KIND = "setup_reminder"
# Owner's text (2027-01-01). Title bold, the rest plain; /start and /feedback are tappable in Telegram.
MESSAGE = (
    "<b>recovering from too much olivye?</b>\n\n"
    "i could've already been sending you opportunities that actually fit you… if only you'd finished your profile 👀\n"
    "setup is now way quicker! tap /start\n\n"
    "and if something stopped you last time, or you have any feedback, let me know in /feedback\n\n"
    "cheers!"
)
PAUSE = 0.2  # seconds between sends (Telegram allows ~30 messages/s; no need to hurry)


async def recipients() -> list[str]:
    """Opened the bot, no profile, not sent this message before."""
    async with db._connect() as conn:
        async with conn.execute(
            "SELECT user_id FROM invited_users "
            "WHERE user_id NOT IN (SELECT user_id FROM user_profiles) "
            "AND user_id NOT IN (SELECT user_id FROM sent_messages WHERE kind = ?) "
            "ORDER BY joined_at", (KIND,)) as cur:
            return [str(row["user_id"]) for row in await cur.fetchall()]


async def send_one(bot: Bot, user_id: str) -> str:
    """'sent' / 'blocked' (blocked the bot or chat gone) / 'failed'."""
    for _ in range(3):
        try:
            await bot.send_message(chat_id=int(user_id), text=MESSAGE, parse_mode=ParseMode.HTML)
            return "sent"
        except RetryAfter as exc:  # Telegram asks to slow down
            await asyncio.sleep(float(getattr(exc, "retry_after", 5)) + 1)
        except (Forbidden, BadRequest):
            return "blocked"
        except TelegramError:
            await asyncio.sleep(2)
    return "failed"


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--send", action="store_true", help="send to everyone who still hasn't finished setup")
    mode.add_argument("--preview", action="store_true", help="send only to TELEGRAM_OWNER_ID")
    args = parser.parse_args()
    await db.init_db()
    people = await recipients()
    print(f"{len(people)} people opened the bot, haven't finished setup and haven't got this message yet.")
    if not (args.send or args.preview):
        print("Dry run: nothing sent. --preview sends it to you only; --send sends it to them.")
        return
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        sys.exit("TELEGRAM_BOT_TOKEN is not set (.env)")
    async with Bot(token) as bot:
        if args.preview:
            owner = os.environ.get("TELEGRAM_OWNER_ID", "").strip()
            if not owner.isdigit():
                sys.exit("TELEGRAM_OWNER_ID is not set (.env)")
            print("Preview:", await send_one(bot, owner), "(to you only; not recorded)")
            return
        counts = {"sent": 0, "blocked": 0, "failed": 0}
        for user_id in people:
            result = await send_one(bot, user_id)
            counts[result] += 1
            if result == "sent":
                await db.log_sent(user_id, KIND)
            await asyncio.sleep(PAUSE)
    print(f"Done: {counts['sent']} sent, {counts['blocked']} skipped (blocked the bot / chat gone), "
          f"{counts['failed']} failed (network; run --send again later, the sent ones are skipped).")


if __name__ == "__main__":
    asyncio.run(main())
