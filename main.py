"""Entry point: init DB, then run the bot (python-telegram-bot) and the channel monitor (Telethon)
in one asyncio loop.  Run: .venv/bin/python main.py
"""
import asyncio
import logging
import os
from functools import partial

import config  # noqa: F401  -- loads .env into os.environ
import dashboard
import db
import gemini
from bot import build_application, send_notification, set_commands
from monitor import ChannelMonitor
from reminders import run_forever as run_reminders

REQUIRED = ("TELEGRAM_BOT_TOKEN", "TELEGRAM_API_ID", "TELEGRAM_API_HASH", "GEMINI_API_KEY")


def _settings() -> dict:
    missing = [name for name in REQUIRED if not os.environ.get(name)]
    if missing:
        raise SystemExit(f"Missing in .env: {', '.join(missing)} (see README.md)")
    allowed = {int(x) for x in os.environ.get("TELEGRAM_ALLOWED_USERS", "").replace(" ", "").split(",") if x}
    return {
        "token": os.environ["TELEGRAM_BOT_TOKEN"],
        "api_id": int(os.environ["TELEGRAM_API_ID"]),
        "api_hash": os.environ["TELEGRAM_API_HASH"],
        "phone": os.environ.get("TELEGRAM_PHONE"),
        "threshold": int(os.environ.get("NOTIFICATION_THRESHOLD", "60")),
        "allowed": allowed,
        "invite_code": os.environ.get("INVITE_CODE", "").strip() or None,
    }


async def main() -> None:
    logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s: %(message)s", level=logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)  # PTB polls constantly; keep the log readable
    settings = _settings()
    if not settings["allowed"] and not settings["invite_code"]:
        logging.warning("TELEGRAM_ALLOWED_USERS and INVITE_CODE are empty: anyone who finds the bot can use it")

    await db.init_db()
    gemini.record_usage = True  # /stats: count every Gemini request (purpose, users, tokens)
    # people who joined with the invite link earlier keep access (even if INVITE_CODE changed since)
    allowed = settings["allowed"] | await db.invited_user_ids()
    app = build_application(settings["token"], allowed, settings["invite_code"])
    monitor = ChannelMonitor(
        settings["api_id"], settings["api_hash"], settings["phone"],
        notify=partial(send_notification, app.bot), threshold=settings["threshold"],
        # MONITOR_SESSION: the Telethon login file name (default monitor.session). A local test run uses its
        # own (e.g. MONITOR_SESSION=dev -> dev.session), so it never touches the real one.
        session=os.environ.get("MONITOR_SESSION", "monitor").strip() or "monitor",
    )
    app.bot_data["monitor"] = monitor  # so /channels can join newly added channels

    await monitor.start()  # first run: asks for the Telegram login code in this terminal
    async with app:
        await app.start()
        await set_commands(app.bot)  # the "/" menu with descriptions
        await app.updater.start_polling()
        reminder_task = asyncio.create_task(run_reminders(app.bot, settings["threshold"]))  # deadline alerts + "remind me on..."
        catch_up_task = asyncio.create_task(monitor.catch_up())  # posts published while the bot was off
        stats_server = await dashboard.start()  # owner's private stats page, 127.0.0.1 only (SSH tunnel)
        logging.info("Bot, monitor and reminders running. Ctrl+C to stop.")
        try:
            await monitor.client.run_until_disconnected()
        finally:
            reminder_task.cancel()
            catch_up_task.cancel()
            if stats_server is not None:
                stats_server.close()
            await app.updater.stop()
            await app.stop()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
