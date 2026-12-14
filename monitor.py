"""Layer 5, Part A: channel monitor (Telethon, logged in as the owner's personal account).

New post in a monitored channel -> expand hidden links -> pipeline.process_post() for every user
monitoring that channel -> notify via the bot when matcher.should_notify() (score >= threshold, or fits + eligibility unclear).

Telethon only receives posts from channels the account has joined, so the monitor joins every
monitored channel (on startup and when a channel is added via /channels).
"""
import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Awaitable, Callable

from telegram import MessageEntity
from telethon import TelegramClient, events
from telethon.helpers import add_surrogate, del_surrogate
from telethon.tl import types as tl
from telethon.tl.functions.channels import JoinChannelRequest

import db
import tools
from bot import send_notification  # bot.py never imports monitor.py, so no import cycle
from duplicates import notified_twin
import learning
import pause
from matcher import should_notify
from pipeline import process_post

logger = logging.getLogger(__name__)

BACKFILL_LIMIT = 200  # max posts fetched per backfill
BACKFILL_DELAY = 0.5
BACKFILL_DAYS = 30
CATCHUP_LIMIT = 200      # per channel per startup (newest first)
CATCHUP_FIRST_DAYS = 2   # channels with no record yet (tracked from now on)  # seconds between pipeline calls, to go easy on Gemini's free tier

# notify(user_id, post_text, post_entities, channel_username, message_id, pipeline_result)
Notifier = Callable[[str, str, list[MessageEntity], str, int, dict], Awaitable[None]]

# Telethon (MTProto) entity -> Bot API entity type, so the bot can resend the post with its formatting.
_ENTITY_TYPES = {
    tl.MessageEntityBold: MessageEntity.BOLD,
    tl.MessageEntityItalic: MessageEntity.ITALIC,
    tl.MessageEntityUnderline: MessageEntity.UNDERLINE,
    tl.MessageEntityStrike: MessageEntity.STRIKETHROUGH,
    tl.MessageEntitySpoiler: MessageEntity.SPOILER,
    tl.MessageEntityCode: MessageEntity.CODE,
    tl.MessageEntityPre: MessageEntity.PRE,
    tl.MessageEntityTextUrl: MessageEntity.TEXT_LINK,
    tl.MessageEntityUrl: MessageEntity.URL,
    tl.MessageEntityMention: MessageEntity.MENTION,
    tl.MessageEntityHashtag: MessageEntity.HASHTAG,
    tl.MessageEntityCashtag: MessageEntity.CASHTAG,
    tl.MessageEntityEmail: MessageEntity.EMAIL,
    tl.MessageEntityPhone: MessageEntity.PHONE_NUMBER,
    tl.MessageEntityBlockquote: MessageEntity.BLOCKQUOTE,
}


CUSTOM_LETTER = "[?]"  # a custom emoji drawn as a letter; extract.py's prompt explains it


def expand_links(text: str, entities: list | None, reply_markup=None) -> str:
    """Make the post readable for the LLM:
    - hidden URLs become visible: 'Havola' linked to X -> 'Havola (X)';
    - custom emoji used as LETTERS (glued to a word, e.g. a Yale-logo "Y" in "YIRA") become
      CUSTOM_LETTER: their text is only a fallback emoji picked by the sticker's creator ("😳IRA"), and
      the extraction prompt tells the model to infer the letter from context. Standalone custom emoji
      ("🔥 Deadline") keep their fallback emoji.

    Entity offsets are in UTF-16 code units (an emoji like 🇬🇧 counts as 4), so we work on the
    surrogate-expanded string. Edits are applied from the end so earlier offsets stay valid. URL buttons
    under the post (e.g. "Rasmiy website") are appended as "text: url" lines.
    """
    s = add_surrogate(text)
    edits = []  # (start, end, replacement), applied from the end
    for e in entities or []:
        end = e.offset + e.length
        if isinstance(e, tl.MessageEntityTextUrl):
            visible = del_surrogate(s[e.offset:end]).strip()
            if e.url.rstrip("/") not in visible:  # otherwise the URL is already readable
                edits.append((end, end, add_surrogate(f" ({e.url})")))
        elif isinstance(e, tl.MessageEntityCustomEmoji):
            before, after = s[e.offset - 1:e.offset] if e.offset else "", s[end:end + 1]
            if before.isalpha() or after.isalpha():
                edits.append((e.offset, end, CUSTOM_LETTER))
    for start, end, replacement in sorted(edits, key=lambda x: (x[0], x[1]), reverse=True):
        s = s[:start] + replacement + s[end:]
    expanded = del_surrogate(s)

    buttons = []
    if isinstance(reply_markup, tl.ReplyInlineMarkup):
        for row in reply_markup.rows:
            for b in row.buttons:
                # Older Telethon layers: KeyboardButtonUrl(text, url).
                # Newer (1.46+): KeyboardInlineButton(text, type=InlineButtonTypeUrl(url)).
                url = getattr(b, "url", None) or getattr(getattr(b, "type", None), "url", None)
                if url:
                    buttons.append(f"{b.text}: {url}")
    if buttons:
        expanded += "\n\n" + "\n".join(buttons)
    return expanded


def to_bot_entities(entities: list | None) -> list[MessageEntity]:
    """Convert Telethon entities to Bot API ones (same UTF-16 offsets). Unsupported types are dropped."""
    result = []
    for e in entities or []:
        kind = _ENTITY_TYPES.get(type(e))
        if kind is None:
            continue
        result.append(MessageEntity(
            type=kind, offset=e.offset, length=e.length,
            url=getattr(e, "url", None) if kind == MessageEntity.TEXT_LINK else None,
            language=(getattr(e, "language", None) or None) if kind == MessageEntity.PRE else None,
        ))
    return result


def _count(n: int, singular: str, plural: str) -> str:
    return f"{n} {singular if n == 1 else plural}"


async def is_repost(result: dict, user_id: str) -> bool:
    """The same opportunity, posted again in other words, that this user was already notified about
    (duplicates.py). A post that moved a save (extends_saved) is always sent."""
    if result.get("extends_saved"):
        return False
    twin = await notified_twin(result["opportunity_id"], result.get("opportunity") or {}, user_id)
    if twin is not None:
        logger.info("#%s not notified to %s: same opportunity as #%s", result["opportunity_id"], user_id, twin)
    return twin is not None


async def backfill_channel(client, channel: str, user_id: str, bot, days: int = 30, threshold: int = 60) -> dict:
    """Fetch posts from the last `days` days and run each through the pipeline.

    Silent for the user apart from the results: sends a notification (same format as live ones) for
    every post scoring >= threshold that the user hasn't seen before. Progress goes to the log only.
    While it runs, (user_id, channel) is in tools.ACTIVE_SCANS so chat can say "still scanning".
    Returns the counts.
    """
    if await db.get_user_profile(user_id) is None:
        logger.info("Backfill %s skipped for user %s: no profile yet", channel, user_id)
        return {"scanned": 0, "matched": 0, "already_seen": 0, "failed": 0}
    key = (user_id, channel.lower())
    tools.ACTIVE_SCANS.add(key)
    try:
        return await _backfill(client, channel, user_id, bot, days, threshold)
    finally:
        tools.ACTIVE_SCANS.discard(key)


async def _backfill(client, channel: str, user_id: str, bot, days: int, threshold: int) -> dict:

    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(days=days)
    posts = []
    async for message in client.iter_messages(channel, limit=BACKFILL_LIMIT, offset_date=now):
        if message.date < cutoff:
            break  # newest first: everything after this one is older too
        if message.message:  # skip media-only (and service) posts, like the live monitor
            posts.append(message)
    posts.reverse()  # oldest first, so notifications arrive in posting order

    matches, already_seen, failed = [], 0, 0
    user_threshold = await learning.threshold_for(user_id, threshold)
    for i, message in enumerate(posts):
        if i:
            await asyncio.sleep(BACKFILL_DELAY)
        llm_text = expand_links(message.message, message.entities, message.reply_markup)
        try:
            # the post's own date: "24 ноября" in a 3-week-old post means this year's, possibly past, date
            result = await process_post(llm_text, channel, user_id, post_date=message.date.date())
        except Exception:  # Gemini down, bad output, ... -> skip this post, keep going
            logger.exception("Backfill: pipeline failed for %s/%s (user %s)", channel, message.id, user_id)
            failed += 1
            continue
        if not (should_notify(result["match"], user_threshold) or result.get("extends_saved")):
            continue  # (no bandit picks in a backfill: 30 days of borderline posts at once would be noise)
        if await is_repost(result, user_id):
            already_seen += 1
            continue
        if await pause.hold_if_paused(result, user_id, "backfill", channel, message.id):
            continue  # listed when the user resumes
        if not await db.claim_notification(result["opportunity_id"], user_id, result.get("match_result_id"),
                                           "backfill", channel, message.id):
            already_seen += 1  # notified before (earlier backfill, live post, or a repost)
            continue
        matches.append((message, result))

    if posts:
        await db.mark_seen(channel, max(m.id for m in posts))
    for message, result in matches:
        try:
            await send_notification(bot, user_id, message.message, to_bot_entities(message.entities),
                                    channel, message.id, result)
        except Exception:  # not delivered -> un-claim, so a later rescore can send it
            logger.exception("Backfill: notification failed for %s/%s (user %s)", channel, message.id, user_id)
            await db.release_notification(result["opportunity_id"], user_id)
    logger.info("Backfill %s for user %s: scanned %s, %s matched, %d already seen, %d failed",
                channel, user_id, _count(len(posts), "post", "posts"), len(matches), already_seen, failed)
    return {"scanned": len(posts), "matched": len(matches), "already_seen": already_seen, "failed": failed}


class ChannelMonitor:
    def __init__(self, api_id: int, api_hash: str, phone: str | None, notify: Notifier,
                 threshold: int = 60, session="monitor"):
        self.client = TelegramClient(session, api_id, api_hash)
        self.phone = phone
        self.notify = notify
        self.threshold = threshold

    async def start(self) -> None:
        """Log in (first run asks for the login code in the terminal), listen, join monitored channels."""
        await self.client.start(phone=self.phone)
        self.client.add_event_handler(
            self._on_new_message, events.NewMessage(func=lambda e: e.is_channel and not e.is_group)
        )
        for channel in await db.get_all_monitored_channels():
            await self.watch(channel)
        logger.info("Monitor started")

    async def watch(self, channel_username: str) -> bool:
        """Join a channel so its new posts reach us. Safe to call if already joined."""
        try:
            await self.client(JoinChannelRequest(channel_username))
            logger.info("Watching %s", channel_username)
            return True
        except Exception as exc:  # invalid/private channel, flood wait, ...
            logger.warning("Could not join %s: %s", channel_username, exc)
            return False

    async def catch_up(self) -> dict[str, int]:
        """Process posts published while the bot was off: for every monitored channel, everything newer
        than the last processed post (channel_progress), oldest first, for all subscribers, exactly like
        live posts (same filters, dedup, notifications). Channels never tracked look back
        CATCHUP_FIRST_DAYS. Runs as a background task at startup. Returns posts processed per channel."""
        now = datetime.now(timezone.utc)
        done = {}
        for channel in await db.get_all_monitored_channels():
            last = await db.get_last_seen(channel)
            cutoff = now - timedelta(days=CATCHUP_FIRST_DAYS if last is None else BACKFILL_DAYS)
            posts = []
            try:
                async for message in self.client.iter_messages(channel, min_id=last or 0, limit=CATCHUP_LIMIT):
                    if message.date < cutoff:
                        break
                    if message.message:
                        posts.append(message)
            except Exception as exc:  # channel gone, flood wait...: skip it, catch up the others
                logger.warning("Catch-up: couldn't read %s: %s", channel, exc)
                continue
            for i, message in enumerate(reversed(posts)):  # oldest first
                if i:
                    await asyncio.sleep(BACKFILL_DELAY)
                await self.handle_post(channel, message.id, message.message, message.entities, message.reply_markup,
                                       post_date=message.date.date(), source="backfill")
            done[channel] = len(posts)
            if posts:
                logger.info("Catch-up %s: %s published while the bot was off", channel,
                            _count(len(posts), "post", "posts"))
        return done

    async def backfill(self, channel_username: str, user_id: str, bot, days: int = 30) -> dict:
        """Scan the channel's recent posts for one user (called when they add the channel)."""
        return await backfill_channel(self.client, channel_username, user_id, bot, days, self.threshold)

    async def _on_new_message(self, event) -> None:
        chat = await event.get_chat()
        username = getattr(chat, "username", None)
        message = event.message
        if not username or not message.message:  # no public username, or a media post without text
            return
        await self.handle_post(f"@{username}", message.id, message.message, message.entities, message.reply_markup)

    async def handle_post(self, channel: str, message_id: int, text: str, entities=None, reply_markup=None,
                          post_date=None, source: str = "live") -> int:
        """Process one post for every subscriber. Returns how many notifications were sent.
        post_date/source are set by catch_up (an older post); live posts use today / "live"."""
        subscribers = await db.get_channel_subscribers(channel)
        if not subscribers:
            return 0
        await db.mark_seen(channel, message_id)  # even if processing fails below: no endless retries
        llm_text = expand_links(text, entities, reply_markup)
        bot_entities = to_bot_entities(entities)

        sent = 0
        for user_id in subscribers:
            try:
                result = await process_post(llm_text, channel, user_id, post_date=post_date)
            except LookupError:  # this user never finished /start (no profile yet)
                logger.info("Skipping %s for user %s: no profile", channel, user_id)
                continue
            except Exception:  # Gemini down, bad output, ... -> don't kill the monitor
                logger.exception("Pipeline failed for %s/%s (user %s)", channel, message_id, user_id)
                continue

            score = result["match"]["relevance_score"]
            logger.info("%s/%s -> #%s score=%s (user %s)", channel, message_id, result["opportunity_id"], score, user_id)
            threshold = await learning.threshold_for(user_id, self.threshold)  # level 3: learned per user
            if not (should_notify(result["match"], threshold) or result.get("extends_saved")):
                if not await learning.should_explore(user_id, result["match"], threshold):
                    continue
                result = {**result, "explore": True}  # bandit: a borderline post, sent to learn from the answer
            if await is_repost(result, user_id):
                continue
            if await pause.hold_if_paused(result, user_id, source, channel, message_id):
                continue  # "stop sending for now": listed when the user resumes
            if not await db.claim_notification(result["opportunity_id"], user_id, result.get("match_result_id"),
                                               source, channel, message_id, explore=bool(result.get("explore"))):
                continue  # already notified (same post, a repost in another channel, or a backfill)
            try:
                await self.notify(user_id, text, bot_entities, channel, message_id, result)
            except Exception:  # not delivered -> un-claim, so a later rescore/repost can send it
                logger.exception("Notification failed for %s/%s (user %s)", channel, message_id, user_id)
                await db.release_notification(result["opportunity_id"], user_id)
                continue
            sent += 1
        return sent
