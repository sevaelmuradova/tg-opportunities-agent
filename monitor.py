"""Layer 5, Part A: channel monitor (Telethon, logged in as the owner's personal account).

New post in a monitored channel -> expand hidden links -> pipeline.process_post() for every user
monitoring that channel -> notify via the bot when matcher.should_notify() (score >= threshold, or fits + eligibility unclear).

Telethon only receives posts from channels the account has joined, so the monitor joins every
monitored channel (on startup and when a channel is added via /channels).
"""
import asyncio
import logging
import weakref
from datetime import datetime, timedelta, timezone
from typing import Awaitable, Callable

from telegram import MessageEntity
from telethon import TelegramClient, events
from telethon.helpers import add_surrogate, del_surrogate
from telethon.tl import types as tl
from telethon.errors import FloodWaitError
from telethon.tl.functions.channels import JoinChannelRequest

import db
import gemini
import tools
from bot import send_notification, send_scan_summary  # bot.py never imports monitor.py, so no import cycle
from duplicates import notified_twin
import learning
import pause
from matcher import should_notify
import pipeline
from pipeline import process_post, process_post_many

logger = logging.getLogger(__name__)

BACKFILL_LIMIT = 100       # max posts fetched when a user adds a channel
SCAN_DAYS = 14             # ...going back this many days (older posts' deadlines have mostly passed)
BACKFILL_DELAY = 0.5       # seconds between pipeline calls, to go easy on Gemini's free tier
BACKFILL_PARALLEL = 2      # posts of one scan processed at the same time (= GEMINI_BACKGROUND_CONCURRENCY)
BACKFILL_CONCURRENCY = 1   # channel scans run one at a time (a queue): 30 users adding channels at once
                           # would otherwise all hit Gemini together
BACKFILL_DAYS = 30         # catch-up after downtime looks back at most this far
CATCHUP_LIMIT = 200        # per channel per startup (newest first)
CATCHUP_FIRST_DAYS = 2     # channels with no record yet (tracked from now on)
JOIN_DELAY = 2             # seconds between channel joins at startup (Telegram rate-limits joining)
SHORT_FLOOD_WAIT = 60      # a FloodWait up to this long is waited out on the spot; longer -> retried later
_SCAN_SLOTS: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore]" = weakref.WeakKeyDictionary()


def _scan_slot() -> asyncio.Semaphore:
    """The channel-scan queue (one per event loop: tests run several loops)."""
    loop = asyncio.get_running_loop()
    if loop not in _SCAN_SLOTS:
        _SCAN_SLOTS[loop] = asyncio.Semaphore(BACKFILL_CONCURRENCY)
    return _SCAN_SLOTS[loop]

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
FETCH_TIMEOUT = 10  # seconds for fetching one post a user forwarded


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


async def _process_for(subscribers: list[str], text: str, channel: str, post_date) -> dict:
    """{user_id: result or exception} for one post. One subscriber: process_post as always; several:
    process_post_many (one extraction, LLM scoring batched across them)."""
    if len(subscribers) == 1:
        try:
            return {subscribers[0]: await process_post(text, channel, subscribers[0], post_date=post_date)}
        except LookupError as exc:
            return {subscribers[0]: exc}
    return await process_post_many(text, channel, subscribers, post_date=post_date)


def units_of(result: dict) -> list[dict]:
    """The opportunities of one post's result: itself, or each item of a list post (pipeline._combine)."""
    return result.get("items") or [result]


async def is_repost(result: dict, user_id: str) -> bool:
    """The same opportunity, posted again in other words, that this user was already notified about
    (duplicates.py). A post that moved a save (extends_saved) is always sent."""
    if result.get("extends_saved"):
        return False
    with gemini.usage("duplicates", [user_id]):
        twin = await notified_twin(result["opportunity_id"], result.get("opportunity") or {}, user_id)
    if twin is not None:
        logger.info("#%s not notified to %s: same opportunity as #%s", result["opportunity_id"], user_id, twin)
    return twin is not None


async def backfill_channel(client, channel: str, user_id: str, bot, days: int = SCAN_DAYS, threshold: int = 60) -> dict:
    """Scan one channel the user just added (see backfill_channels)."""
    return await backfill_channels(client, [channel], user_id, bot, days, threshold)


async def backfill_channels(client, channels: list[str], user_id: str, bot, days: int = SCAN_DAYS,
                            threshold: int = 60) -> dict:
    """Fetch each channel's posts from the last `days` days and run them through the pipeline, then send
    ONE summary of what fits (bot.send_scan_summary: the best SCAN_SUMMARY_MAX, soonest deadline first,
    #ID buttons). Before 2026-12-30 every match was its own notification: 86% of all notifications came
    from these scans, up to 43 in a new user's first hour, and the people who got the most never reacted.
    Setup scans all its channels together (one summary); a channel added later gets its own.
    Every match is claimed as notified (never re-sent; the weekly digest lists the undecided ones).
    While it runs, (user_id, channel) is in tools.ACTIVE_SCANS so chat can say "still scanning".
    Returns the counts."""
    totals = {"scanned": 0, "matched": 0, "already_seen": 0, "failed": 0}
    if await db.get_user_profile(user_id) is None:
        logger.info("Backfill %s skipped for user %s: no profile yet", ", ".join(channels), user_id)
        return totals
    keys = [(user_id, c.lower()) for c in channels]
    tools.ACTIVE_SCANS.update(keys)  # also while waiting in the queue: chat says "still scanning"
    found = []
    try:
        for channel in channels:
            async with _scan_slot(), gemini.in_background():  # one channel at a time, other users interleave
                counts = await _backfill(client, channel, user_id, days, threshold)
            found += counts.pop("found", [])
            for k in totals:
                totals[k] += counts.get(k, 0)
    finally:
        tools.ACTIVE_SCANS.difference_update(keys)
    if found:
        await send_scan_summary(bot, user_id, channels, found)
    return totals


async def _backfill(client, channel: str, user_id: str, days: int, threshold: int) -> dict:
    """One channel: the posts that fit, claimed as notified, in "found" as (message, result)."""
    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(days=days)
    posts = []
    async for message in client.iter_messages(channel, limit=BACKFILL_LIMIT, offset_date=now):
        if message.date < cutoff:
            break  # newest first: everything after this one is older too
        if message.message:  # skip media-only (and service) posts, like the live monitor
            posts.append(message)
    posts.reverse()  # oldest first

    user_threshold = await learning.threshold_for(user_id, threshold)
    slots = asyncio.Semaphore(BACKFILL_PARALLEL)
    counts = {"already_seen": 0, "failed": 0}

    async def one(i: int, message) -> list:
        async with slots:
            if i:
                await asyncio.sleep(BACKFILL_DELAY)
            llm_text = expand_links(message.message, message.entities, message.reply_markup)
            try:
                # the post's own date: "24 ноября" in a 3-week-old post means this year's, possibly past, date
                result = await process_post(llm_text, channel, user_id, post_date=message.date.date())
            except Exception:  # Gemini down, bad output, ... -> skip this post, keep going
                logger.exception("Backfill: pipeline failed for %s/%s (user %s)", channel, message.id, user_id)
                counts["failed"] += 1
                return []
            fits = []
            for unit in units_of(result):  # a list post: each listed opportunity on its own
                if not (should_notify(unit["match"], user_threshold) or unit.get("extends_saved")):
                    continue  # (no bandit picks in a backfill: 2 weeks of borderline posts at once would be noise)
                if await is_repost(unit, user_id):
                    counts["already_seen"] += 1
                    continue
                if await pause.hold_if_paused(unit, user_id, "backfill", channel, message.id):
                    continue  # listed when the user resumes
                if not await db.claim_notification(unit["opportunity_id"], user_id, unit.get("match_result_id"),
                                                   "backfill", channel, message.id):
                    counts["already_seen"] += 1  # notified before (earlier backfill, live post, or a repost)
                    continue
                fits.append((message, {**unit, "scan_channel": channel}))
            return fits

    # BACKFILL_PARALLEL posts at a time (seen: one busy channel took 4 minutes one by one); the whole scan
    # is inside gemini.in_background(), whose own cap keeps chat replies from queueing behind it.
    matches = [m for fits in await asyncio.gather(*(one(i, m) for i, m in enumerate(posts))) for m in fits]
    already_seen, failed = counts["already_seen"], counts["failed"]

    if posts:
        await db.mark_seen(channel, max(m.id for m in posts))
    logger.info("Backfill %s for user %s: scanned %s, %s matched, %d already seen, %d failed",
                channel, user_id, _count(len(posts), "post", "posts"), len(matches), already_seen, failed)
    return {"scanned": len(posts), "matched": len(matches), "already_seen": already_seen, "failed": failed,
            "found": matches}


class ChannelMonitor:
    def __init__(self, api_id: int, api_hash: str, phone: str | None, notify: Notifier,
                 threshold: int = 60, session="monitor"):
        self.client = TelegramClient(session, api_id, api_hash)
        pipeline.post_fetcher = self.fetch_post  # list items linking to Telegram posts get read from them
        self.phone = phone
        self.notify = notify
        self.threshold = threshold

    async def start(self) -> None:
        """Log in (first run asks for the login code in the terminal), listen, join monitored channels."""
        await self.client.start(phone=self.phone)
        self.client.add_event_handler(
            self._on_new_message, events.NewMessage(func=lambda e: e.is_channel and not e.is_group)
        )
        joined = await self._joined_channels()
        for channel in await db.get_all_monitored_channels():
            if channel.lstrip("@").lower() in joined:
                continue  # already a member: re-joining every start only spends Telegram's join quota
            await self.watch(channel)
            await asyncio.sleep(JOIN_DELAY)
        logger.info("Monitor started (%d channels already joined)", len(joined))

    async def _joined_channels(self) -> set[str]:
        """Usernames (lowercase, no @) of the channels the monitor account is already in."""
        try:
            return {d.entity.username.lower() async for d in self.client.iter_dialogs()
                    if d.is_channel and getattr(d.entity, "username", None)}
        except Exception as exc:  # can't list them: join everything as before
            logger.warning("Couldn't list joined channels: %s", exc)
            return set()

    async def watch(self, channel_username: str, retry: bool = True) -> bool:
        """Join a channel so its new posts reach us. Safe to call if already joined. When Telegram says
        "too many joins, wait N seconds" (FloodWait), wait and retry: right away for a short wait, else
        in the background (the channel's history can still be scanned meanwhile: public channels
        don't need joining for that)."""
        try:
            await self.client(JoinChannelRequest(channel_username))
            logger.info("Watching %s", channel_username)
            return True
        except FloodWaitError as exc:
            if not retry:
                logger.warning("Could not join %s: flood wait again (%ss); it'll be joined at the next start",
                               channel_username, exc.seconds)
                return False
            if exc.seconds <= SHORT_FLOOD_WAIT:
                await asyncio.sleep(exc.seconds + 1)
                return await self.watch(channel_username, retry=False)
            logger.warning("Join limit: %s will be joined in %ss", channel_username, exc.seconds)
            asyncio.get_running_loop().create_task(self._join_later(channel_username, exc.seconds + 1))
            return False
        except Exception as exc:  # invalid/private channel, ...
            logger.warning("Could not join %s: %s", channel_username, exc)
            return False

    async def _join_later(self, channel_username: str, delay: int) -> None:
        await asyncio.sleep(delay)
        await self.watch(channel_username, retry=False)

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

    async def backfill(self, channels: str | list[str], user_id: str, bot, days: int = SCAN_DAYS) -> dict:
        """Scan recent posts for one user when they add channels (several at once in setup: one summary)."""
        channels = [channels] if isinstance(channels, str) else list(channels)
        return await backfill_channels(self.client, channels, user_id, bot, days, self.threshold)

    async def fetch_post(self, channel_username: str, message_id: int) -> tuple[str, object] | None:
        """(text as the pipeline stores it, publish date) of one channel post, read with the monitor's
        account; None if unavailable. A user's forwarded copy of a post is then matched EXACTLY to the
        stored post (same expand_links text: no Gemini call), which the Bot API copy can't guarantee."""
        try:
            message = await asyncio.wait_for(self.client.get_messages(channel_username, ids=message_id), FETCH_TIMEOUT)
        except Exception as exc:  # not joined, deleted, flood wait, Telegram down...
            logger.info("Couldn't fetch %s/%s: %s", channel_username, message_id, exc)
            return None
        if message is None or not getattr(message, "message", None):
            return None
        return expand_links(message.message, message.entities, message.reply_markup), message.date.date()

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

        try:
            async with gemini.in_background():  # chat replies keep priority over post scoring
                results = await _process_for(subscribers, llm_text, channel, post_date)
        except Exception:  # Gemini down for the extraction, ... -> don't kill the monitor
            logger.exception("Pipeline failed for %s/%s", channel, message_id)
            return 0

        sent = 0
        for user_id in subscribers:
            result = results.get(user_id)
            if isinstance(result, LookupError):  # this user never finished /start (no profile yet)
                logger.info("Skipping %s for user %s: no profile", channel, user_id)
                continue
            if isinstance(result, Exception) or result is None:  # bad output for this user, ...
                logger.error("Pipeline failed for %s/%s (user %s)", channel, message_id, user_id,
                             exc_info=result if isinstance(result, Exception) else None)
                continue

            threshold = await learning.threshold_for(user_id, self.threshold)  # level 3: learned per user
            post_sent = False  # a list post: the post once, then one message per notified opportunity
            for unit in units_of(result):
                score = unit["match"]["relevance_score"]
                logger.info("%s/%s -> #%s score=%s (user %s)", channel, message_id, unit["opportunity_id"], score, user_id)
                if not (should_notify(unit["match"], threshold) or unit.get("extends_saved")):
                    if not await learning.should_explore(user_id, unit["match"], threshold):
                        continue
                    unit = {**unit, "explore": True}  # bandit: a borderline post, sent to learn from the answer
                if await is_repost(unit, user_id):
                    continue
                if await pause.hold_if_paused(unit, user_id, source, channel, message_id):
                    continue  # "stop sending for now": listed when the user resumes
                if not await db.claim_notification(unit["opportunity_id"], user_id, unit.get("match_result_id"),
                                                   source, channel, message_id, explore=bool(unit.get("explore"))):
                    continue  # already notified (same post, a repost in another channel, or a backfill)
                try:
                    await self.notify(user_id, text, bot_entities, channel, message_id,
                                      {**unit, "post_already_sent": post_sent} if post_sent else unit)
                except Exception:  # not delivered -> un-claim, so a later rescore/repost can send it
                    logger.exception("Notification failed for %s/%s (user %s)", channel, message_id, user_id)
                    await db.release_notification(unit["opportunity_id"], user_id)
                    continue
                post_sent = True
                sent += 1
        return sent
