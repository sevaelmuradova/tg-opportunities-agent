"""Layer 5, Part B: bot interface (python-telegram-bot v21+, async).

Commands: /start (profile setup), /channels, /saved, /deadlines, /reminders, /digest, /pause, /resume, /memory, /cancel,
/help.
Plain text -> agent.handle_message(). @channel or t.me link -> add a monitored channel.
send_notification() is called by the monitor for relevant new posts.

user_id everywhere = the Telegram user id as a string (in private chats it is also the chat id).
"""
import asyncio
import html
import logging
import os
import re
from datetime import date, timedelta

import httpx
from telegram import (
    BotCommand, InlineKeyboardButton, InlineKeyboardMarkup, MessageEntity, MessageOriginChannel, ReplyKeyboardMarkup,
    ReplyKeyboardRemove, Update,
)
from telegram.constants import ChatAction, ParseMode
from telegram.error import BadRequest, NetworkError, TelegramError
from telegram.ext import (
    Application, BaseUpdateProcessor, CallbackQueryHandler, CommandHandler, ContextTypes, ConversationHandler,
    MessageHandler, filters,
)
from telegram.request import HTTPXRequest

import db
import pause
import tools
from agent import handle_message
from models import UserProfile

logger = logging.getLogger(__name__)

EDUCATION, LOCATION, AGE, INTERESTS, ENGLISH, CHANNELS = range(6)
SKIP_WORDS = {"skip", "-", "none", "no", "yo'q", "нет"}
EDUCATION_CHOICES = {
    "middle school": "middle_school", "high school": "high_school", "gap year": "gap_year",
    "undergraduate": "undergraduate", "masters": "masters", "phd": "phd", "working": "working",
}
CHANNEL_RE = re.compile(r"^\s*(?:@|(?:https?://)?t\.me/)([A-Za-z][A-Za-z0-9_]{3,31})/?\s*$")
CHANNEL_MENTION_RE = re.compile(r"(?:^|[\s(])(?:@|(?:https?://)?t\.me/)([A-Za-z][A-Za-z0-9_]{3,31})\b")
# "add / follow / monitor" in English, Uzbek (Latin + Cyrillic) and Russian
ADD_WORDS = re.compile(r"\b(add|follow|monitor|track|watch|subscribe)|qo['‘`’]?sh|kuzat|obuna|қўш|кузат|добав|отслеж|подпиш|следи",
                       re.I)
MAX_MESSAGE = 4000  # Telegram's limit is 4096 characters
# Per-user channel limit: each new channel costs a scan (Gemini calls) and one more channel for the
# monitor account to join (Telegram caps an account at ~500 channels and rate-limits joining).
MAX_CHANNELS_PER_USER = int(os.environ.get("MAX_CHANNELS_PER_USER", "15"))
UPDATE_CONCURRENCY = 32  # updates handled at once (different users in parallel; see PerUserProcessor)
# CHANNEL_SCAN=off: adding a channel doesn't scan its recent posts (saves Gemini calls on a local test bot).
SCAN_NEW_CHANNELS = os.environ.get("CHANNEL_SCAN", "on").strip().lower() != "off"

# ---------------------------------------------------------------- helpers


def _uid(update: Update) -> str:
    return str(update.effective_user.id)


def _allowed(update: Update, context: ContextTypes.DEFAULT_TYPE) -> bool:
    """Open to everyone unless TELEGRAM_ALLOWED_USERS or INVITE_CODE is set; then only the listed ids
    and people who joined with the invite link (both in bot_data["allowed_users"])."""
    data = context.application.bot_data
    allowed = data.get("allowed_users") or set()
    restricted = bool(allowed) or bool(data.get("invite_code"))
    return not restricted or update.effective_user.id in allowed


def to_html(text: str) -> str:
    """Agent replies may contain Markdown **bold**; Telegram HTML is the safest way to render it."""
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", html.escape(text), flags=re.S)


def _chunks(text: str) -> list[str]:
    parts, current = [], ""
    for line in text.split("\n"):
        while len(line) > MAX_MESSAGE:  # one huge line: hard split
            parts.append(line[:MAX_MESSAGE])
            line = line[MAX_MESSAGE:]
        if len(current) + len(line) + 1 > MAX_MESSAGE:
            parts.append(current)
            current = ""
        current = f"{current}\n{line}" if current else line
    return [p for p in parts + [current] if p.strip()]


async def _send(message, text: str, reply_markup=None) -> None:
    """Reply with Markdown-ish bold rendered; fall back to plain text if Telegram rejects the HTML."""
    if message is None:  # e.g. a button under a message Telegram no longer gives us
        logger.warning("No message to reply to; dropping reply: %.80r", text)
        return
    chunks = _chunks(text)
    for i, chunk in enumerate(chunks):
        markup = reply_markup if i == len(chunks) - 1 else None
        try:
            await message.reply_text(to_html(chunk), parse_mode=ParseMode.HTML, reply_markup=markup,
                                     disable_web_page_preview=True)
        except BadRequest:
            await message.reply_text(chunk, reply_markup=markup, disable_web_page_preview=True)


# Dismiss reason buttons: label -> code stored in user_actions.notes as "reason:<code>" (db.DISMISS_REASONS).
DISMISS_REASON_LABELS = {"field": "Not my field", "cost": "Too expensive", "eligibility": "Not eligible",
                         "known": "Seen it already"}


def action_keyboard(opp_id: int, state: str | None = None, ask_reason: bool = False,
                    details: bool = True) -> InlineKeyboardMarkup:
    """[Save] [Dismiss] [Details]; the chosen action is shown as done; once saved, an [Applied] button
    (stops its deadline alerts; on the details card always). ask_reason adds a one-tap 'why?' after Dismiss (optional for the user,
    but it's the most useful feedback for learning). details=False on the details card itself."""
    if state == "applied":
        row = [InlineKeyboardButton("✓ Applied", callback_data="noop")]
        if details:
            row.append(InlineKeyboardButton("Details", callback_data=f"details:{opp_id}"))
        return InlineKeyboardMarkup([row])
    save = InlineKeyboardButton("✓ Saved" if state == "saved" else "Save",
                                callback_data="noop" if state == "saved" else f"save:{opp_id}")
    dismiss = InlineKeyboardButton("Dismissed" if state == "dismissed" else "Dismiss",
                                   callback_data="noop" if state == "dismissed" else f"dismiss:{opp_id}")
    row = [save, dismiss]
    if details:
        row.append(InlineKeyboardButton("Details", callback_data=f"details:{opp_id}"))
    rows = [row]
    if state == "saved" or not details:  # the details card always offers it (no need to save first)
        rows.append([InlineKeyboardButton("I applied", callback_data=f"applied:{opp_id}")])
    if ask_reason:
        reasons = [InlineKeyboardButton(label, callback_data=f"why:{opp_id}:{code}")
                   for code, label in DISMISS_REASON_LABELS.items()]
        rows += [reasons[:2], reasons[2:]]
    return InlineKeyboardMarkup(rows)


def format_opportunity_line(opp: dict) -> str:
    deadline = opp.get("deadline_parsed") or opp.get("deadline_raw") or "no deadline"
    parts = [f"#{opp['id']} **{opp['title']}**", f"   deadline: {deadline}"]
    if "days_left" in opp:
        parts[-1] += f" ({opp['days_left']} days left)"
    if opp.get("apply_url"):
        parts.append(f"   {opp['apply_url']}")
    return "\n".join(parts)


def format_details(opp: dict) -> str:
    def join(items):
        return ", ".join(items) if items else None

    rows = [
        ("Type", opp.get("type")),
        ("Deadline", " / ".join(str(v) for v in (opp.get("deadline_raw"), opp.get("deadline_parsed")) if v) or None),
        ("Country", opp.get("country")),
        ("Fee", opp.get("application_fee")),
        ("Education", join(opp.get("education_level"))),
        ("Fields", join(opp.get("eligible_fields"))),
        ("Eligible countries", join(opp.get("eligible_countries"))),
        ("Requirements", opp.get("eligibility_requirements")),
        ("Benefits", join(opp.get("benefits"))),
        ("Funding", opp.get("funding_details")),
        ("Apply", opp.get("apply_url")),
        ("Source", opp.get("source_channel")),
    ]
    lines = [f"#{opp['id']} **{opp['title']}**", "", opp.get("summary") or "", ""]
    lines += [f"**{label}:** {value}" for label, value in rows if value]
    return "\n".join(lines).strip()


def format_score(result: dict) -> str:
    """The message under a notified post: ID, title and deadline only (owner's choice: no score or
    explanation). Exception: when eligibility is unclear, say why and where to check, so the user can
    decide whether to look at the rules or email. The full judgment stays in the DB and in chat
    ("why did I get #N?", Details)."""
    match, opp = result["match"], result["opportunity"]
    lines = [f"#{result['opportunity_id']} **{opp['title']}**"]
    if opp.get("deadline_parsed") or opp.get("deadline_raw"):
        lines.append(f"Deadline: {opp.get('deadline_parsed') or opp.get('deadline_raw')}")
    if result.get("extends_saved"):
        lines += ["", f"⏰ New post about #{result['extends_saved']}, which you saved (deadline extended?). "
                      "Your save moved here, so reminders use this deadline."]
    if result.get("explore"):
        lines += ["", "🔍 Borderline match: it scored just below what I usually send. Save or Dismiss tells me "
                      "whether posts like this are worth sending you."]
    if match.get("eligibility") == "unclear" or (not match.get("eligibility") and match.get("education_flag")):
        lines += ["", f"⚠️ Eligibility unclear: {match.get('education_flag') or match.get('eligibility_reason')}"]
        if opp.get("apply_url"):
            lines.append(f"Rules / contact: {opp['apply_url']}")
    return "\n".join(lines)


# ---------------------------------------------------------------- /start: profile setup


SETUP_QUESTIONS = 5  # + the channels step


async def _step(update: Update, number: int, name: str) -> None:
    """Record the question this person was just asked (setup_progress: where do people stop?)."""
    try:
        await db.record_setup_step(_uid(update), number, name)
    except Exception:  # tracking must never break setup
        logger.exception("Couldn't record setup step %s", name)


EDUCATION_KEYBOARD = [["middle school", "high school"], ["gap year", "undergraduate"], ["masters", "working"]]
COUNTRY_KEYBOARD = [["Uzbekistan", "Other"]]
ENGLISH_CHOICES = {"none": "English: none", "basic": "English: basic",
                   "good (ielts 6+)": "English: good (IELTS 6+)", "fluent (ielts 7+)": "English: fluent (IELTS 7+)"}
ENGLISH_KEYBOARD = [["none", "basic"], ["good (IELTS 6+)", "fluent (IELTS 7+)"]]


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    code = context.application.bot_data.get("invite_code")
    if code and context.args and context.args[0] == code and not _allowed(update, context):
        # Opened the invite link (t.me/<bot>?start=<code>): let them in from now on.
        await db.add_invited(_uid(update))
        context.application.bot_data.setdefault("allowed_users", set()).add(update.effective_user.id)
        logger.info("A new user joined with the invite link")
    if not _allowed(update, context):
        # Tell them their own id (harmless: it's theirs) so they can send it to the owner to be added.
        logger.info("Not allowed: Telegram id %s tried /start", update.effective_user.id)
        await update.message.reply_text(
            "Sorry, this bot is invite-only for now: open it with the invite link you were given. "
            f"(Or send your Telegram ID, {update.effective_user.id}, to the bot's owner.)")
        return ConversationHandler.END
    context.user_data["profile"] = {}
    await _step(update, 1, "education")
    await update.message.reply_text(
        "Hi! I watch opportunity channels and send you the posts that fit you.\n\n"
        f"Let's set up your profile: {SETUP_QUESTIONS} quick questions (/cancel to stop).\n\n"
        f"1/{SETUP_QUESTIONS} What's your education level?",
        reply_markup=ReplyKeyboardMarkup(EDUCATION_KEYBOARD, one_time_keyboard=True, resize_keyboard=True),
    )
    return EDUCATION


def _split_list(text: str) -> list[str]:
    """'Python, ML engineering; SQL' -> ['Python', 'ML engineering', 'SQL']; 'skip' -> []."""
    if text.strip().lower() in SKIP_WORDS:
        return []
    return [item.strip() for item in re.split(r"[,;\n]", text) if item.strip()]


def _parse_education(text: str) -> str:
    answer = text.strip().lower()
    return EDUCATION_CHOICES.get(answer, answer)


def _parse_interests(text: str) -> list[str]:
    if not (items := _split_list(text)):
        raise ValueError("Please list at least one field, e.g. medicine, CS, economics")
    return items


def _parse_age(text: str) -> int:
    """'17', "I'm 17", '17 yosh' -> 17; ValueError (with the message to show) outside 10-70 or no number."""
    from matcher import read_age
    return read_age(text)


def _parse_country(text: str) -> str:
    """The clean country name; ValueError if no country is recognised (never saved as typed)."""
    from matcher import read_country
    return read_country(text)


def _parse_english(text: str) -> str:
    answer = text.strip()
    return ENGLISH_CHOICES.get(answer.lower(), f"English: {answer}")


# Each /start answer typed as text: profile field -> (label, parser). Used when answering AND when the
# user later edits that answer message, so both parse the same way. Parsers raise ValueError if invalid.
# (skills, languages and goals: older /start runs, and edits of those answers.)
PROFILE_ANSWERS = {
    "education_level": ("Education", _parse_education),
    "fields_of_interest": ("Interests", _parse_interests),
    "skills": ("Skills", _split_list),
    "languages": ("Languages", _split_list),
    "location": ("Location", _parse_country),
    "age": ("Age", _parse_age),
    "goals": ("Goals", str.strip),
}


def _remember_answer(update: Update, context: ContextTypes.DEFAULT_TYPE, field: str) -> None:
    """Map this message to its profile field, so editing it later updates the profile.
    Kept in memory (user_data): edits made after a bot restart are ignored."""
    context.user_data.setdefault("answer_msgs", {})[update.message.message_id] = field


async def got_education(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    context.user_data["profile"]["education_level"] = _parse_education(update.message.text)
    _remember_answer(update, context, "education_level")
    await _step(update, 2, "country")
    await update.message.reply_text(
        f"2/{SETUP_QUESTIONS} Which country do you live in?",
        reply_markup=ReplyKeyboardMarkup(COUNTRY_KEYBOARD, one_time_keyboard=True, resize_keyboard=True))
    return LOCATION


async def got_location(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    answer = update.message.text.strip()
    if answer.lower() in ("other", "boshqa", "другая", "другое"):
        await update.message.reply_text("Type the country you live in:", reply_markup=ReplyKeyboardRemove())
        return LOCATION  # the next message is the country
    # The country, read in code from whatever they typed (seen: "sorry, it is uzbekistan" saved as the
    # country, which the country filter can't read). Not recognised -> asked again, as often as needed: a
    # non-country is never saved (all UN members + Uzbek/Russian spellings + big cities + typos are known).
    try:
        answer = _parse_country(answer)
    except ValueError as exc:
        await update.message.reply_text(str(exc), reply_markup=ReplyKeyboardMarkup(
            COUNTRY_KEYBOARD, one_time_keyboard=True, resize_keyboard=True))
        return LOCATION
    context.user_data["profile"]["location"] = answer
    _remember_answer(update, context, "location")
    await _step(update, 3, "age")
    await update.message.reply_text(f"3/{SETUP_QUESTIONS} How old are you?", reply_markup=ReplyKeyboardRemove())
    return AGE


async def got_age(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    try:
        context.user_data["profile"]["age"] = _parse_age(update.message.text)
    except ValueError as exc:
        await update.message.reply_text(str(exc))
        return AGE
    _remember_answer(update, context, "age")
    await _step(update, 4, "fields")
    await update.message.reply_text(
        f"4/{SETUP_QUESTIONS} Which fields interest you? Separate with commas, e.g. medicine, CS, economics")
    return INTERESTS


async def got_interests(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    try:
        context.user_data["profile"]["fields_of_interest"] = _parse_interests(update.message.text)
    except ValueError as exc:
        await update.message.reply_text(str(exc))
        return INTERESTS
    _remember_answer(update, context, "fields_of_interest")
    return await _ask_english(update.message, update)


async def _ask_english(message, update: Update) -> int:
    await _step(update, 5, "english")
    await message.reply_text(
        f"5/{SETUP_QUESTIONS} What's your English level? (Most programs ask for it.)",
        reply_markup=ReplyKeyboardMarkup(ENGLISH_KEYBOARD, one_time_keyboard=True, resize_keyboard=True))
    return ENGLISH


async def got_english(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    """Last question: save the profile, then the channels step (unless they have channels already)."""
    user_id = _uid(update)
    answers = context.user_data.pop("profile", {})
    existing = await db.get_user_profile(user_id)
    # Keep what /start doesn't ask about (fees, and skills/goals/other languages told in chat or an older /start).
    kept = existing.model_dump(include={"max_application_fee", "no_fee_preferred", "skills", "goals"}) if existing else {}
    others = [lang for lang in (existing.languages if existing else []) if not lang.lower().startswith("english")]
    profile = UserProfile(**{**kept, **answers}, languages=[_parse_english(update.message.text), *others])
    await db.store_user_profile(user_id, profile)
    summary = (f"Saved ✓\n\nEducation: {profile.education_level.replace('_', ' ')}\nCountry: {profile.location}\n"
               f"Age: {profile.age}\nInterests: {', '.join(profile.fields_of_interest)}\n"
               f"{', '.join(profile.languages)}")
    if channels := await db.get_user_channels(user_id):  # redoing /start, or channels sent before setup
        await db.record_setup_step(user_id, SETUP_QUESTIONS + 1, "done", finished=True)
        checking = ""
        monitor = context.application.bot_data.get("monitor")
        if existing is None and monitor is not None and SCAN_NEW_CHANNELS:
            # First setup: those channels were kept while the profile was missing and never scanned.
            context.application.create_task(_run_backfill(monitor, channels, user_id, context.bot))
            checking = f"\n\n{checking_line(len(channels))}"
        await update.message.reply_text(f"{summary}\n\n{ALL_SET}{checking}", reply_markup=ReplyKeyboardRemove())
        return ConversationHandler.END
    await _step(update, SETUP_QUESTIONS + 1, "channels")
    await update.message.reply_text(f"{summary}\n\n{CHANNELS_QUESTION}", reply_markup=ReplyKeyboardRemove())
    return CHANNELS


CHANNELS_QUESTION = ("Last step: which channels should I watch for you? Send their @usernames or t.me links "
                     "(several at once is fine), or forward me any post from a channel.")
ALL_SET = ("All set ✓ I'll send you the posts from your channels that fit you. Add more anytime by sending a "
           "channel's @username or forwarding one of its posts; /channels lists them. You can also just talk to "
           "me, e.g. \"show me ML internships\" or \"what deadlines do I have?\"")


def checking_line(n: int) -> str:
    return f"🔍 Checking your channel{'' if n == 1 else 's'} for posts that fit you…"


async def got_setup_channels(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    """Last /start step: at least one channel before setup ends (without one the bot has nothing to do).
    Accepts @usernames / t.me links (several per message) or a forwarded channel post."""
    message, user_id = update.message, _uid(update)
    is_forward, username = forwarded_from_channel(message)
    if is_forward and not username:
        await message.reply_text(f"{PRIVATE_CHANNEL} Send another one.")
        return CHANNELS
    usernames = [username] if is_forward else list(dict.fromkeys(CHANNEL_MENTION_RE.findall(message.text or "")))
    if not usernames:
        await message.reply_text("I need at least one channel to watch: send its @username or t.me link, or "
                                 "forward me a post from it.")
        return CHANNELS
    results = [(u, *await _add_channel(context, user_id, u, scan=False)) for u in usernames[:MAX_CHANNELS_PER_USER]]
    lines = [reply for _, _, reply in results]
    added = [re.search(r"@\w+", reply)[0] for _, status, reply in results if status == "added"]  # Telegram's spelling
    monitor = context.application.bot_data.get("monitor")
    if added and monitor is not None and SCAN_NEW_CHANNELS:  # ONE scan -> one summary for all of them
        context.application.create_task(_run_backfill(monitor, added, user_id, context.bot))
    if not await db.get_user_channels(user_id):
        await message.reply_text("\n".join(lines) + "\n\nTry another channel.")
        return CHANNELS
    scanning = (f"\n\n{checking_line(len(added))}" if added and monitor and SCAN_NEW_CHANNELS else "")
    await db.record_setup_step(user_id, SETUP_QUESTIONS + 1, "done", finished=True)
    await message.reply_text("\n".join(lines) + scanning + f"\n\n{ALL_SET}")
    return ConversationHandler.END


async def edited_answer(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """The user edited one of their /start answers: re-parse it and update that profile field.
    Edits of any other message are ignored (the agent doesn't re-answer edited chat messages)."""
    message = update.edited_message
    if message is None or not message.text or not _allowed(update, context):
        return
    field = context.user_data.get("answer_msgs", {}).get(message.message_id)
    if field is None:
        return
    label, parse = PROFILE_ANSWERS[field]
    try:
        value = parse(message.text)
    except ValueError as exc:
        await message.reply_text(f"Not updated. {exc}")
        return

    in_progress = context.user_data.get("profile")
    if in_progress is not None and field in in_progress:  # /start still running: saved when it finishes
        in_progress[field] = value
    else:
        profile = await db.get_user_profile(_uid(update))
        if profile is None:
            return
        await db.store_user_profile(_uid(update), profile.model_copy(update={field: value}))
    shown = ", ".join(value) if isinstance(value, list) else value
    await message.reply_text(f"Updated ✓ {label}: {shown or '-'}")


async def cancel(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    context.user_data.pop("profile", None)
    await update.message.reply_text("Cancelled. Send /start to try again.", reply_markup=ReplyKeyboardRemove())
    return ConversationHandler.END


# ---------------------------------------------------------------- /channels


async def _channels_view(user_id: str) -> tuple[str, InlineKeyboardMarkup | None]:
    channels = await db.get_user_channels(user_id)
    if channels:
        text = "Monitored channels:\n" + "\n".join(f"• {c}" for c in channels)
        markup = InlineKeyboardMarkup([[InlineKeyboardButton(f"✖ Remove {c}", callback_data=f"rmchan:{c}")]
                                       for c in channels])
    else:
        text, markup = "You're not monitoring any channels yet.", None
    return (text + "\n\nTo add one, send its username (e.g. @EduGrandsUz) or forward me any post from it.",
            markup)


async def channels_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update, context):
        return
    text, markup = await _channels_view(_uid(update))
    await update.message.reply_text(text, reply_markup=markup)


def channel_to_add(text: str) -> str | None:
    """The channel username if the message asks to add one: just '@X' / a t.me link, or a sentence with
    exactly one channel and an "add" word ("@X add this channel", "@X ni qo'sh", "добавь @X").
    Anything else (e.g. "what's relevant from @X?") goes to the agent."""
    if match := CHANNEL_RE.match(text or ""):
        return match[1]
    mentions = set(m.lower() for m in CHANNEL_MENTION_RE.findall(text or ""))
    if len(mentions) == 1 and ADD_WORDS.search(text):
        return CHANNEL_MENTION_RE.search(text)[1]
    return None


class _AddChannelFilter(filters.MessageFilter):
    def filter(self, message) -> bool:
        return channel_to_add(message.text or "") is not None


ADD_CHANNEL = _AddChannelFilter()


PRIVATE_CHANNEL = ("That post is from a private channel. I can only watch public channels (ones with an "
                   "@username).")


def forwarded_from_channel(message) -> tuple[bool, str | None]:
    """(is a post forwarded from a channel, that channel's username or None if it's private)."""
    origin = getattr(message, "forward_origin", None)
    if isinstance(origin, MessageOriginChannel):
        return True, getattr(origin.chat, "username", None)
    return False, None


class _ForwardedFromChannelFilter(filters.MessageFilter):
    def filter(self, message) -> bool:
        return forwarded_from_channel(message)[0]


FORWARDED_FROM_CHANNEL = _ForwardedFromChannelFilter()


async def _add_channel(context: ContextTypes.DEFAULT_TYPE, user_id: str, username: str,
                       scan: bool = True) -> tuple[str, str]:
    """Validate one channel and start monitoring it for this user (join + background scan).
    Returns (status, reply line); status is 'added', 'already' or 'refused'. Shared by '@X' messages,
    forwarded posts and the last /start step."""
    try:
        chat = await context.bot.get_chat(f"@{username}")
    except TelegramError:
        return "refused", f"I couldn't find a public channel @{username}. Check the spelling."
    if chat.type != "channel" or not chat.username:
        return "refused", f"@{username} isn't a public channel."

    channel = f"@{chat.username}"  # Telegram's own capitalisation
    current = await db.get_user_channels(user_id)
    if (len(current) >= MAX_CHANNELS_PER_USER
            and channel.lower() not in {c.lower() for c in current}):
        return "refused", (f"You're monitoring {len(current)} channels, the limit for now. Remove one in "
                           f"/channels to add {channel}.")
    if not await db.add_channel(user_id, channel):
        return "already", f"You're already monitoring {channel}."
    monitor = context.application.bot_data.get("monitor")
    if monitor is not None:
        await monitor.watch(channel)
        if SCAN_NEW_CHANNELS and scan:  # (setup scans all its channels together: got_setup_channels)
            # Silent backfill: the user only sees notifications for matching posts. Background task: a scan
            # takes minutes (and waits in monitor's scan queue); awaiting it here would block this user's
            # next messages (PerUserProcessor keeps each user's updates in order).
            context.application.create_task(_run_backfill(monitor, channel, user_id, context.bot))
    return "added", f"Now monitoring {channel} ✓ New posts will be checked against your profile."


PROFILE_FIRST = "Let's set up your profile first: 5 quick questions, then I can find posts that fit you. Tap /start"


async def _has_profile(user_id: str) -> bool:
    """Setup is mandatory (owner's choice 2027-01-01): without a profile the bot can't match anything, and a
    chat answer for an empty profile only spends AI calls. Chat and channels wait until /start is done."""
    return await db.get_user_profile(user_id) is not None


async def add_channel_msg(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """User sent '@SomeChannel', a t.me link, or asked to add one."""
    if not _allowed(update, context):
        return
    user_id = _uid(update)
    if not await _has_profile(user_id):  # kept, and scanned when setup ends (got_english)
        status, reply = await _add_channel(context, user_id, channel_to_add(update.message.text), scan=False)
        await update.message.reply_text(_saved_for_later(status, reply))
        return
    _, reply = await _add_channel(context, user_id, channel_to_add(update.message.text))
    await update.message.reply_text(reply)


def _saved_for_later(status: str, reply: str) -> str:
    """A channel sent before the profile exists: kept, checked right after setup."""
    if status == "refused":
        return f"{reply}\n\n{PROFILE_FIRST}"
    channel = m[0] if (m := re.search(r"@\w+", reply)) else "it"
    return f"Saved {channel} ✓ I'll check it for posts that fit you as soon as your profile is set up. Tap /start"


async def forwarded_post_msg(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """User forwarded a post from a channel: add that channel if it's new (easier than knowing its
    @username), and say what the post is and whether it fits them (read_forwarded_post). Before, an
    already followed channel only got "You're already monitoring @X" and the post itself was never read,
    so "what about this?" had nothing to go on."""
    if not _allowed(update, context):
        return
    message, user_id = update.message, _uid(update)
    _, username = forwarded_from_channel(message)
    if not username:
        await message.reply_text(PRIVATE_CHANNEL)
        return
    if not await _has_profile(user_id):  # kept, and scanned when setup ends (got_english)
        status, reply = await _add_channel(context, user_id, username, scan=False)
        await message.reply_text(_saved_for_later(status, reply))
        return
    status, reply = await _add_channel(context, user_id, username)
    if status != "already":  # added, or refused (cap, not a channel...): say so as before
        await message.reply_text(reply)
    try:
        await context.bot.send_chat_action(chat_id=update.effective_chat.id, action=ChatAction.TYPING)
        summary, keyboard, note = await read_forwarded_post(context, user_id, message, f"@{username}")
    except Exception:  # Gemini down, ...: the channel part above still worked
        logger.exception("Reading a forwarded post from @%s failed (user %s)", username, user_id)
        if status == "already":
            await message.reply_text(f"You're already monitoring @{username}. I couldn't read this post "
                                     "right now; ask me about it again in a minute.")
        return
    if summary:
        await message.reply_text(to_html(summary), parse_mode=ParseMode.HTML, reply_markup=keyboard)
        # in the chat memory, so a following "what about this?" (no Telegram Reply) means these #IDs
        await db.add_chat_message(user_id, "user", f"[forwarded a post from @{username}]")
        await db.add_chat_message(user_id, "assistant", summary + note, "forwarded_post")


def expand_bot_links(text: str, entities, reply_markup=None) -> str:
    """monitor.expand_links for a Bot API message (a forwarded copy): hidden links -> "label (url)",
    a custom emoji glued to letters -> "[?]", URL buttons -> "text: url" lines. Same output, so the copy
    usually equals the stored text. Offsets are UTF-16 code units (2 bytes each)."""
    raw = text.encode("utf-16-le")
    edits = []
    for e in entities or []:
        start, end = e.offset * 2, (e.offset + e.length) * 2
        if e.type == MessageEntity.TEXT_LINK and e.url:
            if e.url.rstrip("/") not in raw[start:end].decode("utf-16-le", errors="ignore").strip():
                edits.append((end, end, f" ({e.url})".encode("utf-16-le")))
        elif e.type == MessageEntity.CUSTOM_EMOJI:
            before = raw[start - 2:start].decode("utf-16-le", errors="ignore") if start else ""
            after = raw[end:end + 2].decode("utf-16-le", errors="ignore")
            if before.isalpha() or after.isalpha():
                edits.append((start, end, "[?]".encode("utf-16-le")))
    for start, end, replacement in sorted(edits, key=lambda x: (x[0], x[1]), reverse=True):
        raw = raw[:start] + replacement + raw[end:]
    expanded = raw.decode("utf-16-le")
    buttons = [f"{b.text}: {b.url}" for row in (getattr(reply_markup, "inline_keyboard", None) or [])
               for b in row if getattr(b, "url", None)]
    return expanded + ("\n\n" + "\n".join(buttons) if buttons else "")


async def read_forwarded_post(context, user_id: str, message, channel: str) -> tuple[str | None, object, str]:
    """(summary, keyboard) for a post the user forwarded. The text comes from the channel itself via the
    monitor's account when possible (exactly what the pipeline stored), else from the forwarded copy.
    A stored post (exact text, or the quoted-post lookup) costs no Gemini call, and a stored match for
    the user is reused; only a post the bot never read is extracted (1-2 calls) and scored."""
    import pipeline  # (lazy: keeps bot.py's imports light for tests that stub the pipeline)
    origin = message.forward_origin
    text, post_date = None, origin.date.date() if getattr(origin, "date", None) else None
    monitor = context.application.bot_data.get("monitor")
    if monitor is not None and getattr(origin, "message_id", None):
        if fetched := await monitor.fetch_post(channel, origin.message_id):
            text, post_date = fetched
    if not text:
        body = getattr(message, "text", None) or getattr(message, "caption", None) or ""
        entities = getattr(message, "entities", None) or getattr(message, "caption_entities", None)
        text = expand_bot_links(body, entities, getattr(message, "reply_markup", None))
    if not text.strip():
        return "This post has no text I can read (only media), so I can't tell what it offers.", None, ""
    row = await db.get_opportunity_by_raw_text(text)
    if row is None and (found := await db.find_opportunity_by_text(text, channel)) is not None:
        row = await db.get_opportunity_by_id(found["id"])
    if row is None:
        units = await pipeline.extract_units(text, channel, post_date)
    else:  # an old digest stored before list posts were split: split it now that someone asks
        units = (await pipeline.resplit_stored(row, row["raw_text"], channel, post_date)
                 or await pipeline.stored_units(row))
    profile = await db.get_user_profile(user_id)
    result = await pipeline.score_units(user_id, profile, units, reuse_matches=True)
    return forwarded_summary(result.get("items") or [result])


FAILURE_WORDS = (("deadline_passed", "the deadline has passed"), ("no_deadline", "the post states no deadline"),
                 ("country", "not open to your country"), ("fee", "the fee is above your limit"),
                 ("enrollment", "it needs current university enrollment"))


def _verdict(match: dict, opp: dict) -> str:
    """One plain line on how a stored match came out for the user, from the stored fields (no AI). The
    deadline is checked first, today, in code: a match stored while the post was open doesn't keep a
    closed or undated one "fitting"."""
    from models import deadline_kind
    if opp.get("is_opportunity", True):
        if opp.get("deadline_parsed") and str(opp["deadline_parsed"])[:10] < date.today().isoformat():
            return "✗ the deadline has passed"
        if deadline_kind(opp.get("deadline_parsed"), opp.get("deadline_raw"), opp.get("summary")) == "none":
            return "✗ the post states no deadline"
    failures = match.get("filter_failures") or []
    if not match.get("passed_hard_filters", True) and failures:
        reason = next((words for key, words in FAILURE_WORDS if failures[0].startswith(key)), None)
        return f"✗ {reason}" if reason else "✗ doesn't fit your profile"
    if match.get("eligibility") == "not_eligible":
        reason = match.get("eligibility_reason") or "you don't meet the requirements"
        return f"✗ not for you: {reason}"
    fit = match.get("fit_score") if match.get("fit_score") is not None else match.get("relevance_score")
    if fit is not None and fit < 50:
        return "✗ not really your field"
    if match.get("eligibility") == "unclear" or match.get("education_flag"):
        return f"⚠️ fits you, eligibility unclear: {match.get('eligibility_reason') or match.get('education_flag')}"
    return "✓ looks like a fit for you"


def _deadline_words(opp: dict) -> str:
    if not opp.get("deadline_parsed"):
        return "no deadline stated"
    deadline = date.fromisoformat(str(opp["deadline_parsed"])[:10])
    left = (deadline - date.today()).days
    when = f"{deadline.day} {deadline.strftime('%b')}"
    return f"closed {when}" if left < 0 else f"closes {when} ({left} day{'s' if left != 1 else ''} left)"


def _fits(match: dict, opp: dict) -> bool:
    return _verdict(match, opp).startswith(("✓", "⚠️"))


def forwarded_summary(results: list[dict]) -> tuple[str, object, str]:
    """(reply, keyboard, note for the chat memory) for a forwarded post, in code. Only what FITS is
    shown, without reasons (owner's choice: reasons only when the user asks why). The memory note
    also names the posts that don't fit, so "why not #4?" can be answered from the stored match."""
    if len(results) == 1:
        r = results[0]
        opp, match, oid = r["opportunity"], r["match"], r["opportunity_id"]
        if not opp.get("is_opportunity"):
            return "This post isn't an opportunity to apply to, so I don't track it.", None, ""
        if not _fits(match, opp):
            text = f"#{oid} {opp['title']} doesn't fit your profile."
            return text, None, ""
        check = "\nFits you, but check the eligibility rules first." if _verdict(match, opp).startswith("⚠️") else ""
        return f"#{oid} **{opp['title']}**\n{_deadline_words(opp)}{check}", action_keyboard(oid), ""
    fitting = [r for r in results if _fits(r["match"], r["opportunity"])]
    others = [r for r in results if r not in fitting]
    note = ("\n(Also in this post, not a fit, not shown: "
            + "; ".join(f"#{r['opportunity_id']} {r['opportunity']['title']} ({_verdict(r['match'], r['opportunity'])})"
                        for r in others) + ")") if others else ""
    if not fitting:
        return "Nothing from this post fits your profile.", None, note
    lines = [f"From this post, {'this fits' if len(fitting) == 1 else 'these fit'} you:"]
    for r in fitting:
        unclear = " · check eligibility first" if _verdict(r["match"], r["opportunity"]).startswith("⚠️") else ""
        lines += ["", f"#{r['opportunity_id']} **{r['opportunity']['title']}**",
                  f"{_deadline_words(r['opportunity'])}{unclear}"]
    return "\n".join(lines), None, note


async def _run_backfill(monitor, channel: str | list[str], user_id: str, bot) -> None:
    """monitor.backfill() sends the notifications itself; a total failure is only logged (users never
    see scan status messages). New posts from the channel are still checked live."""
    try:
        await monitor.backfill(channel, user_id, bot)
    except Exception:  # e.g. Telegram refused to list the channel's history
        logger.exception("Backfill failed for %s (user %s)", channel, user_id)


# ---------------------------------------------------------------- /saved, /deadlines, /help


async def saved_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update, context):
        return
    result = await tools.get_saved(_uid(update))
    closed = result["closed_count"]
    hidden = f"\n\n({closed} saved with a passed deadline hidden.)" if closed else ""
    if not result["count"]:
        await update.message.reply_text(("No open saved opportunities." + hidden) if closed
                                        else "You haven't saved anything yet. Tap Save under a notification.")
        return
    body = "\n\n".join(format_opportunity_line(o) for o in result["opportunities"])
    await _send(update.message, f"Saved ({result['count']}):\n\n{body}{hidden}")


async def deadlines_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/deadlines [days] - saved opportunities due within N days (default 7)."""
    if not _allowed(update, context):
        return
    days = int(context.args[0]) if context.args and context.args[0].isdigit() else 7
    result = await tools.get_deadlines(_uid(update), days)
    if not result["count"]:
        await update.message.reply_text(f"No saved deadlines in the next {days} days. Try /deadlines 30")
        return
    body = "\n\n".join(format_opportunity_line(o) for o in result["opportunities"])
    await _send(update.message, f"Deadlines in the next {days} days:\n\n{body}")


# ---------------------------------------------------------------- /reminders, /memory


async def _reminders_view(user_id: str) -> tuple[str, InlineKeyboardMarkup | None]:
    result = await tools.list_reminders(user_id)
    footer = ("Saved opportunities also get automatic deadline alerts 7, 3 and 1 days before and on the day. "
              "To add a reminder, just write e.g. \"remind me about #26 on Friday\".")
    if not result["count"]:
        return f"No reminders scheduled.\n\n{footer}", None
    lines, rows = [], []
    for r in result["reminders"]:
        what = " · ".join(x for x in (f"#{r['opportunity_id']} {r.get('title') or ''}".strip()
                                      if r.get("opportunity_id") else None, r.get("note")) if x)
        lines.append(f"{r['remind_on']}: {what}")
        rows.append([InlineKeyboardButton(f"✕ Cancel {r['remind_on']}", callback_data=f"rmrem:{r['reminder_id']}")])
    return f"Scheduled reminders:\n\n" + "\n".join(lines) + f"\n\n{footer}", InlineKeyboardMarkup(rows)


async def reminders_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update, context):
        return
    text, markup = await _reminders_view(_uid(update))
    await update.message.reply_text(text, reply_markup=markup, disable_web_page_preview=True)


async def _memory_view(user_id: str) -> tuple[str, InlineKeyboardMarkup | None]:
    notes = await db.get_memories(user_id)
    if not notes:
        return ("I don't remember anything about you yet (besides your /start profile).\n\nTell me things "
                "like \"remember that I prefer online programs\" or \"I already applied to Livops\"."), None
    # The note's real ID (not 1, 2, 3...): the agent knows notes by ID, so "forget note 12" means this one.
    lines = [f"[{m['id']}] {m['text']}" for m in notes]
    rows = [[InlineKeyboardButton(f"✕ Forget [{m['id']}]", callback_data=f"rmmem:{m['id']}")] for m in notes]
    return ("What I remember about you (used for answers and for scoring new posts):\n\n" + "\n".join(lines)
            + '\n\nTap a button, or say e.g. "forget note ' + str(notes[0]["id"]) + '".'), InlineKeyboardMarkup(rows)


async def memory_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update, context):
        return
    text, markup = await _memory_view(_uid(update))
    await update.message.reply_text(text, reply_markup=markup)


async def digest_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """The weekly digest on demand, plus when it's sent automatically."""
    if not _allowed(update, context):
        return
    import digest  # lazy: digest -> reminders -> bot
    user_id = _uid(update)
    today = date.today()
    text = await digest.build_digest(user_id, today) or (
        "📬 Nothing for a digest right now: no open opportunities from the last 7 days that you haven't "
        f"decided on, and no saved deadlines in the next {digest.SAVED_WINDOW} days.")
    settings = await db.get_digest_settings(user_id)
    schedule = (f"Sent automatically every {digest.WEEKDAYS[settings['weekday']].capitalize()} morning. "
                'Change it in chat: "send the digest on Fridays" or "turn off the weekly digest".'
                if settings["enabled"] else 'The automatic weekly digest is off. Say "turn on the weekly digest" to restart it.')
    await update.message.reply_text(to_html(text + "\n\n" + schedule), parse_mode=ParseMode.HTML,
                                    disable_web_page_preview=True)


async def pause_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Stop everything the bot sends on its own until /resume (pause.py)."""
    if not _allowed(update, context):
        return
    await db.set_pause(_uid(update))
    await update.message.reply_text(
        "⏸ Paused: no notifications, deadline alerts, reminders or digest until you send /resume. "
        "I keep reading your channels, so nothing is lost: I'll list what matched when you resume.")


async def resume_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update, context):
        return
    today = date.today()
    resumed = await pause.resume(_uid(update), today)
    head = "▶️ Notifications are back on." if resumed["was_paused"] else "▶️ Notifications weren't paused."
    await update.message.reply_text(to_html(head + "\n\n" + pause.missed_text(resumed, today)),
                                    parse_mode=ParseMode.HTML, disable_web_page_preview=True)


FEEDBACK_MAX = 2000  # characters kept from one feedback message


def _owner_id() -> int | None:
    """The bot owner's Telegram id (TELEGRAM_OWNER_ID in .env): receives /feedback, may use /feedbacks."""
    value = os.environ.get("TELEGRAM_OWNER_ID", "").strip()
    return int(value) if value.lstrip("-").isdigit() else None


async def feedback_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/feedback <text>, or /feedback alone and the text in the next message. The user then chooses
    to send it with their name or anonymously (fb:named / fb:anon buttons)."""
    if not _allowed(update, context):
        return
    parts = re.split(r"\s", update.message.text or "", maxsplit=1)
    text = parts[1].strip() if len(parts) > 1 else ""
    if not text:
        context.user_data["awaiting_feedback"] = True
        await update.message.reply_text("What would you like to tell me? Write it in your next message: "
                                        "what works, what doesn't, what you'd like the bot to do.")
        return
    await _ask_feedback_mode(update.message, context, text)


async def _ask_feedback_mode(message, context: ContextTypes.DEFAULT_TYPE, text: str) -> None:
    context.user_data["feedback_draft"] = text[:FEEDBACK_MAX]
    await message.reply_text(
        "How should I send it?",
        reply_markup=InlineKeyboardMarkup([
            [InlineKeyboardButton("Send with my name", callback_data="fb:named"),
             InlineKeyboardButton("Send anonymously", callback_data="fb:anon")],
            [InlineKeyboardButton("Cancel", callback_data="fb:cancel")]]))


async def _send_feedback(query, context: ContextTypes.DEFAULT_TYPE, mode: str) -> None:
    """Store the draft and forward it to the owner. Anonymous: no id or name is stored, forwarded or logged."""
    draft = context.user_data.pop("feedback_draft", None)
    if mode == "cancel":
        await query.edit_message_text("Feedback cancelled.")
        return
    if not draft:  # e.g. the bot restarted in between (drafts live in memory)
        await query.edit_message_text("That feedback draft expired. Please send /feedback again.")
        return
    user, name, user_id = query.from_user, None, None
    if mode == "named":
        name = user.full_name + (f" (@{user.username})" if user.username else "")
        user_id = str(user.id)
    await db.add_feedback(draft, user_id, name)
    logger.info("Feedback received (%s)", "named" if name else "anonymous")
    owner = _owner_id()
    if owner is not None and user.id != owner:  # the owner's own feedback isn't echoed back to them
        try:  # plain text on purpose: the user's words are never parsed as formatting
            await context.bot.send_message(owner, f"📝 Feedback from {name or 'an anonymous user'}:\n\n{draft}")
        except TelegramError as exc:  # stored anyway: /feedbacks shows it
            logger.warning("Couldn't forward feedback to the owner: %s", exc)
    await query.edit_message_text("Thank you! Your feedback was sent ✓")


async def feedbacks_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Owner only: the latest feedback."""
    if update.effective_user is None or update.effective_user.id != _owner_id():
        return  # for everyone else the command doesn't exist
    rows = await db.recent_feedback(20)
    if not rows:
        await update.message.reply_text("No feedback yet.")
        return
    lines = [f"#{r['id']} {str(r['created_at'])[:16]} · {r['name'] or 'anonymous'}\n{r['text'][:500]}" for r in rows]
    for chunk in _chunks("Latest feedback (newest first):\n\n" + "\n\n".join(lines)):
        await update.message.reply_text(chunk)


async def deletemydata_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Asks for confirmation first (del:yes / del:no): deleting can't be undone."""
    if not _allowed(update, context):
        return
    await update.message.reply_text(
        "This permanently deletes everything I store about you: your profile, channels, saved and dismissed "
        "opportunities, notifications, reminders, memory notes, chat history and feedback sent with your name. "
        "It can't be undone. Delete everything?",
        reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton("Yes, delete everything", callback_data="del:yes"),
                                            InlineKeyboardButton("Cancel", callback_data="del:no")]]))


async def _delete_my_data(query, context: ContextTypes.DEFAULT_TYPE, answer: str) -> None:
    if answer != "yes":
        await query.edit_message_text("Nothing was deleted.")
        return
    user_id = query.from_user.id
    deleted = await db.delete_user_data(str(user_id))
    context.user_data.clear()  # in-memory /start answers, feedback draft
    logger.info("A user deleted their data (%d rows)", sum(deleted.values()))
    still_allowed = user_id in (_env_allowed_ids())
    if not still_allowed:  # their invite record is gone too
        context.application.bot_data.get("allowed_users", set()).discard(user_id)
    await query.edit_message_text(
        "Done: everything I stored about you is deleted. "
        + ("Send /start to begin again." if still_allowed
           else "To use the bot again, open the invite link and send /start."))


def _env_allowed_ids() -> set[int]:
    return {int(x) for x in os.environ.get("TELEGRAM_ALLOWED_USERS", "").replace(" ", "").split(",")
            if x.lstrip("-").isdigit()}


def _paid_cost(g: dict) -> float | None:
    """Dollars the counted tokens would cost on a paid key, if the owner set the current prices in .env
    (GEMINI_PRICE_INPUT / GEMINI_PRICE_OUTPUT = $ per 1M tokens, from Google's pricing page). Prices change,
    so none are built in."""
    try:
        price_in = float(os.environ["GEMINI_PRICE_INPUT"])
        price_out = float(os.environ["GEMINI_PRICE_OUTPUT"])
    except (KeyError, ValueError):
        return None
    return (g["input_tokens"] * price_in + g["output_tokens"] * price_out) / 1_000_000


async def stats_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Owner only: is anyone actually using it? Totals for the last 7 days + one line per user (no names)."""
    if update.effective_user is None or update.effective_user.id != _owner_id():
        return
    s, g = await db.usage_stats(7), await db.gemini_usage(7)
    active_users = max(1, s["active"])
    lines = [
        f"📊 Last {s['days']} days",
        f"Users: {s['users']} total, {s['joined']} new, {s['active']} active",
        f"Notifications sent: {s['notified']}",
        f"Saved: {s['saved']} · Applied: {s['applied']} · Dismissed: {s['dismissed']}",
        f"Feedback: {s['feedback']} (see /feedbacks)",
        "",
        f"🤖 Gemini, last {g['days']} days: {g['calls']} calls ({g['today']} today, busiest day {g['busiest_day']})",
        "By purpose: " + (", ".join(f"{k} {v}" for k, v in g["by_purpose"].items()) or "-"),
        f"Rate-limited (HTTP 429): {g['rate_limited']} ({g['rate_limited_today']} today) · other failures: {g['failed']}",
        f"Tokens: {g['input_tokens']:,} in · {g['output_tokens']:,} out"
        + (f" · ≈ ${cost:.2f} at paid prices" if (cost := _paid_cost(g)) is not None else ""),
        f"Per active user: ≈ {g['calls'] / active_users:.0f} calls a week",
        "",
        "Per user (by join date): joined · channels · notified · taps/notif · saved · applied · msgs · "
        "Gemini calls (7 days) · last active",
    ]
    for i, u in enumerate(s["per_user"], 1):
        taps = (u["taps"] + u["details"]) / u["notified"] if u["notified"] else 0
        calls = g["per_user"].get(str(u["user_id"]), 0)
        lines.append(f"{i}. {str(u['joined'])[:10]} · {u['channels']} ch · {u['notified']} notif · {taps:.0%} taps · "
                     f"{u['saved']} saved · {u['applied']} applied · {u['messages']} msgs · {calls:.0f} calls · "
                     f"{str(u['last_active'] or '-')[:10]}")
    lines += ["", "taps/notif = Save, Dismiss, I applied or Details per notification: the share they actually react to. "
              "Reading isn't visible to bots, so 0% can still mean they read and ignore."]
    for chunk in _chunks("\n".join(lines)):
        await update.message.reply_text(chunk)


async def statshere_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Owner only: /statshere in a private group (the owner + this bot) -> yesterday's stats line is
    posted there every morning (analytics.send_daily_report). "/statshere off" stops it; "/statshere now"
    posts yesterday's line at once."""
    if update.effective_user is None or update.effective_user.id != _owner_id():
        return
    import analytics
    arg = (context.args[0].lower() if getattr(context, "args", None) else "")
    chat = update.effective_chat
    if arg == "off":
        await db.set_setting("stats_chat", None)
        await update.message.reply_text("Daily stats stopped. /statshere in a group starts them again.")
        return
    if arg == "now":
        await update.message.reply_text(await analytics.daily_line(date.today() - timedelta(days=1)))
        return
    if chat.type == "private":
        await update.message.reply_text(
            "Send /statshere in a private GROUP with just you and me (create a group, add me, send it there), "
            "so the daily stats don't mix with this chat. /statshere now shows yesterday's line here.")
        return
    await db.set_setting("stats_chat", str(chat.id))
    await update.message.reply_text(
        f"Daily stats will be posted here every morning from {analytics.REPORT_HOUR}:00 (about yesterday). "
        "/statshere now = yesterday's line now, /statshere off = stop.")


async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "/start - set up your profile\n/channels - channels I monitor for you (add one by sending its @username "
        "or forwarding a post from it)\n/saved - your saved "
        "opportunities\n/deadlines [days] - upcoming deadlines (default 7)\n/reminders - scheduled reminders"
        "\n/digest - your weekly digest, now\n/pause, /resume - stop / restart my messages\n/memory - what I remember about you\n/feedback - tell the developer what you think (with your name or anonymously)\n/deletemydata - delete everything I store about you\n\nOr just write to me in Uzbek, Russian or English, e.g. "
        "\"remind me about #26 on Friday\"."
    )


# ---------------------------------------------------------------- free text -> agent


def replied_text(message) -> str | None:
    """The text of the message this one replies to (Telegram's Reply), for the agent; None if not a reply."""
    replied = getattr(message, "reply_to_message", None)
    if replied is None:
        return None
    text = replied.text or replied.caption
    if not text:
        return None
    who = "the bot" if getattr(replied.from_user, "is_bot", False) else "the user"
    if part := highlighted(message):
        return f"(from {who}) {text}\n[THE USER HIGHLIGHTED ONLY THIS PART; the question is about it: \"{part}\"]"
    return f"(from {who}) {text}"


def highlighted(message) -> str | None:
    """The part of the replied-to message the user selected (Telegram's quote reply), or None.
    Seen: "what about this one" with only "Hong Kong University Summer Institute" highlighted in a list
    post was answered about the post's first item (ESPR)."""
    quote = getattr(message, "quote", None)
    text = getattr(quote, "text", None)
    return text.strip() if isinstance(text, str) and text.strip() else None


async def quoted_post_tag(message) -> str:
    """For a reply to a channel post (forwarded by the user, or the bot's copy in a notification), the
    stored opportunity it is, looked up in code (db.find_opportunity_by_text), so the agent never guesses
    an ID (it once answered about ESPR but fetched #287, an unrelated post). '' when not applicable:
    not a reply, or the quoted message already names a #ID (a bot list / notification footer)."""
    replied = getattr(message, "reply_to_message", None)
    text = replied and (replied.text or replied.caption)
    if not text or re.search(r"#\d+", text):
        return ""
    is_forward, channel = forwarded_from_channel(replied)
    markup = getattr(replied, "reply_markup", None)
    is_bot_copy = getattr(replied.from_user, "is_bot", False) and any(  # notification part 1: "View in channel"
        getattr(b, "url", None) for row in (getattr(markup, "inline_keyboard", None) or []) for b in row)
    if not is_forward and not is_bot_copy:
        return ""  # the user's own message: nothing to look up
    found = await db.find_opportunity_by_text(text, channel)
    if found is None:
        return ("[BOT: this quoted post is NOT in the bot's database, so it has no ID; never name or guess one. "
                "Answer from the quoted text; it can't be saved or tracked.] ")
    user_id = str(message.from_user.id) if getattr(message, "from_user", None) else None
    items = await db.get_post_items(found["id"]) or await _resplit_quoted(found["id"], channel, user_id)
    if items:  # a list post, split into its opportunities
        listed, fitting = [], []
        for o in items:
            match = await db.get_latest_match(o["id"], user_id) if user_id else None
            verdict = _verdict(match, o) if match else "not checked for the user yet"
            listed.append(f"#{o['id']} \"{o['title']}\" ({_deadline_words(o)}; {verdict})")
            if verdict.startswith(("✓", "⚠️")):
                fitting.append(f"#{o['id']}")
        # Decided in code: seen, an item marked "✗ no deadline" answered as the one that fits.
        fits = (f"Fit for this user: {', '.join(fitting)} only; every ✗ item does NOT fit, never call it a fit."
                if fitting else "NONE of these fit this user: say so; never present any of them as a fit.")
        part = highlighted(message)
        meant = next((o for o in items if part and (db.same_titled(part, o["title"])
                                                    or o["title"].lower() in part.lower()
                                                    or part.lower() in o["title"].lower())), None)
        focus = (f" The user highlighted #{meant['id']} \"{meant['title']}\": the question is about #{meant['id']} ONLY."
                 if meant else "")
        return (f"[BOT: this quoted post lists several opportunities, stored separately: {'; '.join(listed)}. "
                f"{fits}{focus} Answer about exactly these IDs (the one the user means, or each), using these "
                "verdicts; never present other opportunities as if they were in this list.] ")
    if not found["is_opportunity"]:
        # Seen: "nothing from that post fits your profile" for a digest the bot had never matched at all.
        return (f"[BOT: this quoted post is stored as #{found['id']} but the bot read it as NOT an opportunity "
                f"(kind: {found.get('type') or 'other'}; \"{found['title']}\"), so it was never matched to the "
                "user's profile. Say that plainly (e.g. that you read it as a digest/announcement, not something "
                "to apply to); do NOT say nothing in it fits their profile.] ")
    # Seen: "anything that fits me from these?" under a one-opportunity post -> a search, shown as "from your list".
    return (f"[BOT: this quoted post is stored opportunity #{found['id']} \"{found['title']}\"; use this ID. "
            "Answer about this post only; if you also suggest other opportunities, say clearly they are NOT "
            "from this post.] ")


async def _resplit_quoted(opportunity_id: int, channel: str | None, user_id: str | None) -> list[dict]:
    """A quoted post stored before list posts were split: split it now (pipeline.resplit_stored, once per
    post) and match the items for this user, so the tag can list them with verdicts. [] if it isn't a
    list post; any failure -> [] (the answer goes on with the stored row)."""
    import pipeline
    try:
        row = await db.get_opportunity_by_id(opportunity_id)
        units = row and await pipeline.resplit_stored(row, row["raw_text"], channel or row.get("source_channel"))
        if not units:
            return []
        if user_id and (profile := await db.get_user_profile(user_id)) is not None:
            await pipeline.score_units(user_id, profile, units, reuse_matches=True)
        return [o for u in units if (o := await db.get_opportunity_by_id(u.id)) is not None]
    except Exception:
        logger.exception("Couldn't split quoted post #%s", opportunity_id)
        return []


# Debouncer: people often split one request over several quick messages ("any internships" / "in
# germany" / "paid ones"). Each message restarts a timer; when the user has been quiet this long, the
# collected messages go to the agent as ONE message (one answer, fewer Gemini calls). 0 = off (tests).
DEBOUNCE_SECONDS = float(os.environ.get("CHAT_DEBOUNCE", "5"))
_pending: dict[str, list] = {}       # user -> messages waiting for the quiet period
_generation: dict[str, int] = {}     # user -> number of the newest message (older timers give up)
_answer_locks: dict[str, asyncio.Lock] = {}  # one agent answer at a time per user


async def text_msg(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update, context):
        return
    message = update.message
    if message is None or not message.text:  # handlers only take new messages, but be safe
        return
    if context.user_data.pop("awaiting_feedback", False):  # the text after a bare /feedback
        await _ask_feedback_mode(message, context, message.text)
        return
    user_id, chat_id = _uid(update), update.effective_chat.id
    if not await _has_profile(user_id):  # setup is mandatory: no AI answer for an empty profile
        await message.reply_text(PROFILE_FIRST)
        return
    if DEBOUNCE_SECONDS <= 0:
        await _answer(context, user_id, chat_id, [message])
        return
    # Collect and return at once: PerUserProcessor handles one user's updates in order, so waiting here
    # would hold back the very message we want to merge.
    first = not _pending.get(user_id)
    _pending.setdefault(user_id, []).append(message)
    _generation[user_id] = generation = _generation.get(user_id, 0) + 1
    if first:
        await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
    context.application.create_task(_answer_when_quiet(context, user_id, chat_id, generation))


async def _answer_when_quiet(context, user_id: str, chat_id: int, generation: int) -> None:
    await asyncio.sleep(DEBOUNCE_SECONDS)
    if _generation.get(user_id) != generation:  # a newer message came: its own timer answers
        return
    messages = _pending.pop(user_id, [])
    if not messages:
        return
    try:
        async with _answer_locks.setdefault(user_id, asyncio.Lock()):
            await _answer(context, user_id, chat_id, messages)
    except Exception:  # (a background task: nobody else would log it)
        logger.exception("Answering %d message(s) failed (user %s)", len(messages), user_id)


async def _answer(context, user_id: str, chat_id: int, messages: list) -> None:
    """One agent answer for one or more consecutive messages (joined by newlines), sent as a reply to
    the last. A Telegram Reply in any of them gives the quoted context (the newest one wins)."""
    last = messages[-1]
    await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
    if len(messages) > 1:
        logger.info("Debounce: %d messages from %s answered together", len(messages), user_id)
    ids: list[int] = []
    try:
        quoting = next((m for m in reversed(messages) if replied_text(m)), None)
        replying = None
        if quoting is not None:
            replying = await quoted_post_tag(quoting) + replied_text(quoting)
        text = "\n".join(m.text for m in messages)
        reply = await handle_message(user_id, text, replying, buttons_out=ids)
    except Exception:
        logger.exception("Agent failed")
        reply, ids = "Sorry, something went wrong (the AI service may be busy). Please try again in a minute.", []
    await _send(last, reply or "Sorry, I couldn't process that. Try again.",
                reply_markup=details_keyboard(ids) if reply else None)

DETAILS_PER_ROW = 4


def details_keyboard(ids: list[int]) -> InlineKeyboardMarkup | None:
    """One "#ID" button per opportunity in a chat reply; tap = the same details card as a notification's
    Details button (no AI call)."""
    if not ids:
        return None
    buttons = [InlineKeyboardButton(f"#{i}", callback_data=f"details:{i}") for i in ids]
    return InlineKeyboardMarkup([buttons[k:k + DETAILS_PER_ROW] for k in range(0, len(buttons), DETAILS_PER_ROW)])


# ---------------------------------------------------------------- inline buttons


async def button(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    if not _allowed(update, context):
        await query.answer("Private bot")
        return
    user_id = _uid(update)
    kind, _, value = (query.data or "").partition(":")

    if kind in ("save", "dismiss"):
        tool = tools.save_opportunity if kind == "save" else tools.dismiss_opportunity
        result = await tool(user_id, int(value))
        if "error" in result:
            await query.answer(result["error"], show_alert=True)
            return
        state = "saved" if kind == "save" else "dismissed"
        await query.answer("Saved ✓" if kind == "save" else "Dismissed. Why? (optional)")
        await query.edit_message_reply_markup(
            reply_markup=action_keyboard(int(value), state, ask_reason=kind == "dismiss"))
    elif kind == "why":  # value = "<opp_id>:<reason code>"
        opp_id, _, reason = value.partition(":")
        if reason in DISMISS_REASON_LABELS:
            await db.set_dismiss_reason(int(opp_id), user_id, reason)
        await query.answer("Thanks, noted. I'll use this to pick better posts.")
        await query.edit_message_reply_markup(reply_markup=action_keyboard(int(opp_id), "dismissed"))
    elif kind == "details":
        await query.answer()
        result = await tools.get_opportunity_details(user_id, int(value), source="button")
        if "error" in result:
            await _send(query.message, result["error"])
            return
        state = await db.latest_action(int(value), user_id)  # the card shows what they already did
        await _send(query.message, format_details(result["opportunity"]),
                    reply_markup=action_keyboard(int(value), state, details=False))
    elif kind == "applied":  # from a reminder: stops its deadline alerts
        result = await tools.mark_applied(user_id, int(value))
        if "error" in result:
            await query.answer(result["error"], show_alert=True)
            return
        await query.answer("Marked as applied ✓ No more deadline alerts for it. Good luck!")
        await query.edit_message_reply_markup(reply_markup=InlineKeyboardMarkup([[
            InlineKeyboardButton("✓ Applied", callback_data="noop"),
            InlineKeyboardButton("Details", callback_data=f"details:{value}")]]))
    elif kind == "rmrem":
        cancelled = await db.cancel_reminder(user_id, int(value))
        await query.answer("Reminder cancelled" if cancelled else "Already sent or cancelled")
        text, markup = await _reminders_view(user_id)
        await query.edit_message_text(text, reply_markup=markup, disable_web_page_preview=True)
    elif kind == "del":
        await query.answer()
        await _delete_my_data(query, context, value)
    elif kind == "fb":
        await query.answer()
        await _send_feedback(query, context, value)
    elif kind == "rmmem":
        forgotten = await db.delete_memory(user_id, int(value))
        await query.answer("Forgotten" if forgotten else "Already forgotten")
        text, markup = await _memory_view(user_id)
        await query.edit_message_text(text, reply_markup=markup)
    elif kind == "rmchan":
        removed = await db.remove_channel(user_id, value)
        await query.answer(f"Removed {value}" if removed else "Already removed")
        text, markup = await _channels_view(user_id)
        await query.edit_message_text(text, reply_markup=markup)
    else:  # "noop": a button showing a finished state
        await query.answer()


# ---------------------------------------------------------------- notifications (called by monitor)


SCAN_SUMMARY_MAX = 5  # opportunities shown in the one message after a channel scan


def _scan_rank(unit: dict) -> tuple:
    """Best first: a moved save, then fit score, then the sooner deadline."""
    match, opp = unit.get("match") or {}, unit.get("opportunity") or {}
    score = match.get("fit_score") if match.get("fit_score") is not None else match.get("relevance_score")
    return (not unit.get("extends_saved"), -(score or 0), str(opp.get("deadline_parsed") or "9999"))


def scan_summary(channels: list[str], units: list[dict]) -> tuple[str, list[int], str]:
    """(message, #IDs for buttons, chat-memory note) after scanning newly added channels: the best
    SCAN_SUMMARY_MAX, listed soonest deadline first, instead of one notification per match."""
    ranked = sorted({u["opportunity_id"]: u for u in units}.values(), key=_scan_rank)
    shown = sorted(ranked[:SCAN_SUMMARY_MAX], key=lambda u: str((u.get("opportunity") or {}).get("deadline_parsed") or "9999"))
    rest = ranked[SCAN_SUMMARY_MAX:]
    several = len({u.get("scan_channel") for u in units}) > 1 or len(channels) > 1
    source = "your channels" if several else channels[0]
    if rest:
        head = f"From {source}, the best {len(shown)} of {len(ranked)} that fit you:"
    else:
        head = f"From {source}, {'this one fits' if len(ranked) == 1 else 'these fit'} you:"
    lines = [head]
    for u in shown:
        opp = u.get("opportunity") or {}
        check = " · check eligibility first" if _verdict(u.get("match") or {}, opp).startswith("⚠️") else ""
        where = f" · {u['scan_channel']}" if several and u.get("scan_channel") else ""
        lines += ["", f"#{u['opportunity_id']} **{opp.get('title', '')}**", f"{_deadline_words(opp)}{check}{where}"]
    lines += ["", "Tap a number for the details, the link and Save."]
    if rest:
        lines[-1] += (f" {len(rest)} more fit you too: ask me \"show me the rest\""
                      + (f" or \"more from {channels[0]}\"." if len(channels) == 1 else "."))
    note = ("\n(Also found in this scan, not shown: "
            + "; ".join(f"#{u['opportunity_id']} {(u.get('opportunity') or {}).get('title', '')}" for u in rest[:20])
            + ")") if rest else ""
    return "\n".join(lines), [u["opportunity_id"] for u in shown], note


async def send_scan_summary(bot, user_id: str, channels: list[str], found: list[tuple]) -> bool:
    """The one message after a channel scan (monitor.backfill_channels). found = (message, result) per
    match, already claimed as notified. Not delivered -> every claim is released (a later scan or live
    post can send them)."""
    units = [unit for _, unit in found]
    text, ids, note = scan_summary(channels, units)
    try:
        try:
            await bot.send_message(chat_id=int(user_id), text=to_html(text), parse_mode=ParseMode.HTML,
                                   reply_markup=details_keyboard(ids), disable_web_page_preview=True)
        except BadRequest:  # HTML Telegram won't accept: plain
            await bot.send_message(chat_id=int(user_id), text=text, reply_markup=details_keyboard(ids),
                                   disable_web_page_preview=True)
    except Exception:
        logger.exception("Scan summary for %s not delivered; %d match(es) released", user_id, len(units))
        for unit in units:
            await db.release_notification(unit["opportunity_id"], user_id)
        return False
    await db.add_chat_message(user_id, "assistant", text + note, "scan_summary")  # "show me the rest" works
    await db.log_sent(user_id, "scan_summary")
    return True


async def send_notification(bot, user_id: str, post_text: str, post_entities: list[MessageEntity],
                            channel_username: str, message_id: int, result: dict) -> None:
    """1) the original post, formatting intact, + 'View in channel'; 2) score/explanation + actions.
    A list post with several notified opportunities: the post only once (result["post_already_sent"]
    on the later ones), then one message per opportunity."""
    chat_id = int(user_id)
    link = f"https://t.me/{channel_username.lstrip('@')}/{message_id}"
    view = InlineKeyboardMarkup([[InlineKeyboardButton("View in channel", url=link)]])
    if not result.get("post_already_sent"):
        try:
            await bot.send_message(chat_id=chat_id, text=post_text, entities=post_entities or None, reply_markup=view)
        except BadRequest:  # an entity Telegram won't accept from a bot: send the text without formatting
            logger.warning("Resending post %s without entities", link)
            await bot.send_message(chat_id=chat_id, text=post_text, reply_markup=view)
    await bot.send_message(
        chat_id=chat_id, text=to_html(format_score(result)), parse_mode=ParseMode.HTML,
        reply_markup=action_keyboard(result["opportunity_id"]),
    )
    await db.log_sent(user_id, "notification", 1 if result.get("post_already_sent") else 2)


# ---------------------------------------------------------------- wiring


# The menu Telegram shows when the user types "/". Telegram picks the description list matching the
# user's app language (language_code); None = the default for every other language.
COMMANDS = ("start", "channels", "saved", "deadlines", "reminders", "digest", "pause", "resume", "memory", "feedback",
            "deletemydata", "help", "cancel")
COMMAND_DESCRIPTIONS = {
    None: ("Set up or redo your profile", "Channels I monitor for you (add / remove)",
           "Your saved opportunities", "Saved deadlines coming up (e.g. /deadlines 30)",
           "Your scheduled reminders", "Your weekly digest, now",
           "Stop my messages for now", "Start my messages again", "What I remember about you",
           "Tell the developer what you think", "Delete everything I store about you", "How to use this bot",
           "Stop the profile setup"),
    "uz": ("Profilni sozlash yoki qayta to'ldirish", "Kuzatiladigan kanallar (qo'shish / o'chirish)",
           "Saqlangan imkoniyatlar", "Yaqinlashayotgan dedlaynlar (masalan /deadlines 30)",
           "Rejalashtirilgan eslatmalar", "Haftalik dayjest, hozir",
           "Xabarlarni vaqtincha to'xtatish", "Xabarlarni qayta yoqish", "Siz haqingizda nimalarni eslab qolganim",
           "Fikr-mulohaza yuborish", "Men saqlagan barcha ma'lumotlaringizni o'chirish", "Botdan foydalanish",
           "Profil sozlashni to'xtatish"),
    "ru": ("Настроить или заново заполнить профиль", "Каналы, которые я отслеживаю (добавить / удалить)",
           "Сохранённые возможности", "Ближайшие дедлайны (например /deadlines 30)",
           "Запланированные напоминания", "Еженедельная сводка сейчас",
           "Приостановить сообщения", "Снова присылать сообщения", "Что я о вас помню",
           "Отправить отзыв разработчику", "Удалить все мои данные", "Как пользоваться ботом",
           "Остановить настройку профиля"),
}


async def set_commands(bot) -> None:
    """Register the "/" menu with Telegram (once per start; failures only logged)."""
    for language, descriptions in COMMAND_DESCRIPTIONS.items():
        try:
            await bot.set_my_commands([BotCommand(c, d) for c, d in zip(COMMANDS, descriptions)], language_code=language)
        except TelegramError as exc:
            logger.warning("Couldn't set the command menu (%s): %s", language or "default", exc)


CONNECT_RETRIES = 3  # extra attempts when a connection to Telegram can't be opened


def _telegram_request(pool_size: int) -> HTTPXRequest:
    """HTTP client for Bot API calls: longer timeouts than PTB's 5 s, and automatic retries of failed
    CONNECTIONS. Only connecting is retried (httpx's `retries` covers ConnectError/ConnectTimeout), so
    a request that may have reached Telegram is never sent twice -> no duplicate messages.
    The transport carries the pool limit because a custom transport replaces PTB's own."""
    transport = httpx.AsyncHTTPTransport(retries=CONNECT_RETRIES, limits=httpx.Limits(max_connections=pool_size))
    return HTTPXRequest(connect_timeout=15.0, read_timeout=20.0, write_timeout=20.0, pool_timeout=10.0,
                        httpx_kwargs={"transport": transport})


async def on_error(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Network blips get one log line instead of a traceback; anything else is logged in full.
    (A step of /start that failed to send its next question stays on that step: the user just
    answers again.)"""
    error = context.error
    if isinstance(error, NetworkError):  # includes TimedOut
        logger.warning("Telegram network problem, update skipped: %s: %s", type(error).__name__, error)
    else:
        logger.error("Unhandled error while processing an update", exc_info=error)


class PerUserProcessor(BaseUpdateProcessor):
    """Updates from DIFFERENT users run in parallel (up to max_concurrent_updates at once); one user's
    updates still run one after another, in order. PTB's default handles every update sequentially:
    with 30 people writing at once, the 30th waited for 29 agent replies (~2 Gemini calls each)."""

    def __init__(self, max_concurrent_updates: int):
        super().__init__(max_concurrent_updates)
        self._locks: dict[int, asyncio.Lock] = {}

    async def do_process_update(self, update: object, coroutine) -> None:
        user = getattr(update, "effective_user", None)
        if user is None:  # no user (e.g. a channel post): nothing to keep in order
            await coroutine
            return
        async with self._locks.setdefault(user.id, asyncio.Lock()):
            await coroutine

    async def initialize(self) -> None:
        pass

    async def shutdown(self) -> None:
        pass


def build_application(token: str, allowed_users: set[int] | None = None, invite_code: str | None = None) -> Application:
    app = (Application.builder().token(token)
           .request(_telegram_request(pool_size=256))  # PTB's default pool size
           .get_updates_request(_telegram_request(pool_size=1))  # polling uses one connection
           .concurrent_updates(PerUserProcessor(UPDATE_CONCURRENCY))
           .build())
    app.bot_data["allowed_users"] = set(allowed_users or set())
    app.bot_data["invite_code"] = invite_code or None
    app.add_error_handler(on_error)

    # UpdateType.MESSAGE: new messages only. Without it, an EDITED message also reaches these
    # handlers, with update.message = None (the text is in update.edited_message) -> crashes.
    # ChatType.PRIVATE: the bot also sits in the owner's stats group (/statshere); messages there
    # (e.g. a reply to the daily line) must not reach the agent, setup or channel adding.
    text_only = filters.UpdateType.MESSAGE & filters.ChatType.PRIVATE & filters.TEXT & ~filters.COMMAND
    app.add_handler(ConversationHandler(
        entry_points=[CommandHandler("start", start)],
        states={
            EDUCATION: [MessageHandler(text_only, got_education)],
            LOCATION: [MessageHandler(text_only, got_location)],
            AGE: [MessageHandler(text_only, got_age)],
            INTERESTS: [MessageHandler(text_only, got_interests)],
            ENGLISH: [MessageHandler(text_only, got_english)],
            CHANNELS: [MessageHandler(text_only | (FORWARDED_FROM_CHANNEL & filters.UpdateType.MESSAGE),
                                      got_setup_channels)],
        },
        fallbacks=[CommandHandler("cancel", cancel)],
    ))
    # Edits only reach this handler (text_only accepts new messages only), so edits can't crash anything.
    app.add_handler(MessageHandler(filters.UpdateType.EDITED_MESSAGE & filters.ChatType.PRIVATE & filters.TEXT,
                                   edited_answer))
    app.add_handler(CommandHandler("channels", channels_cmd))
    app.add_handler(CommandHandler("saved", saved_cmd))
    app.add_handler(CommandHandler("deadlines", deadlines_cmd))
    app.add_handler(CommandHandler("reminders", reminders_cmd))
    app.add_handler(CommandHandler("digest", digest_cmd))
    app.add_handler(CommandHandler("pause", pause_cmd))
    app.add_handler(CommandHandler("resume", resume_cmd))
    app.add_handler(CommandHandler("feedback", feedback_cmd))
    app.add_handler(CommandHandler("feedbacks", feedbacks_cmd))  # owner only
    app.add_handler(CommandHandler("stats", stats_cmd))  # owner only
    app.add_handler(CommandHandler("statshere", statshere_cmd))  # owner only: daily stats to a private group
    app.add_handler(CommandHandler("deletemydata", deletemydata_cmd))
    app.add_handler(CommandHandler("memory", memory_cmd))
    app.add_handler(CommandHandler("help", help_cmd))
    # a post forwarded from a channel adds that channel (before the text handlers: it has text too)
    app.add_handler(MessageHandler(FORWARDED_FROM_CHANNEL & filters.UpdateType.MESSAGE & filters.ChatType.PRIVATE,
                                   forwarded_post_msg))
    app.add_handler(MessageHandler(ADD_CHANNEL & text_only, add_channel_msg))
    app.add_handler(MessageHandler(text_only, text_msg))
    app.add_handler(CallbackQueryHandler(button))
    return app
