"""Run: python test_bot.py  (offline: fake Telegram objects, temp DB, agent/pipeline stubbed - no API calls)"""
import asyncio
import itertools
import os
import tempfile
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from telegram import Chat, InlineKeyboardMarkup, Message, MessageEntity, Update, User
from telegram.error import TimedOut
from telegram.ext import ConversationHandler
from telethon.helpers import add_surrogate
from telethon.sessions import StringSession
from telethon.tl import types as tl

import bot
import db
import monitor
from models import MatchResult, OpportunityData

USER_ID = 111222333  # fake Telegram user id
USER = str(USER_ID)
results: list[tuple[str, bool]] = []


def check(description: str, ok: bool) -> None:
    results.append((description, bool(ok)))
    print(f"  {'PASS' if ok else 'FAIL'}  {description}")


# ---------------------------------------------------------------- fake Telegram objects


_message_ids = itertools.count(1000)


class FakeMessage:
    def __init__(self, text: str = "", message_id: int | None = None):
        self.text = text
        self.message_id = next(_message_ids) if message_id is None else message_id
        self.reply_text = AsyncMock()

    def last_reply(self) -> str:
        return self.reply_text.call_args.args[0]


def make_update(text: str = "", callback_data: str | None = None):
    message = FakeMessage(text)
    query = None
    if callback_data is not None:
        query = SimpleNamespace(data=callback_data, message=FakeMessage(), answer=AsyncMock(),
                                edit_message_reply_markup=AsyncMock(), edit_message_text=AsyncMock())
    return SimpleNamespace(effective_user=SimpleNamespace(id=USER_ID), effective_chat=SimpleNamespace(id=USER_ID),
                           message=message, edited_message=None, callback_query=query)


def make_edit(message_id: int, new_text: str):
    """The update Telegram sends when the user edits an earlier message: message is None."""
    return SimpleNamespace(effective_user=SimpleNamespace(id=USER_ID), effective_chat=SimpleNamespace(id=USER_ID),
                           message=None, edited_message=FakeMessage(new_text, message_id), callback_query=None)


def make_context(args=None):
    tasks = []  # background tasks started via application.create_task; tests await them

    def create_task(coro, *args, **kwargs):
        task = asyncio.ensure_future(coro)
        tasks.append(task)
        return task

    return SimpleNamespace(user_data={}, args=args or [], bot=AsyncMock(), tasks=tasks,
                           application=SimpleNamespace(bot_data={"allowed_users": set()}, create_task=create_task))


def buttons(markup: InlineKeyboardMarkup) -> list[tuple[str, str | None, str | None]]:
    return [(b.text, b.callback_data, b.url) for row in markup.inline_keyboard for b in row]


# ---------------------------------------------------------------- tests


async def test_start_flow() -> None:
    print("\n===== 1. /start creates a profile =====")
    ctx = make_context()
    state = await bot.start(make_update("/start"), ctx)
    steps = [(bot.got_education, "gap year", bot.INTERESTS), (bot.got_interests, "ML, NLP, entrepreneurship", bot.SKILLS),
             (bot.got_skills, "Python, ML engineering", bot.LANGUAGES),
             (bot.got_languages, "Uzbek; Russian, English (IELTS 7)", bot.LOCATION), (bot.got_location, "Uzbekistan", bot.AGE)]
    order_ok, answer_ids = True, {}
    for handler, answer, next_state in steps:
        update = make_update(answer)
        answer_ids[handler.__name__] = update.message.message_id
        order_ok &= await handler(update, ctx) == next_state
    check("7 questions in order: education, interests, skills, languages, location, age, goals", order_ok)
    bad_age = make_update("nineteen")
    check("invalid age is asked again", await bot.got_age(bad_age, ctx) == bot.AGE)
    await bot.got_age(make_update("19"), ctx)
    state = await bot.got_goals(make_update("ML research and international programs"), ctx)
    check("conversation ends", state == ConversationHandler.END)

    profile = await db.get_user_profile(USER)
    check("profile stored", profile is not None)
    check("answers mapped correctly",
          profile.education_level == "gap_year" and profile.fields_of_interest == ["ML", "NLP", "entrepreneurship"]
          and profile.location == "Uzbekistan" and profile.age == 19)
    check("skills and languages stored as lists",
          profile.skills == ["Python", "ML engineering"] and profile.languages == ["Uzbek", "Russian", "English (IELTS 7)"])
    check("'skip' -> empty skills", bot._split_list("skip") == [] and bot._split_list(" - ") == [])

    # Editing an answer later updates the stored profile (e.g. Telegram turned "8)" into an emoji).
    edit = make_edit(answer_ids["got_languages"], "Uzbek, Russian, English (IELTS 8.0)")
    await bot.edited_answer(edit, ctx)
    profile = await db.get_user_profile(USER)
    check("edited languages answer -> profile updated",
          profile.languages == ["Uzbek", "Russian", "English (IELTS 8.0)"])
    check("...and confirmed", edit.edited_message.last_reply() == "Updated ✓ Languages: Uzbek, Russian, English (IELTS 8.0)")
    bad = make_edit(answer_ids["got_location"], "")  # empty edit text -> ignored
    await bot.edited_answer(bad, ctx)
    check("edit without text -> ignored", bad.edited_message.reply_text.await_count == 0)
    edit_age = make_edit(next(m for m, f in ctx.user_data["answer_msgs"].items() if f == "age"), "nineteen")
    await bot.edited_answer(edit_age, ctx)
    check("invalid edit -> 'Not updated', old value kept",
          "Not updated" in edit_age.edited_message.last_reply() and (await db.get_user_profile(USER)).age == 19)
    other = make_edit(424242, "show me ML internships")
    await bot.edited_answer(other, ctx)
    check("edit of a non-/start message -> ignored", other.edited_message.reply_text.await_count == 0)

    ctx2 = make_context()  # editing while /start is still running updates the in-progress answers
    await bot.start(make_update("/start"), ctx2)
    first_answer = make_update("gap year")
    await bot.got_education(first_answer, ctx2)
    await bot.edited_answer(make_edit(first_answer.message.message_id, "undergraduate"), ctx2)
    check("edit during /start -> in-progress answer updated",
          ctx2.user_data["profile"]["education_level"] == "undergraduate"
          and (await db.get_user_profile(USER)).education_level == "gap_year")


async def test_update_profile_modes() -> None:
    print("\n===== 1b. update_profile: add / remove / set on list fields =====")
    await db.store_user_profile(USER, (await db.get_user_profile(USER)).model_copy(
        update={"languages": ["Uzbek", "Russian", "English (IELTS 😍"], "skills": []}))
    one = lambda r: r["changes"][0]  # single-edit shorthand -> one entry in "changes"
    fixed = await bot.tools.update_profile(USER, field="languages", value="Uzbek, Russian, English (IELTS 8)", mode="set")
    check("set: replaces the whole list (how a wrong item gets corrected)",
          one(fixed)["new_value"] == ["Uzbek", "Russian", "English (IELTS 8)"])
    added = await bot.tools.update_profile(USER, field="languages", value="German, uzbek")
    check("add (default): appends new items, skips duplicates",
          one(added)["new_value"][-1] == "German" and len(one(added)["new_value"]) == 4)
    removed = await bot.tools.update_profile(USER, field="languages", value="german", mode="remove")
    check("remove: deletes matching items, case-insensitive", "German" not in one(removed)["new_value"])
    missing = await bot.tools.update_profile(USER, field="skills", value="IELTS 8", mode="remove")
    check("remove of an item that isn't there -> error with current value",
          not missing["ok"] and "error" in one(missing) and one(missing)["current_value"] == [])
    check("remove on a non-list field -> error",
          not (await bot.tools.update_profile(USER, field="age", value="19", mode="remove"))["ok"])
    check("scalar field still replaced",
          one(await bot.tools.update_profile(USER, field="age", value="20"))["new_value"] == 20)
    await bot.tools.update_profile(USER, field="age", value="19")

    # Several edits in one message (the real request: fix the language AND remove IELTS from skills).
    await bot.tools.update_profile(USER, field="skills", value="IELTS 8, Python", mode="set")
    multi = await bot.tools.update_profile(USER, changes=[
        {"field": "languages", "value": "Uzbek, Russian, English (IELTS 8)", "mode": "set"},
        {"field": "skills", "value": "IELTS 8", "mode": "remove"},
        {"field": "age", "value": "twenty"},  # invalid: reported, skipped, others still saved
    ])
    stored = await db.get_user_profile(USER)
    check("multiple changes applied in one call and saved",
          stored.languages == ["Uzbek", "Russian", "English (IELTS 8)"] and stored.skills == ["Python"])
    check("a bad change is reported and skipped, the rest still apply",
          [c["ok"] for c in multi["changes"]] == [True, True, False] and stored.age == 19 and not multi["ok"])
    check("result includes the true current profile", multi["profile_now"]["skills"] == ["Python"])


async def test_channels() -> None:
    print("\n===== 2. /channels add and remove =====")
    ctx = make_context()
    ctx.bot.get_chat.return_value = SimpleNamespace(type="channel", username="EduGrandsUz")
    fake_monitor = SimpleNamespace(watch=AsyncMock(return_value=True), backfill=AsyncMock(return_value={}))
    ctx.application.bot_data["monitor"] = fake_monitor

    first = make_update("@edugrandsuz")
    for update in (first, make_update("https://t.me/EduGrandsUz")):  # same channel, two spellings
        check(f"'{update.message.text}' matches the channel pattern", bot.CHANNEL_RE.match(update.message.text) is not None)
        await bot.add_channel_msg(update, ctx)
    await asyncio.gather(*ctx.tasks)
    check("added once, with Telegram's capitalisation", await db.get_user_channels(USER) == ["@EduGrandsUz"])
    check("monitor told to join it (once)", fake_monitor.watch.await_count == 1)
    check("all-channels list for Telethon", await db.get_all_monitored_channels() == ["@EduGrandsUz"])
    check("only the confirmation is shown (no 'Scanning...' message)",
          [c.args[0] for c in first.message.reply_text.await_args_list] ==
          ["Now monitoring @EduGrandsUz ✓ New posts will be checked against your profile."])
    check("backfill triggered once (not again for 'already monitoring')",
          fake_monitor.backfill.await_count == 1 and fake_monitor.backfill.await_args.args == ("@EduGrandsUz", USER, ctx.bot))

    fake_monitor.backfill.side_effect = RuntimeError("history unavailable")
    await bot._run_backfill(fake_monitor, "@EduGrandsUz", USER, ctx.bot)
    check("backfill crash -> logged only, user sees nothing, no crash", ctx.bot.send_message.await_count == 0)

    update = make_update("/channels")
    await bot.channels_cmd(update, ctx)
    markup = update.message.reply_text.call_args.kwargs["reply_markup"]
    check("/channels lists it with a Remove button", ("✖ Remove @EduGrandsUz", "rmchan:@EduGrandsUz", None) in buttons(markup))

    ctx.bot.get_chat.return_value = SimpleNamespace(type="group", username="somegroup")
    not_channel = make_update("@somegroup")
    await bot.add_channel_msg(not_channel, ctx)
    check("groups are rejected", "isn't a public channel" in not_channel.message.last_reply())

    remove = make_update(callback_data="rmchan:@EduGrandsUz")
    await bot.button(remove, ctx)
    check("Remove button deletes it", await db.get_user_channels(USER) == [])
    check("channel message refreshed", remove.callback_query.edit_message_text.await_count == 1)


async def test_text_to_agent() -> None:
    print("\n===== 3. text message -> agent -> reply =====")
    ctx = make_context()
    update = make_update("show me ML internships")
    with patch("bot.handle_message", AsyncMock(return_value="Here is **#1** for you")) as agent:
        await bot.text_msg(update, ctx)
    check("agent called with user id + text", agent.await_args.args == (USER, "show me ML internships"))
    check("reply sent, Markdown bold rendered as HTML", update.message.last_reply() == "Here is <b>#1</b> for you")
    check("typing indicator shown", ctx.bot.send_chat_action.await_count == 1)

    failing = make_update("hello")
    with patch("bot.handle_message", AsyncMock(side_effect=RuntimeError("Gemini 503"))):
        await bot.text_msg(failing, ctx)
    check("agent failure -> friendly message, no crash", "try again" in failing.message.last_reply())

    empty = make_update("hello")
    with patch("bot.handle_message", AsyncMock(return_value=None)):
        await bot.text_msg(empty, ctx)
    check("agent returns None -> fallback reply", empty.message.last_reply() == bot.to_html("Sorry, I couldn't process that. Try again."))

    no_message = make_update("hello")
    no_message.message = None
    with patch("bot.handle_message", AsyncMock()) as agent:
        await bot.text_msg(no_message, ctx)
    check("update without a message -> ignored, no crash", agent.await_count == 0)
    await bot._send(None, "text")  # would raise AttributeError without the guard
    check("_send(None, ...) -> no crash", True)

    # Real PTB objects: an EDITED message must not reach any handler (it has update.message = None).
    tg_user, tg_chat = User(USER_ID, "x", False), Chat(USER_ID, "private")
    msg = Message(1, datetime.now(timezone.utc), tg_chat, from_user=tg_user, text="show me ML internships")
    app = bot.build_application("123:abc")
    handled = lambda upd: [h.callback.__name__ for h in app.handlers[0] if h.check_update(upd)]
    check("new text message -> text_msg", handled(Update(1, message=msg)) == ["text_msg"])
    check("edited message -> only edited_answer (never the agent)", handled(Update(2, edited_message=msg)) == ["edited_answer"])

    # Network resilience: retries on failed connections, longer timeouts, short log line for blips.
    for name, request in (("bot calls", app.bot.request), ("polling", app.bot._request[0])):
        transport = request._client_kwargs["transport"]
        check(f"{name}: connect retries + 15 s connect timeout",
              transport._pool._retries == bot.CONNECT_RETRIES and request._client.timeout.connect == 15.0)
    check("error handler registered", bot.on_error in app.error_handlers)
    with patch.object(bot.logger, "warning") as warn, patch.object(bot.logger, "error") as err:
        await bot.on_error(None, SimpleNamespace(error=TimedOut("Timed out")))
        check("TimedOut -> one warning line, no traceback", warn.call_count == 1 and err.call_count == 0)
        await bot.on_error(None, SimpleNamespace(error=ValueError("bug")))
        check("real bug -> logged as error with traceback", err.call_count == 1 and "exc_info" in err.call_args.kwargs)


def seeded_result(opp_id: int) -> dict:
    return {
        "opportunity_id": opp_id, "match_result_id": 1,
        "opportunity": {"title": "Global ML Research Internship 2027", "deadline_parsed": "2026-12-05",
                        "deadline_raw": "5-dekabr"},
        "match": {"relevance_score": 88, "action": "highly_relevant", "education_flag": None,
                  "match_explanation": "Strong fit with your ML & NLP interests."},
    }


async def seed_opportunity() -> int:
    opp = OpportunityData(
        title="Global ML Research Internship 2027", type="internship", deadline_raw="5-dekabr",
        eligibility_requirements=None, eligible_countries=["worldwide"], education_level=[],
        eligible_fields=["ML"], benefits=["stipend"], funding_details=None, country="online",
        apply_url="https://example.com", application_fee="free", summary="Remote ML internship.",
        is_opportunity=True, original_language="en",
    )
    opp_id = await db.store_opportunity(opp, "seed post", "@EduGrandsUz")
    await db.store_match_result(opp_id, MatchResult(
        opportunity_title=opp.title, passed_hard_filters=True, relevance_score=88,
        match_explanation="Strong fit", action="highly_relevant"), USER)
    return opp_id


async def test_notification(opp_id: int) -> None:
    print("\n===== 4. notification format =====")
    fake_bot = AsyncMock()
    post = "🎓 ML Internship 🇬🇧\n\nRo'yxatdan o'tish: Havola"
    entities = [MessageEntity(type=MessageEntity.BOLD, offset=0, length=len(add_surrogate("🎓 ML Internship")))]
    await bot.send_notification(fake_bot, USER, post, entities, "@EduGrandsUz", 4521, seeded_result(opp_id))

    first, second = fake_bot.send_message.await_args_list
    check("two messages sent to the user", first.kwargs["chat_id"] == USER_ID == second.kwargs["chat_id"])
    check("message 1 = original post text, unchanged", first.kwargs["text"] == post)
    check("message 1 keeps the post's formatting entities", first.kwargs["entities"] == entities)
    check("message 1 has 'View in channel' -> t.me link",
          buttons(first.kwargs["reply_markup"]) == [("View in channel", None, "https://t.me/EduGrandsUz/4521")])
    text = second.kwargs["text"]
    check("message 2 has score, ID and explanation",
          "88/100" in text and f"#{opp_id}" in text and "Strong fit with your ML &amp; NLP interests." in text)
    check("message 2 buttons: Save / Dismiss / Details",
          [b[0] for b in buttons(second.kwargs["reply_markup"])] == ["Save", "Dismiss", "Details"])


async def test_search_by_channel(opp_id: int) -> None:
    print("\n===== 4b. agent search filtered by channel =====")
    for spelling in ("@EduGrandsUz", "edugrandsuz", " @EDUGRANDSUZ "):
        result = await bot.tools.search_opportunities(USER, "", channel=spelling)
        check(f"channel={spelling!r} finds its post", [o["id"] for o in result["opportunities"]] == [opp_id])
    check("results say which channel they came from", result["opportunities"][0]["source_channel"] == "@EduGrandsUz")
    other = await bot.tools.search_opportunities(USER, "", channel="@Abror1600")
    check("other channel -> no results, and says nothing is stored from it",
          other["count"] == 0 and other["channel_posts_stored"] == 0 and "30 days" in other["note"])
    everything = await bot.tools.search_opportunities(USER, "")
    check("no channel -> all channels, no channel fields", opp_id in [o["id"] for o in everything["opportunities"]]
          and "channel" not in everything)


async def test_callbacks(opp_id: int) -> None:
    print("\n===== 5. button callbacks update the DB =====")
    ctx = make_context()

    save = make_update(callback_data=f"save:{opp_id}")
    await bot.button(save, ctx)
    check("Save -> saved in DB", [o["id"] for o in await db.get_saved_opportunities(USER)] == [opp_id])
    markup = save.callback_query.edit_message_reply_markup.await_args.kwargs["reply_markup"]
    check("Save button now shows '✓ Saved'", buttons(markup)[0][0] == "✓ Saved")

    details = make_update(callback_data=f"details:{opp_id}")
    await bot.button(details, ctx)
    sent = details.callback_query.message.last_reply()
    check("Details -> full details sent", "Global ML Research Internship 2027" in sent and "https://example.com" in sent)
    await bot.tools.get_opportunity_details(USER, opp_id)  # the agent's tool, as called from chat
    check("Details views recorded as feedback (button + chat)",
          await event_rows(opp_id) == [("details_viewed", "button"), ("details_viewed", "chat")])

    dismiss = make_update(callback_data=f"dismiss:{opp_id}")
    await bot.button(dismiss, ctx)
    check("Dismiss -> no longer saved", await db.get_saved_opportunities(USER) == [])
    markup = dismiss.callback_query.edit_message_reply_markup.await_args.kwargs["reply_markup"]
    check("Dismiss button now shows 'Dismissed'", buttons(markup)[1][0] == "Dismissed")
    check("Dismiss asks why (4 optional reasons)",
          [b[1] for b in buttons(markup)[3:]] == [f"why:{opp_id}:{c}" for c in ("field", "cost", "eligibility", "known")])

    why = make_update(callback_data=f"why:{opp_id}:cost")
    await bot.button(why, ctx)
    check("reason stored on the dismissal", await dismissal_notes(opp_id) == "reason:cost")
    markup = why.callback_query.edit_message_reply_markup.await_args.kwargs["reply_markup"]
    check("reason buttons disappear after answering", len(buttons(markup)) == 3 and buttons(markup)[1][0] == "Dismissed")
    await bot.button(make_update(callback_data=f"why:{opp_id}:bogus"), ctx)
    check("unknown reason ignored, no crash", await dismissal_notes(opp_id) == "reason:cost")

    missing = make_update(callback_data="save:9999")
    await bot.button(missing, ctx)
    check("unknown opportunity -> alert, no crash", missing.callback_query.answer.await_args.kwargs.get("show_alert"))


async def test_monitor(opp_id: int) -> None:
    print("\n===== extra: monitor link expansion + threshold =====")
    text = "🇬🇧 Davlat: UK\nRo'yxatdan o'tish uchun: Havola\nSayt: https://x.uz"
    start = len(add_surrogate(text[: text.index("Havola")]))  # UTF-16 offset, after the flag emoji
    entities = [tl.MessageEntityTextUrl(offset=start, length=6, url="https://apply.example.com/reg"),
                tl.MessageEntityUrl(offset=len(add_surrogate(text)) - 12, length=12)]
    markup = tl.ReplyInlineMarkup(rows=[tl.KeyboardInlineButtonRow(buttons=[
        tl.KeyboardInlineButton(text="Rasmiy website", type=tl.InlineButtonTypeUrl(url="https://official.example.com")),
        tl.KeyboardInlineButton(text="Like", type=tl.InlineButtonTypeCallback(data=b"x")),  # no URL -> ignored
    ])])
    expanded = monitor.expand_links(text, entities, markup)
    check("hidden link made visible after the right word",
          "Havola (https://apply.example.com/reg)\n" in expanded)
    check("visible URLs left alone", expanded.count("https://x.uz") == 1)
    check("URL buttons appended", expanded.endswith("Rasmiy website: https://official.example.com"))
    converted = monitor.to_bot_entities(entities)
    check("entities converted for the bot (text_link keeps url)",
          converted[0].type == MessageEntity.TEXT_LINK and converted[0].url == "https://apply.example.com/reg")

    await db.add_channel(USER, "@EduGrandsUz")
    notify = AsyncMock()
    mon = monitor.ChannelMonitor(1, "0" * 32, None, notify=notify, threshold=60, session=StringSession())

    async def fake_pipeline(score):
        """Like process_post: stores a match row for the user and returns the result."""
        result = seeded_result(opp_id)
        result["match"]["relevance_score"] = score
        await db.store_match_result(opp_id, MatchResult(**{**result["match"], "opportunity_title": "x",
                                                             "passed_hard_filters": True}), USER)
        return result

    async with db_reset_notified(opp_id):
        with patch("monitor.process_post", AsyncMock(return_value=await fake_pipeline(75))) as pipeline:
            sent = await mon.handle_post("@edugrandsuz", 77, text, entities, markup)
    check("pipeline got expanded text + channel + user", pipeline.await_args.args == (expanded, "@edugrandsuz", USER))
    check("score 75 >= 60 -> notified", sent == 1 and notify.await_count == 1)
    check("notification gets the ORIGINAL text", notify.await_args.args[1] == text)

    check("notification recorded (live, with channel + message id)",
          await notification_row(opp_id) == ("live", "@edugrandsuz", 77))

    async with db_reset_notified(opp_id):
        with patch("monitor.process_post", AsyncMock(return_value=await fake_pipeline(40))):
            check("score 40 < 60 -> not notified", await mon.handle_post("@EduGrandsUz", 78, text) == 0)
        with patch("monitor.process_post", AsyncMock(return_value=await fake_pipeline(90))):
            # scored before (40) but never notified: a rescore that now passes must still be sent
            check("scored low before, rescored 90 -> notified (the Livops case)",
                  await mon.handle_post("@EduGrandsUz", 79, text) == 1)
            check("already notified -> not notified again", await mon.handle_post("@EduGrandsUz", 80, text) == 0)

    async with db_reset_notified(opp_id):
        failing = monitor.ChannelMonitor(1, "0" * 32, None, notify=AsyncMock(side_effect=RuntimeError("Telegram down")),
                                         threshold=60, session=StringSession())
        with patch("monitor.process_post", AsyncMock(return_value=await fake_pipeline(90))):
            check("send fails -> not counted, no crash", await failing.handle_post("@EduGrandsUz", 81, text) == 0)
            check("...and un-claimed, so it can be sent later", not await db.was_notified(opp_id, USER))
            check("...later delivery works", await mon.handle_post("@EduGrandsUz", 82, text) == 1)
    check("channel nobody monitors -> ignored", await mon.handle_post("@RandomChannel", 1, text) == 0)


class FakeClient:
    """Stands in for TelegramClient: iter_messages yields the given posts newest first, like Telethon."""
    def __init__(self, posts):
        self.posts, self.yielded, self.call = posts, 0, None

    async def iter_messages(self, channel, **kwargs):
        self.call = (channel, kwargs)
        for post in self.posts[: kwargs.get("limit")]:
            self.yielded += 1
            yield post


def tg_post(msg_id: int, days_ago: float, text: str, entities=None):
    return SimpleNamespace(id=msg_id, date=datetime.now(timezone.utc) - timedelta(days=days_ago),
                           message=text, entities=entities, reply_markup=None)


async def test_backfill() -> None:
    print("\n===== 6. backfill when a channel is added =====")
    link = tl.MessageEntityTextUrl(offset=len("ML Internship. Apply: "), length=6, url="https://apply.example.com")
    posts = [  # newest first
        tg_post(105, 1, "AI Olympiad"),
        tg_post(104, 2, ""),  # photo without caption
        tg_post(103, 5, "Nursing scholarship"),
        tg_post(102, 10, "ML Internship. Apply: Havola", [link]),
        tg_post(101, 40, "Old ML grant"),  # older than 30 days
        tg_post(100, 41, "Older ML grant"),
    ]
    scores = {"AI Olympiad": 90, "Nursing scholarship": 40, "ML Internship": 75}
    opp_ids = {}
    for title in scores:  # one stored opportunity per post, so each is "seen" independently
        opp_ids[title] = await db.store_opportunity(OpportunityData(
            title=title, type="competition", deadline_raw=None, eligibility_requirements=None,
            eligible_countries=[], education_level=[], eligible_fields=[], benefits=[], funding_details=None,
            country="online", apply_url=None, application_fee=None, summary=title, is_opportunity=True,
            original_language="en"), f"backfill seed {title}", "@EduGrandsUz")

    async def fake_pipeline(text, channel, user_id):
        """Like process_post: stores a match row for the user and returns the result."""
        title = next(t for t in scores if text.startswith(t))
        match = MatchResult(opportunity_title=title, passed_hard_filters=True, relevance_score=scores[title],
                            match_explanation="x", action="worth_a_look")
        await db.store_match_result(opp_ids[title], match, user_id)
        return {"opportunity_id": opp_ids[title], "opportunity": {"title": title}, "match": match.model_dump()}

    events = []  # order of everything sent to the user
    fake_bot = AsyncMock()
    fake_bot.send_message.side_effect = lambda **kw: events.append(("summary", kw["text"]))
    notify = AsyncMock(side_effect=lambda *args: events.append(("notify", args[5])))  # args[5] = message id
    client = FakeClient(posts)
    with patch("monitor.process_post", AsyncMock(side_effect=fake_pipeline)) as pipeline, \
         patch("monitor.send_notification", notify), patch("monitor.BACKFILL_DELAY", 0):
        counts = await monitor.backfill_channel(client, "@EduGrandsUz", USER, fake_bot, days=30, threshold=60)

        channel, kwargs = client.call
        check("iter_messages(channel, limit=200, offset_date=now)",
              channel == "@EduGrandsUz" and kwargs["limit"] == 200
              and abs((datetime.now(timezone.utc) - kwargs["offset_date"]).total_seconds()) < 60)
        texts = [c.args[0] for c in pipeline.await_args_list]
        check("processes the 3 text posts, oldest first",
              [t.split(".")[0] for t in texts] == ["ML Internship", "Nursing scholarship", "AI Olympiad"])
        check("pipeline gets channel + user", all(c.args[1:] == ("@EduGrandsUz", USER) for c in pipeline.await_args_list))
        check("hidden link expanded, like the live monitor", "Havola (https://apply.example.com)" in texts[0])
        check("media-only post skipped", "" not in texts)
        check("posts older than `days` skipped", not any("ML grant" in t for t in texts))
        check("stops at the first too-old post (doesn't page further)", client.yielded == 5)
        check("no summary message; notifications for scores >= 60, oldest first",
              events == [("notify", 102), ("notify", 105)])
        args = notify.await_args_list[0].args
        check("notification has the live format's arguments (original text, bot entities, channel, id)",
              args[0] is fake_bot and args[1] == USER and args[2] == "ML Internship. Apply: Havola"
              and args[3][0].type == MessageEntity.TEXT_LINK and args[4:6] == ("@EduGrandsUz", 102))
        check("returns the counts", counts == {"scanned": 3, "matched": 2, "already_seen": 0, "failed": 0})

        events.clear()
        counts = await monitor.backfill_channel(FakeClient(posts), "@EduGrandsUz", USER, fake_bot, days=3)
        check("days=3 -> only the 1-day-old post; already seen -> nothing sent",
              events == [] and counts == {"scanned": 1, "matched": 0, "already_seen": 1, "failed": 0})

        check("backfill notifications recorded with source 'backfill'",
              await notification_row(opp_ids["AI Olympiad"]) == ("backfill", "@EduGrandsUz", 105))

        events.clear()
        scores["Nursing scholarship"] = 80  # e.g. the user improved their profile, then re-added the channel
        counts = await monitor.backfill_channel(FakeClient(posts), "@EduGrandsUz", USER, fake_bot)
        check("re-scan: post that scored 40 before and now 80 -> notified; others not repeated",
              events == [("notify", 103)] and counts["already_seen"] == 2)

        events.clear()
        pipeline.reset_mock()
        await monitor.backfill_channel(FakeClient(posts), "@EduGrandsUz", "999", fake_bot)
        check("user without a profile -> nothing processed, nothing sent", pipeline.await_count == 0 and events == [])


async def event_rows(opp_id: int):
    import aiosqlite
    async with aiosqlite.connect(os.environ["DB_PATH"]) as conn:
        async with conn.execute("SELECT event, detail FROM interaction_events WHERE opportunity_id = ? AND user_id = ? "
                                "ORDER BY id", (opp_id, USER)) as cur:
            return [tuple(r) for r in await cur.fetchall()]


async def dismissal_notes(opp_id: int):
    import aiosqlite
    async with aiosqlite.connect(os.environ["DB_PATH"]) as conn:
        async with conn.execute("SELECT notes FROM user_actions WHERE opportunity_id = ? AND user_id = ? "
                                "AND action = 'dismissed' ORDER BY id DESC LIMIT 1", (opp_id, USER)) as cur:
            return (await cur.fetchone())[0]


async def notification_row(opp_id: int):
    import aiosqlite
    async with aiosqlite.connect(os.environ["DB_PATH"]) as conn:
        async with conn.execute("SELECT source, channel_username, message_id FROM notifications "
                                "WHERE opportunity_id = ? AND user_id = ?", (opp_id, USER)) as cur:
            return await cur.fetchone()


class db_reset_notified:
    """Clear notifications for an opportunity so each monitor case starts as 'never notified'."""
    def __init__(self, opp_id: int):
        self.opp_id = opp_id

    async def __aenter__(self):
        import aiosqlite
        async with aiosqlite.connect(os.environ["DB_PATH"]) as conn:
            await conn.execute("DELETE FROM notifications WHERE opportunity_id = ?", (self.opp_id,))
            await conn.commit()

    async def __aexit__(self, *exc):
        return False


async def main() -> None:
    await db.init_db()
    await test_start_flow()
    await test_update_profile_modes()
    await test_channels()
    await test_text_to_agent()
    opp_id = await seed_opportunity()
    await test_notification(opp_id)
    await test_search_by_channel(opp_id)
    await test_callbacks(opp_id)
    await test_monitor(opp_id)
    await test_backfill()
    passed = sum(ok for _, ok in results)
    print(f"\n{passed}/{len(results)} checks passed")


if __name__ == "__main__":
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    os.environ["DB_PATH"] = path
    try:
        asyncio.run(main())
    finally:
        os.remove(path)
