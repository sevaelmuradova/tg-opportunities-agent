"""Agent tools: plain async data operations over db.py. No LLM calls in here.

Every tool takes user_id first (injected by the agent, never chosen by the model) and returns a
JSON-serializable dict. Problems are returned as {"error": "..."} so the agent can explain them.
"""
import logging
import re
from datetime import date, timedelta

from pydantic import ValidationError

import db
import matcher
import pause
import semantic
from models import MAX_GOALS_CHARS, MAX_ITEM_CHARS, MAX_LIST_ITEMS, UserProfile

logger = logging.getLogger(__name__)
_date = date  # set_reminder has a parameter named `date`, which hides the class inside it

LIST_PROFILE_FIELDS = {"fields_of_interest", "skills", "languages"}
# Pseudo-field of update_profile: store a long-term memory note in the same call as profile edits. The
# model reliably batches several `changes` into one call, but often skips a second, parallel tool call.
MEMORY_NOTE = "memory_note"
# Backfills currently running, as (user_id, channel lowercased); maintained by monitor.backfill_channel.
# In memory on purpose: a restart stops every scan anyway.
ACTIVE_SCANS: set[tuple[str, str]] = set()
NONE_WORDS = {"none", "null", "no limit", "unlimited", ""}


def _brief(opp: dict) -> dict:
    """The fields worth showing in a list view."""
    keys = ("id", "title", "type", "deadline_raw", "deadline_parsed", "country", "application_fee",
            "summary", "apply_url", "source_channel", "relevance_score", "education_flag", "fit_score", "eligibility",
            "eligibility_reason", "saved_notes")
    return {k: opp[k] for k in keys if opp.get(k) is not None}


async def _require_opportunity(opportunity_id: int) -> dict:
    opp = await db.get_opportunity_by_id(int(opportunity_id))
    if opp is None:
        raise LookupError(f"No opportunity with ID {opportunity_id}")
    return opp


# Words that describe the LIST, not a topic ("open ones", "deadlines not passed yet", "all opportunities").
# A query made only of these is no topic at all: searched "by meaning", such words kept an arbitrary few
# posts and dropped the rest (a still-open fair went missing from "the ones whose deadline hasn't passed").
GENERIC_QUERY_WORDS = {
    "open", "opened", "still", "available", "upcoming", "current", "currently", "active", "valid", "now", "yet",
    "opportunity", "opportunities", "deadline", "deadlines", "passed", "expired", "closed", "not", "no", "haven",
    "hasn", "have", "has", "ones", "one", "all", "any", "every", "everything", "show", "list", "give", "find",
    "can", "could", "apply", "applying", "register", "which", "that", "the", "a", "an", "for", "me", "my", "i",
    "to", "of", "in", "with", "new", "latest", "recent", "best", "relevant", "good", "posts", "post", "items",
    "program", "programs", "programme", "programmes",  # users say "programs" for any kind ("summer programs" keeps "summer")
}
MAX_RESULTS = 15


def topic_of(query: str | None) -> str:
    """The query, or "" if it has no topic words (only list words like 'open', 'deadline', 'all')."""
    words = re.findall(r"[^\W\d_]+", (query or "").lower())
    return (query or "").strip() if any(w not in GENERIC_QUERY_WORDS for w in words) else ""


def _iso_day(value) -> str | None:
    """'2027-01-10' (or a longer ISO timestamp) -> '2027-01-10'; empty -> None; anything else -> ValueError."""
    if value in (None, ""):
        return None
    return date.fromisoformat(str(value).strip()[:10]).isoformat()


async def search_opportunities(user_id: str, query: str = "", type: str | None = None, min_score: int = 50,
                               channel: str | None = None, include_closed: bool = False, limit: int | None = None,
                               deadline_before: str | None = None, deadline_after: str | None = None) -> dict:
    """deadline_before / deadline_after (ISO, inclusive) are applied in code (seen: "deadline by jan 10"
    answered with Jan 11/15/17 posts as "around then", because the search had no date filter)."""
    channel = db.normalize_channel(channel)
    query = topic_of(query)
    try:
        before, after = _iso_day(deadline_before), _iso_day(deadline_after)
    except ValueError:
        return {"error": "deadline_before / deadline_after must be dates like 2027-01-10"}
    dated = bool(before or after)
    # default: 5 suggestions for a topic; 10 for a plain list ("the open ones from @X"), where 5 silently cut
    # real matches (a fair in 6th place went missing)
    limit = max(1, min(MAX_RESULTS, int(limit or (5 if query and not dated else 10))))
    window = {"channel": channel, "include_closed": bool(include_closed),
              "deadline_before": before, "deadline_after": after}
    results = None
    if query:
        try:  # semantic: rank everything that passes the filters by meaning
            candidates = await db.search_opportunities(user_id, "", type, int(min_score), limit=200, **window)
            results = await semantic.rank(query, candidates, limit=limit)
        except Exception as exc:  # embedding API down/unavailable -> plain keyword search
            # (exc.__class__, not type(exc): the `type` parameter shadows the builtin here)
            logger.warning("Semantic search failed (%s: %s); using keyword search", exc.__class__.__name__, exc)
    if results is None:
        results = await db.search_opportunities(user_id, query, type, int(min_score), limit=limit, **window)
    if dated:  # a date question is answered in date order
        results = sorted(results, key=lambda o: o.get("deadline_parsed") or "9999")
    out = {"query": query, "type": type, "min_score": min_score,
           "deadlines": "including closed ones" if include_closed else "only still open (deadline not passed)",
           "count": len(results), "opportunities": [_with_days_left(o, date.today()) for o in results]}
    if dated:
        span = (f"between {after} and {before}" if before and after else
                f"on or before {before}" if before else f"on or after {after}")
        out["deadline_filter"] = span
        out["deadline_note"] = (
            f"Checked in code: every item here closes {span} (posts with no deadline are left out), soonest "
            "first. List them all in this order and say they close " + span + ". "
            + ("" if results else f"None found: say nothing that fits them closes {span}; never offer posts "
               "outside the dates as 'around then'."))
    if channel:
        # Only already-processed posts are searchable. Spell out which case this is, so the reply
        # can't confuse "nothing relevant" with "nothing from this channel has been scanned yet".
        stored = await db.count_channel_opportunities(channel)
        if (user_id, channel.lower()) in ACTIVE_SCANS:
            note = (f"A scan of the recent posts of {channel} is still running ({stored} posts processed so "
                    "far), so results are incomplete. Tell the user to ask again in a few minutes.")
            out["scan_in_progress"] = True
        elif channel.lower() not in {c.lower() for c in await db.get_user_channels(user_id)}:
            note = (f"The user doesn't follow {channel} in the bot, so nothing from it has been read for them. "
                    f"Tell them to send {channel} here to add it (its recent posts are then read in a few "
                    "minutes). Do NOT say nothing fits.")
        elif not stored:
            note = (f"No posts from {channel} have been read yet (recent posts are read in the background after "
                    "a channel is added; it takes a few minutes). Tell the user to ask again a bit later. Do NOT "
                    "say nothing fits, and don't tell them to re-add the channel.")
        elif not results:
            note = (f"None of the open posts from {channel} fit this user's profile. Say just that in one "
                    "short sentence (e.g. 'Nothing open from @X fits your profile right now.'): no scores, "
                    "thresholds or post counts.")
        else:
            note = f"Searched the {stored} processed posts from {channel}."
        out |= {"channel": channel, "channel_posts_stored": stored, "note": note}
    return out


def is_closed(opp: dict, today: date | None = None) -> bool:
    """Deadline passed (in code, not by the model). No deadline = open."""
    return bool(opp.get("deadline_parsed")) and opp["deadline_parsed"][:10] < (today or date.today()).isoformat()


def _with_days_left(opp: dict, today: date) -> dict:
    """days_left computed in code (the model miscounted: "51 days" for a date 61 days away)."""
    item = _brief(opp)
    if opp.get("deadline_parsed"):
        left = (date.fromisoformat(opp["deadline_parsed"][:10]) - today).days
        item.update({"days_left": left} if left >= 0 else {"deadline_status": "closed (deadline passed)"})
    return item


async def get_saved(user_id: str, include_closed: bool | None = False) -> dict:
    """Open saved posts only (deadline passed = hidden, counted in closed_count), unless include_closed."""
    today = date.today()
    saved = await db.get_saved_opportunities(user_id)
    open_ = [o for o in saved if not is_closed(o, today)]
    closed = [o for o in saved if is_closed(o, today)]
    result = {"today": today.isoformat(), "count": len(open_),
              "opportunities": [_with_days_left(o, today) for o in open_], "closed_count": len(closed)}
    if include_closed:
        result["closed"] = [{**_brief(o), "status": "deadline passed"} for o in closed]
    elif closed:
        result["note"] = (f"{len(closed)} saved one(s) whose deadline passed are hidden; "
                          "say so in one line (the user can ask to see them).")
    return result


async def get_deadlines(user_id: str, days: int = 7) -> dict:
    days = int(days)
    upcoming = await db.get_upcoming_deadlines(user_id, days)
    today = date.today()
    items = []
    for opp in upcoming:
        item = _brief(opp)
        item["days_left"] = (date.fromisoformat(opp["deadline_parsed"]) - today).days
        items.append(item)
    return {"today": today.isoformat(), "days": days, "count": len(items), "opportunities": items}


async def get_opportunity_details(user_id: str, opportunity_id: int, source: str = "chat") -> dict:
    """source = how the user asked ('chat' via the agent, 'button' via Details); recorded as feedback."""
    try:
        opp = await _require_opportunity(opportunity_id)
    except LookupError as exc:
        return {"error": str(exc)}
    await db.record_event(opp["id"], user_id, "details_viewed", source)
    opp.pop("raw_text", None)  # the structured fields already cover it; keeps the prompt small
    if opp.get("deadline_parsed"):
        opp["deadline_status"] = "closed (deadline passed)" if is_closed(opp) else (
            f"open, {(date.fromisoformat(opp['deadline_parsed'][:10]) - date.today()).days} days left")
    return {"opportunity": opp, "your_match": await _match_summary(user_id, opp["id"])}


async def _match_summary(user_id: str, opportunity_id: int) -> dict:
    """How this post was judged for the user, and why they were or weren't notified: answers
    "why didn't I get #53?"."""
    match = await db.get_latest_match(opportunity_id, user_id)
    notified = await db.was_notified(opportunity_id, user_id)
    if match is None:
        return {"notified": notified, "why": "This post was never scored for you (it came from a channel you "
                "don't follow, or before you set up your profile)."}
    # No scores/threshold here on purpose: the user wants the concrete reason (age limit, wrong field...).
    out = {"notified": notified,
           "eligibility": match["eligibility"], "eligibility_reason": match["eligibility_reason"],
           "eligibility_quote": match["eligibility_quote"], "eligibility_source": match["eligibility_source"],
           "fit_explanation": match["match_explanation"], "scored_at": match["created_at"]}
    if not match["passed_hard_filters"]:
        out["why"] = "Rejected by a hard rule before scoring: " + "; ".join(match["filter_failures"] or [])
    elif notified:
        out["why"] = "You were notified about it."
    elif match["eligibility"] == "not_eligible":
        out["why"] = "Not notified: you're not eligible (see eligibility_reason / eligibility_quote)."
    elif match["fit_score"] is not None and match["fit_score"] < matcher.FIT_MIN:
        out["why"] = "Not notified: it doesn't fit your interests and goals well enough (see fit_explanation)."
    elif match["fit_score"] is None:  # scored before fit/eligibility were separate: the reason is in the explanation
        out["why"] = "Not notified: the reason is in fit_explanation (it may be eligibility, e.g. age, or the field)."
    else:
        out["why"] = "Not notified: it fits only partly (see fit_explanation)."
    return {k: v for k, v in out.items() if v is not None}


async def _record(user_id: str, opportunity_id: int, action: str) -> dict:
    try:
        opp = await _require_opportunity(opportunity_id)
    except LookupError as exc:
        return {"error": str(exc)}
    await db.record_action(opp["id"], user_id, action)
    return {"ok": True, "action": action, "opportunity_id": opp["id"], "title": opp["title"],
            "deadline_parsed": opp["deadline_parsed"]}


async def save_opportunity(user_id: str, opportunity_id: int) -> dict:
    return await _record(user_id, opportunity_id, "saved")


async def dismiss_opportunity(user_id: str, opportunity_id: int) -> dict:
    return await _record(user_id, opportunity_id, "dismissed")


async def mark_applied(user_id: str, opportunity_id: int) -> dict:
    """The user applied: it leaves /saved and gets no more deadline alerts."""
    return await _record(user_id, opportunity_id, "applied")


def _items(value: str) -> list[str]:
    """'Uzbek, Russian; English (IELTS 8)' -> ['Uzbek', 'Russian', 'English (IELTS 8)']."""
    return [item.strip() for item in re.split(r"[,;\n]", value) if item.strip()]


def _too_long(data: dict, field: str, value: str, mode: str) -> str | None:
    """The profile caps (models.MAX_*) as a clear error, instead of the model cutting the text silently."""
    if field in LIST_PROFILE_FIELDS:
        items = _items(value)
        if any(len(i) > MAX_ITEM_CHARS for i in items):
            return f"Too long: each item of {field} can be at most {MAX_ITEM_CHARS} characters; shorten it"
        total = len(items) + (len(data.get(field) or []) if mode == "add" else 0)
        if mode != "remove" and total > MAX_LIST_ITEMS:
            return f"Too many items in {field} (max {MAX_LIST_ITEMS}); remove some first"
    elif field == "goals":
        combined = f"{data.get('goals') or ''}; {value}" if mode == "add" else value
        if len(combined) > MAX_GOALS_CHARS:
            return f"Too long: goals can be at most {MAX_GOALS_CHARS} characters in total; shorten them"
    return None


def _apply_change(data: dict, field: str, value: str, mode: str) -> tuple[str | None, str | None]:
    """Apply one edit to the profile dict in place. Returns (error, note); both None = applied."""
    if field not in UserProfile.model_fields:
        return f"Unknown profile field '{field}' (allowed: {', '.join(UserProfile.model_fields)})", None
    if error := _too_long(data, field, value, mode):
        return error, None
    if field in LIST_PROFILE_FIELDS:
        current, items = data[field], _items(value)
        if mode == "set":
            data[field] = items
        elif mode == "remove":
            wanted = {i.lower() for i in items}
            data[field] = [c for c in current if c.lower() not in wanted]
            if len(data[field]) == len(current):
                return f"None of {items} is in {field}", None
        else:  # add
            new = [i for i in items if i.lower() not in {c.lower() for c in current}]
            if not new:
                return None, f"{items} already there, nothing added"
            data[field] = [*current, *new]
    elif mode == "remove":
        return f"'{field}' isn't a list; send the new value instead", None
    elif field == "goals" and mode == "add" and data.get(field):
        # "add to my goals: X" extends the text; mode 'set' replaces it
        if value.lower() in data[field].lower():
            return None, "already in your goals, nothing added"
        data[field] = f"{data[field].rstrip(' .;')}; {value}"
    elif field in ("location", "age"):  # the same checks as /start: no junk country, no age of 5 or 500
        from matcher import read_age, read_country
        try:
            data[field] = read_country(value) if field == "location" else read_age(value)
        except ValueError as exc:
            return f"Not saved: {exc}", None
    elif field == "max_application_fee" and value.lower() in NONE_WORDS:
        data[field] = None
    else:
        data[field] = value  # Pydantic converts "20" -> 20, "true" -> True, "15.5" -> 15.5
    return None, None


async def update_profile(user_id: str, changes: list[dict] | None = None, field: str | None = None,
                         value: str | None = None, mode: str = "add") -> dict:
    """Apply one or more profile edits in order and save them together. `changes` items are
    {field, value, mode}; field/value/mode is the single-edit shorthand. List fields (fields_of_interest,
    skills, languages): mode 'add' appends comma-separated items, 'remove' deletes matching items
    (case-insensitive), 'set' replaces the whole list (how a wrong item gets corrected). Other fields
    are replaced. A failing change is reported and skipped; the rest still apply. The result includes
    the whole profile afterwards, so the reply never has to guess current values."""
    if changes is None:
        if field is None:
            return {"error": "No changes given"}
        changes = [{"field": field, "value": value or "", "mode": mode}]
    profile = await db.get_user_profile(user_id)
    if profile is None:
        return {"error": f"No profile stored for user '{user_id}'"}

    data, results = profile.model_dump(), []
    for change in changes:
        f, m = change.get("field"), change.get("mode") or "add"
        v = str(change.get("value") or "").strip()
        if f == MEMORY_NOTE and m == "remove":  # "forget that note": by [ID] or by its text, never a new note
            results.append({"field": f, "mode": m, **await _forget_note(user_id, v)})
            continue
        if f == MEMORY_NOTE:  # a lasting preference sent along with profile edits ("...and remember Y")
            saved = await remember(user_id, v)
            results.append({"field": f, "ok": "error" not in saved, **saved})
            continue
        before = data.get(f)
        error, note = _apply_change(data, f, v, m)
        if error is None:
            try:
                data = UserProfile.model_validate(data).model_dump()
            except ValidationError as exc:
                data[f] = before
                error = f"Invalid value for {f}: {exc.errors()[0]['msg']}"
        if error:
            results.append({"field": f, "mode": m, "ok": False, "error": error, "current_value": before})
        else:
            results.append({"field": f, "mode": m, "ok": True, "old_value": before, "new_value": data[f],
                            **({"note": note} if note else {})})

    updated = UserProfile.model_validate(data)
    if updated != profile:
        await db.store_user_profile(user_id, updated)
    return {"ok": all(r["ok"] for r in results), "changes": results, "profile_now": updated.model_dump()}


async def general_question(user_id: str, question: str) -> dict:
    """No data lookup beyond the profile: the agent's second LLM call answers using this context."""
    profile = await db.get_user_profile(user_id)
    return {"question": question, "profile": profile.model_dump() if profile else None}


# ---------------------------------------------------------------- reminders

MAX_REMINDER_DAYS = 366


def _reminder_brief(r: dict) -> dict:
    out = {"reminder_id": r["id"], "remind_on": r["remind_on"], "note": r.get("note")}
    if r.get("opportunity_id"):
        out |= {"opportunity_id": r["opportunity_id"], "title": r.get("title"), "deadline_parsed": r.get("deadline_parsed")}
    return {k: v for k, v in out.items() if v is not None}


async def set_reminder(user_id: str, date: str, opportunity_id: int | None = None, note: str | None = None) -> dict:
    """date = ISO 'YYYY-MM-DD' (the model resolves 'Friday', 'in 3 days' using today's date). Reminders are
    sent once, on that day, from the morning (reminders.REMINDER_HOUR); there is no time of day."""
    try:
        day = _date.fromisoformat(str(date).strip())
    except ValueError:
        return {"error": f"'{date}' is not a date; expected YYYY-MM-DD"}
    today = _date.today()
    if day < today:
        return {"error": f"{day} is in the past (today is {today})"}
    if day > today + timedelta(days=MAX_REMINDER_DAYS):
        return {"error": "Reminders can be set at most a year ahead"}
    opp = None
    if opportunity_id not in (None, "", 0):
        try:
            opp = await _require_opportunity(opportunity_id)
        except LookupError as exc:
            return {"error": str(exc)}
    note = (note or "").strip()[:300] or None
    if opp is None and note is None:
        return {"error": "Nothing to remind about: give an opportunity ID or a note"}
    reminder_id = await db.add_reminder(user_id, day, opp["id"] if opp else None, note)
    out = {"ok": True, "reminder_id": reminder_id, "remind_on": day.isoformat(), "days_from_today": (day - today).days,
           "note": note, "delivery": "sent in the morning of that day"}
    if opp:
        out |= {"opportunity_id": opp["id"], "title": opp["title"], "deadline_parsed": opp["deadline_parsed"]}
        if opp["deadline_parsed"] and day > _date.fromisoformat(opp["deadline_parsed"]):
            out["warning"] = f"The reminder is after the deadline ({opp['deadline_parsed']})"
    return out


async def list_reminders(user_id: str) -> dict:
    pending = await db.get_pending_reminders(user_id)
    return {"today": _date.today().isoformat(), "count": len(pending),
            "reminders": [_reminder_brief(r) for r in pending],
            "automatic": "Saved opportunities also get automatic deadline alerts 7, 3 and 1 days before and on the day."}


async def cancel_reminder(user_id: str, reminder_id: int) -> dict:
    if await db.cancel_reminder(user_id, int(reminder_id)):
        return {"ok": True, "cancelled_reminder_id": int(reminder_id)}
    return {"error": f"No pending reminder with ID {reminder_id}", "pending": [
        _reminder_brief(r) for r in await db.get_pending_reminders(user_id)]}


# ---------------------------------------------------------------- long-term memory

MAX_MEMORIES = 50
MAX_MEMORY_CHARS = 300


async def remember(user_id: str, note: str) -> dict:
    """Store a lasting fact about the user (not a profile field). Shown in /memory."""
    note = " ".join((note or "").split())
    if not note:
        return {"error": "Nothing to remember"}
    if len(note) > MAX_MEMORY_CHARS:
        return {"error": f"Too long for a memory note ({len(note)} characters, max {MAX_MEMORY_CHARS}); shorten it"}
    existing = await db.get_memories(user_id)
    if len(existing) >= MAX_MEMORIES:
        return {"error": f"Memory is full ({MAX_MEMORIES} notes). Delete old ones with /memory first."}
    memory_id = await db.add_memory(user_id, note)
    if memory_id is None:
        return {"ok": True, "note": note, "already_known": True}
    return {"ok": True, "memory_id": memory_id, "note": note, "total_notes": len(existing) + 1}


async def _forget_note(user_id: str, value: str) -> dict:
    """update_profile(memory_note, mode remove): the note whose [ID] is `value` ("12", "#12", "[12]"),
    else the one note whose text matches (exactly, or as the only note containing it). Never adds one."""
    notes = await db.get_memories(user_id)
    key = value.strip().strip("[]#").strip()
    match = [n for n in notes if key.isdigit() and n["id"] == int(key)]
    if not match:
        lowered = " ".join(value.lower().split())
        match = [n for n in notes if n["text"].lower() == lowered] or \
                [n for n in notes if lowered and lowered in n["text"].lower()]
    if len(match) != 1:
        return {"ok": False, "error": f"No single memory note matches '{value}'; nothing was removed",
                "notes": [{"memory_id": n["id"], "note": n["text"]} for n in notes]}
    await db.delete_memory(user_id, match[0]["id"])
    return {"ok": True, "forgotten_memory_id": match[0]["id"], "forgotten_note": match[0]["text"]}


async def forget(user_id: str, memory_id: int) -> dict:
    """Delete one memory note by its ID (the IDs are in the system prompt and in /memory)."""
    if await db.delete_memory(user_id, int(memory_id)):
        return {"ok": True, "forgotten_memory_id": int(memory_id)}
    return {"error": f"No memory note with ID {memory_id}",
            "notes": [{"memory_id": m["id"], "note": m["text"]} for m in await db.get_memories(user_id)]}


# ---------------------------------------------------------------- weekly digest

WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")


def _digest_brief(settings: dict) -> dict:
    return {"enabled": settings["enabled"], "day": WEEKDAYS[settings["weekday"]].capitalize(),
            "what": "Every week: opportunities notified in the last 7 days you haven't saved/dismissed yet, and "
                    "saved ones closing within 2 weeks. /digest shows it now."}


async def set_digest(user_id: str, enabled: bool | None = None, day: str | None = None) -> dict:
    """Turn the weekly digest on/off or move it to another weekday."""
    weekday = None
    if day:
        key = day.strip().lower()
        matches = [i for i, name in enumerate(WEEKDAYS) if name.startswith(key[:3])]
        if not matches:
            return {"error": f"Unknown day '{day}'; use a weekday name like 'friday'"}
        weekday = matches[0]
    if enabled is None and weekday is None:
        return {"ok": True, "unchanged": True, "digest": _digest_brief(await db.get_digest_settings(user_id))}
    if weekday is not None and enabled is None:
        enabled = True  # "send it on Fridays" also means "send it"
    settings = await db.set_digest_settings(user_id, enabled=enabled, weekday=weekday)
    return {"ok": True, "digest": _digest_brief(settings)}


async def pause_notifications(user_id: str, paused: bool = True, until: str | None = None) -> dict:
    """Stop (or restart) everything the bot sends by itself. until = ISO day the pause ends by itself."""
    today = date.today()
    if not paused:
        resumed = await pause.resume(user_id, today)
        return {"ok": True, "paused": False, "was_paused": resumed["was_paused"],
                "missed_while_paused": resumed["missed"], "more_missed": resumed["more"]}
    end = None
    if until:
        try:
            end = date.fromisoformat(str(until).strip())
        except ValueError:
            return {"error": f"'{until}' is not a date; expected YYYY-MM-DD"}
        if end <= today:
            return {"error": f"{end} is not in the future (today is {today})"}
    await db.set_pause(user_id, end)
    return {"ok": True, "paused": True, "until": end.isoformat() if end else None,
            "what_stops": "new-post notifications, deadline alerts, reminders and the weekly digest",
            "note": "Channels are still read, so nothing is lost: matches found meanwhile are listed in one "
                    "message when notifications resume (say 'resume notifications' or /resume)."}


TOOLS = {
    "search_opportunities": search_opportunities,
    "get_saved": get_saved,
    "get_deadlines": get_deadlines,
    "get_opportunity_details": get_opportunity_details,
    "save_opportunity": save_opportunity,
    "dismiss_opportunity": dismiss_opportunity,
    "mark_applied": mark_applied,
    "update_profile": update_profile,
    "general_question": general_question,
    "set_reminder": set_reminder,
    "list_reminders": list_reminders,
    "cancel_reminder": cancel_reminder,
    "remember": remember,
    "forget": forget,
    "set_digest": set_digest,
    "pause_notifications": pause_notifications,
}
