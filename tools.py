"""Agent tools: plain async data operations over db.py. No LLM calls in here.

Every tool takes user_id first (injected by the agent, never chosen by the model) and returns a
JSON-serializable dict. Problems are returned as {"error": "..."} so the agent can explain them.
"""
import re
from datetime import date

from pydantic import ValidationError

import db
from models import UserProfile

LIST_PROFILE_FIELDS = {"fields_of_interest", "skills", "languages"}
NONE_WORDS = {"none", "null", "no limit", "unlimited", ""}


def _brief(opp: dict) -> dict:
    """The fields worth showing in a list view."""
    keys = ("id", "title", "type", "deadline_raw", "deadline_parsed", "country", "application_fee",
            "summary", "apply_url", "source_channel", "relevance_score", "education_flag", "saved_notes")
    return {k: opp[k] for k in keys if opp.get(k) is not None}


async def _require_opportunity(opportunity_id: int) -> dict:
    opp = await db.get_opportunity_by_id(int(opportunity_id))
    if opp is None:
        raise LookupError(f"No opportunity with ID {opportunity_id}")
    return opp


async def search_opportunities(user_id: str, query: str = "", type: str | None = None, min_score: int = 50,
                               channel: str | None = None) -> dict:
    channel = db.normalize_channel(channel)
    results = await db.search_opportunities(user_id, query or "", type, int(min_score), channel=channel)
    out = {"query": query, "type": type, "min_score": min_score,
           "count": len(results), "opportunities": [_brief(o) for o in results]}
    if channel:
        # Only already-processed posts are searchable. Spell out which case this is, so the reply
        # can't confuse "nothing relevant" with "nothing from this channel has been scanned yet".
        stored = await db.count_channel_opportunities(channel)
        if not stored:
            note = (f"No posts from {channel} have been processed yet. Chat can't fetch channel history; "
                    "re-adding the channel in /channels scans its last 30 days (takes a few minutes).")
        elif not results:
            note = (f"{stored} posts from {channel} have been processed, but none scored {min_score} or "
                    "more for this user's profile (or they were dismissed).")
        else:
            note = f"Searched the {stored} processed posts from {channel}."
        out |= {"channel": channel, "channel_posts_stored": stored, "note": note}
    return out


async def get_saved(user_id: str) -> dict:
    saved = await db.get_saved_opportunities(user_id)
    return {"count": len(saved), "opportunities": [_brief(o) for o in saved]}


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
    return {"opportunity": opp}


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


def _items(value: str) -> list[str]:
    """'Uzbek, Russian; English (IELTS 8)' -> ['Uzbek', 'Russian', 'English (IELTS 8)']."""
    return [item.strip() for item in re.split(r"[,;\n]", value) if item.strip()]


def _apply_change(data: dict, field: str, value: str, mode: str) -> tuple[str | None, str | None]:
    """Apply one edit to the profile dict in place. Returns (error, note); both None = applied."""
    if field not in UserProfile.model_fields:
        return f"Unknown profile field '{field}' (allowed: {', '.join(UserProfile.model_fields)})", None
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


TOOLS = {
    "search_opportunities": search_opportunities,
    "get_saved": get_saved,
    "get_deadlines": get_deadlines,
    "get_opportunity_details": get_opportunity_details,
    "save_opportunity": save_opportunity,
    "dismiss_opportunity": dismiss_opportunity,
    "update_profile": update_profile,
    "general_question": general_question,
}
