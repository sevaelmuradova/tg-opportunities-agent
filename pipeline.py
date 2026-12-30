"""End-to-end pipeline: post text -> extract -> store opportunity -> match -> store match."""
import logging
import re
from typing import Awaitable, Callable, NamedTuple

from db import (earlier_versions, find_listed_original, get_feedback_examples, get_latest_match, get_memories,
                get_opportunity_by_raw_text, get_post_items, get_user_profile, latest_action, link_post_items,
                mark_split_checked, record_action, same_titled, set_post_items, set_raw_text, split_checked,
                store_match_result, store_opportunity)
from eligibility import links_in, useful_link
from extract import extract_listed, extract_opportunity
from gemini import usage as gemini_usage
from matcher import match_many, match_opportunity
from models import OpportunityData
from prefilter import likely_opportunity

logger = logging.getLogger(__name__)

MEMORY_NOTES = 30  # newest notes used for scoring (same as the agent)

# (channel '@x', message id) -> (post text as stored, publish date) or None. Set by the monitor (its
# Telegram account can read any public channel's post); None in tests/scripts = links aren't followed.
PostFetcher = Callable[[str, int], Awaitable[tuple[str, object] | None]]
post_fetcher: PostFetcher | None = None


async def carry_over_save(opportunity_id: int, opportunity, user_id: str) -> int | None:
    """A new post about an opportunity the user SAVED earlier (same title; typically a deadline
    extension): move the save to the new post, so deadline reminders use the new deadline.
    Returns the earlier post's id, or None."""
    if opportunity.deadline_parsed is None or await latest_action(opportunity_id, user_id) is not None:
        return None
    for earlier_id in await earlier_versions(opportunity_id, opportunity.title):
        if await latest_action(earlier_id, user_id) == "saved":
            await record_action(opportunity_id, user_id, "saved", notes=f"carried over from #{earlier_id}")
            return earlier_id
    return None


def skipped_post(text: str, source_channel: str | None) -> OpportunityData:
    """What a pre-filtered post is stored as: a non-opportunity (matching rejects it in the hard
    filters, no LLM call either). Stored so other subscribers and re-scans reuse it."""
    first_line = next((line.strip() for line in text.splitlines() if line.strip()), "(empty post)")[:80]
    return OpportunityData(
        title=first_line, type="other", deadline_raw=None, eligibility_requirements=None, eligible_countries=[],
        education_level=[], eligible_fields=[], benefits=[], funding_details=None, country="unknown", apply_url=None,
        application_fee=None, summary="Skipped by the pre-filter: no opportunity words or links.",
        is_opportunity=False, original_language="other", source_channel=source_channel)


class Unit(NamedTuple):
    """One opportunity of a post. `known` = an opportunity stored from its OWN earlier post that a list
    post only names again: a user who already has a match for it isn't scored again."""
    id: int
    data: OpportunityData
    raw: str
    known: bool = False


def _as_opportunity(row: dict) -> OpportunityData:
    return OpportunityData.model_validate({k: row[k] for k in OpportunityData.model_fields if k in row})


async def extract_units(text: str, source_channel: str | None, post_date=None) -> list[Unit]:
    """Layer 1 once per post -> one Unit per opportunity in the post.
    A normal post is one unit. A post that LISTS several opportunities (is_list_post) is stored once as
    a non-opportunity 'reminder' and each listed one becomes a unit: an opportunity the channel already
    posted on its own (find_listed_original: same link or title) is that stored row, with its deadline;
    a new one gets its own row (raw_text = its excerpt). Before, all but one were lost. If this exact
    text was already extracted (another subscriber, a re-scan, the same post in another channel), the
    stored result is reused: no Gemini call. Extraction doesn't depend on the user."""
    if (row := await get_opportunity_by_raw_text(text)) is not None:
        logger.debug("Reusing extraction of #%s", row["id"])
        return await stored_units(row)
    if not likely_opportunity(text):  # obvious chatter: no Gemini call (prefilter.py)
        logger.info("Pre-filter: skipped a post from %s (no opportunity words or links)", source_channel)
        opportunity = skipped_post(text, source_channel)
        return [Unit(await store_opportunity(opportunity, text, source_channel), opportunity, text)]
    with gemini_usage("extract", []):  # serves every subscriber: no user in particular
        opportunity = await extract_opportunity(text, post_date)  # post_date: year-less dates resolve from it
    opportunity = opportunity.model_copy(update={"source_channel": source_channel})
    if is_list_post(text, opportunity) and (units := await _split_list_post(text, source_channel, post_date, opportunity)):
        return units
    return [Unit(await store_opportunity(opportunity, text, source_channel), opportunity, text)]


async def stored_units(row: dict) -> list[Unit]:
    """The units of an already stored post: its items if it's a list post, else itself. Items still
    without a deadline whose link is a Telegram post are completed from that post (follow_links)."""
    if items := await get_post_items(row["id"]):
        units = [Unit(item["id"], _as_opportunity(item), item["raw_text"], item["id"] < row["id"]) for item in items]
        return await follow_links(row["id"], units)
    return [Unit(row["id"], _as_opportunity(row), row["raw_text"])]


TELEGRAM_POST = re.compile(r"https?://t\.me/(?:s/)?(\w+)/(\d+)/?", re.I)


async def _linked_post(unit: Unit) -> Unit | None:
    """A list item with no deadline that links to a Telegram post (EduGrands links each name to the
    program's own post): read that post like any other (stored once, reused by everyone) and use it if
    it is one opportunity. None if there's no fetcher, no such link, or it isn't one opportunity."""
    if post_fetcher is None or unit.data.deadline_parsed:
        return None
    link = TELEGRAM_POST.fullmatch((unit.data.apply_url or "").strip())
    if link is None:
        return None
    channel, message_id = f"@{link[1]}", int(link[2])
    try:
        fetched = await post_fetcher(channel, message_id)
    except Exception as exc:
        logger.info("Couldn't follow %s/%s: %s", channel, message_id, exc)
        return None
    if not fetched:
        return None
    text, post_date = fetched
    if (row := await get_opportunity_by_raw_text(text)) is not None:
        units = [Unit(row["id"], _as_opportunity(row), text)] if not await get_post_items(row["id"]) else []
    else:
        units = await extract_units(text, channel, post_date)
    if len(units) != 1 or not units[0].data.is_opportunity:
        return None
    return units[0]._replace(known=True)


async def follow_links(post_id: int, units: list[Unit]) -> list[Unit]:
    """Replace dateless items by their own linked posts (_linked_post); the list post is relinked."""
    resolved = [await _linked_post(u) or u for u in units]
    if [u.id for u in resolved] != [u.id for u in units]:
        await set_post_items(post_id, list(dict.fromkeys(u.id for u in resolved)))
        logger.info("List post #%s: %d item(s) completed from their own posts", post_id,
                    sum(a.id != b.id for a, b in zip(resolved, units)))
    seen, out = set(), []
    for u in resolved:
        if u.id not in seen:
            seen.add(u.id)
            out.append(u)
    return out


TELEGRAM_POST_LINK = re.compile(r"https?://t\.me/(?:s/)?\w+/\d+", re.I)  # a link to one post of a channel


async def resplit_stored(row: dict, text: str, source_channel: str | None, post_date=None) -> list[Unit] | None:
    """A list post stored BEFORE list posts were split, asked about now (forwarded or quoted): split it
    (1 Gemini call, once per post: split_checks). Two old shapes: a digest kept as one non-opportunity
    'reminder', or one opportunity of the list kept as the whole post (seen: a rue's archive post with
    ESPR, Wentworth, Franklin, Hong Kong… stored only as Franklin). None if it isn't one or splitting fails."""
    old_digest = not row["is_opportunity"] and row.get("type") == "reminder"
    if not (old_digest or row["is_opportunity"]) or await get_post_items(row["id"]) or await split_checked(row["id"]):
        return None
    if not is_list_post(text, _as_opportunity(row).model_copy(update={"listed_count": 2})):
        return None
    listed = await _list_items(text, source_channel, post_date)
    if listed is None:
        return None  # (a failed call isn't marked: tried again next time)
    await mark_split_checked(row["id"])
    if len(listed) < 2:
        return None
    if row["is_opportunity"]:
        # The row stays that one opportunity (its matches, saves and notifications point at it) with its
        # own lines as raw_text; the full text becomes the list post's row, the item finds the row again.
        own = next((i for i in listed if same_titled(i.title, row["title"]) or i.title == row["title"]), None)
        excerpt = own.source_excerpt.strip() if own else ""
        await set_raw_text(row["id"], excerpt if excerpt and excerpt != text.strip()
                           else f"{row['title']}\n{row.get('summary') or ''}")
    return await _store_list(text, source_channel, _as_opportunity(row), listed)


def is_list_post(text: str, opportunity: OpportunityData) -> bool:
    """Worth splitting: the model counted 2+ opportunities AND the post has 2+ different links to them
    (code, free): real pages, or Telegram posts (EduGrands' weekly list links each name to its own post).
    A recap that only names programs has no links: no extra Gemini call for it."""
    links = {u.lower().rstrip("/") for u in links_in(text) if useful_link(u) or TELEGRAM_POST_LINK.fullmatch(u)}
    return opportunity.listed_count >= 2 and len(links) >= 2


async def _list_items(text: str, source_channel: str | None, post_date) -> list | None:
    """The one extra Gemini call: the post's opportunities, or None if the call fails."""
    try:
        with gemini_usage("extract", []):
            return await extract_listed(text, post_date)
    except Exception as exc:
        logger.warning("List post from %s: splitting failed (%s); kept as one", source_channel, exc)
        return None


async def _split_list_post(text: str, source_channel: str | None, post_date,
                           opportunity: OpportunityData) -> list[Unit] | None:
    """One more Gemini call for a list post. None (= keep the single extraction) if it fails or finds < 2."""
    listed = await _list_items(text, source_channel, post_date)
    if listed is None or len(listed) < 2:
        return None
    return await _store_list(text, source_channel, opportunity, listed)


async def _store_list(text: str, source_channel: str | None, opportunity: OpportunityData,
                      listed: list) -> list[Unit]:
    """Store the list post (non-opportunity row) and each item (or reuse its own earlier post)."""
    # The post's own row must not look like one of its items: the first extraction often describes item 1
    # (same title/deadline/country -> the dedup index would merge item 1 into the post and lose it).
    first_line = next((line.strip() for line in text.splitlines() if line.strip()), "list post")[:80]
    post = opportunity.model_copy(update={
        "type": "reminder", "is_opportunity": False, "title": f"{first_line} (list of {len(listed)})",
        "deadline_raw": None, "deadline_parsed": None, "apply_url": None,
        "summary": "A post listing several opportunities; each is stored separately."})
    post_id = await store_opportunity(post, text, source_channel)
    units, seen = [], {post_id}
    for item in listed:
        data = OpportunityData.model_validate(
            item.model_dump(exclude={"source_excerpt", "listed_count"}) | {"source_channel": source_channel})
        if (original := await find_listed_original(source_channel, data.title, data.apply_url, post_id)) is not None:
            unit = Unit(original["id"], _as_opportunity(original), original["raw_text"], True)
        else:
            excerpt = item.source_excerpt.strip()
            raw = excerpt if excerpt and excerpt != text.strip() else f"{data.title}\n{data.summary}"
            unit = Unit(await store_opportunity(data, raw, source_channel), data, raw)
        if unit.id not in seen:  # (dedup: an item stored before keeps its id)
            seen.add(unit.id)
            units.append(unit)
    await link_post_items(post_id, [u.id for u in units])
    units = await follow_links(post_id, units)
    logger.info("List post from %s stored as #%s with %d opportunities (%d posted before): %s", source_channel,
                post_id, len(units), sum(u.known for u in units), ", ".join(f"#{u.id}" for u in units))
    return units


async def extract_or_reuse(text: str, source_channel: str | None, post_date=None) -> tuple[int, OpportunityData]:
    """The first (usually only) opportunity of a post: (id, data). See extract_units."""
    unit = (await extract_units(text, source_channel, post_date))[0]
    return unit.id, unit.data


def _combine(results: list[dict]) -> dict:
    """One result per post as before; a list post's result is its first item's plus "items" = all of them
    (monitor notifies each)."""
    return results[0] if len(results) == 1 else {**results[0], "items": results}


async def _known_result(unit: Unit, user_id: str, any_unit: bool = False) -> dict | None:
    """A known item (or, with any_unit, any unit) the user already has a match for: that match, no new
    scoring call."""
    if not (unit.known or any_unit) or (match := await get_latest_match(unit.id, user_id)) is None:
        return None
    return {"extends_saved": None, "opportunity_id": unit.id, "match_result_id": match["id"],
            "opportunity": unit.data.model_dump(mode="json"), "match": match, "known": True}


async def score_units(user_id: str, profile, units: list[Unit], reuse_matches: bool = False) -> dict:
    """Match each unit for one user and store it. Known items with a stored match are reused; with
    reuse_matches (a post the user forwarded to ask about) every unit with a stored match is."""
    results = []
    for unit in units:
        if (known := await _known_result(unit, user_id, any_unit=reuse_matches)) is not None:
            results.append(known)
            continue
        feedback, notes = await _learning_inputs(user_id, unit.id)
        with gemini_usage("score", [user_id]):
            match = await match_opportunity(unit.data, profile, feedback, notes, raw_text=unit.raw,
                                            opportunity_id=unit.id)
        results.append(await _store(user_id, unit.id, unit.data, match))
    return _combine(results)


async def process_post(text: str, source_channel: str | None, user_id: str, post_date=None) -> dict:
    """Run one post through Layers 1-3 for one user. Requires init_db() and a stored profile for user_id.
    Extraction happens once per post (extract_units); matching is per user and per opportunity."""
    profile = await get_user_profile(user_id)
    if profile is None:
        raise LookupError(f"No profile stored for user '{user_id}'; call store_user_profile() first")
    return await score_units(user_id, profile, await extract_units(text, source_channel, post_date))


async def process_post_many(text: str, source_channel: str | None, user_ids: list[str],
                            post_date=None) -> dict[str, dict | Exception]:
    """process_post for every subscriber of a channel at once: one extraction, and the LLM scoring in
    batches (matcher.match_many: one call per 8 users instead of one per user). Returns {user_id: result
    dict, or the exception for that user (LookupError = no profile yet)}; a failure that hits everyone
    (e.g. extraction) is raised."""
    profiles = {u: await get_user_profile(u) for u in user_ids}
    out: dict[str, dict | Exception] = {
        u: LookupError(f"No profile stored for user '{u}'") for u, p in profiles.items() if p is None}
    ready = [u for u, p in profiles.items() if p is not None]
    if not ready:
        return out
    per_user: dict[str, list[dict]] = {u: [] for u in ready}
    for unit in await extract_units(text, source_channel, post_date):
        to_score = []
        for u in ready:
            if (known := await _known_result(unit, u)) is not None:
                per_user[u].append(known)
            else:
                to_score.append(u)
        if not to_score:
            continue
        people = []
        for u in to_score:
            feedback, notes = await _learning_inputs(u, unit.id)
            people.append((profiles[u], feedback, notes))
        with gemini_usage("score", to_score):  # batched: each call's cost is shared by these users in /stats
            matches = await match_many(unit.data, people, raw_text=unit.raw, opportunity_id=unit.id)
        for u, match in zip(to_score, matches):
            if isinstance(out.get(u), Exception):
                continue
            try:
                per_user[u].append(await _store(u, unit.id, unit.data, match))
            except Exception as exc:  # e.g. a DB hiccup for one user: the others still get theirs
                out[u] = exc
    for u in ready:
        if not isinstance(out.get(u), Exception) and per_user[u]:
            out[u] = _combine(per_user[u])
    return out


async def _learning_inputs(user_id: str, opportunity_id: int) -> tuple[list[dict], list[str]]:
    """Learning level 1: the user's recent saves/dismissals as examples (never this post itself),
    plus their long-term memory notes."""
    feedback = await get_feedback_examples(user_id, exclude_opportunity_id=opportunity_id)
    notes = [m["text"] for m in await get_memories(user_id, MEMORY_NOTES)]
    return feedback, notes


async def _store(user_id: str, opportunity_id: int, opportunity: OpportunityData, match) -> dict:
    match_result_id = await store_match_result(opportunity_id, match, user_id)
    extends_saved = await carry_over_save(opportunity_id, opportunity, user_id)
    return {
        "extends_saved": extends_saved,
        "opportunity_id": opportunity_id,
        "match_result_id": match_result_id,
        "opportunity": opportunity.model_dump(mode="json"),
        "match": match.model_dump(mode="json"),
    }
