"""End-to-end pipeline: post text -> extract -> store opportunity -> match -> store match."""
import logging

from db import (earlier_versions, get_feedback_examples, get_memories, get_opportunity_by_raw_text, get_user_profile,
                latest_action, record_action, store_match_result, store_opportunity)
from extract import extract_opportunity
from gemini import usage as gemini_usage
from matcher import match_many, match_opportunity
from models import OpportunityData
from prefilter import likely_opportunity

logger = logging.getLogger(__name__)

MEMORY_NOTES = 30  # newest notes used for scoring (same as the agent)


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


async def extract_or_reuse(text: str, source_channel: str | None, post_date=None) -> tuple[int, OpportunityData]:
    """Layer 1 once per post: if this exact text was already extracted (another subscriber of the same
    channel, a re-scan, the same post in another channel), reuse the stored result instead of a new
    Gemini call. Extraction doesn't depend on the user, so every subscriber gets the same data."""
    if (row := await get_opportunity_by_raw_text(text)) is not None:
        logger.debug("Reusing extraction of #%s", row["id"])
        return row["id"], OpportunityData.model_validate({k: row[k] for k in OpportunityData.model_fields if k in row})
    if not likely_opportunity(text):  # obvious chatter: no Gemini call (prefilter.py)
        logger.info("Pre-filter: skipped a post from %s (no opportunity words or links)", source_channel)
        opportunity = skipped_post(text, source_channel)
        return await store_opportunity(opportunity, text, source_channel), opportunity
    with gemini_usage("extract", []):  # serves every subscriber: no user in particular
        opportunity = await extract_opportunity(text, post_date)  # post_date: year-less dates resolve from it
    opportunity = opportunity.model_copy(update={"source_channel": source_channel})
    return await store_opportunity(opportunity, text, source_channel), opportunity


async def process_post(text: str, source_channel: str | None, user_id: str, post_date=None) -> dict:
    """Run one post through Layers 1-3 for one user. Requires init_db() and a stored profile for user_id.
    Extraction happens once per post (extract_or_reuse); matching is per user."""
    profile = await get_user_profile(user_id)
    if profile is None:
        raise LookupError(f"No profile stored for user '{user_id}'; call store_user_profile() first")

    opportunity_id, opportunity = await extract_or_reuse(text, source_channel, post_date)
    feedback, notes = await _learning_inputs(user_id, opportunity_id)
    with gemini_usage("score", [user_id]):
        match = await match_opportunity(opportunity, profile, feedback, notes, raw_text=text, opportunity_id=opportunity_id)
    return await _store(user_id, opportunity_id, opportunity, match)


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
    opportunity_id, opportunity = await extract_or_reuse(text, source_channel, post_date)
    people = []
    for u in ready:
        feedback, notes = await _learning_inputs(u, opportunity_id)
        people.append((profiles[u], feedback, notes))
    with gemini_usage("score", ready):  # batched: each call's cost is shared by these users in /stats
        matches = await match_many(opportunity, people, raw_text=text, opportunity_id=opportunity_id)
    for u, match in zip(ready, matches):
        try:
            out[u] = await _store(u, opportunity_id, opportunity, match)
        except Exception as exc:  # e.g. a DB hiccup for one user: the others still get theirs
            out[u] = exc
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
