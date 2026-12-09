"""End-to-end pipeline: post text -> extract -> store opportunity -> match -> store match."""
import logging

from db import (earlier_versions, get_feedback_examples, get_memories, get_opportunity_by_raw_text, get_user_profile,
                latest_action, record_action, store_match_result, store_opportunity)
from extract import extract_opportunity
from matcher import match_opportunity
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

    # Learning level 1: the user's recent saves/dismissals as examples (never this post itself).
    feedback = await get_feedback_examples(user_id, exclude_opportunity_id=opportunity_id)
    notes = [m["text"] for m in await get_memories(user_id, MEMORY_NOTES)]  # long-term memory
    match = await match_opportunity(opportunity, profile, feedback, notes, raw_text=text, opportunity_id=opportunity_id)
    match_result_id = await store_match_result(opportunity_id, match, user_id)
    extends_saved = await carry_over_save(opportunity_id, opportunity, user_id)

    return {
        "extends_saved": extends_saved,
        "opportunity_id": opportunity_id,
        "match_result_id": match_result_id,
        "opportunity": opportunity.model_dump(mode="json"),
        "match": match.model_dump(mode="json"),
    }
