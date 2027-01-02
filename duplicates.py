"""Don't notify twice about the same opportunity posted twice in different words.

Channels often repost one event: an English announcement and, a day later, an Uzbek one with another
title ("Zero to One AI Hackathon" vs "SI Hackathon") and sometimes no deadline. The storage dedup
(exact text, or title+deadline+country) can't see that, so both got notified.

Before a notification, notified_twin() compares the new post with the posts this user was already
notified about recently:
1. same official link (apply_url, normalised; social/aggregator links don't count): a twin, no LLM;
2. otherwise the closest few by embedding go to one Gemini call that judges "same opportunity?".
   Embeddings alone can't decide: two different AI hackathons in Tashkent score as close (~0.86-0.89)
   as the same hackathon in two languages, but they're enough to pick candidates.
Two set deadlines that differ are never twins (could be an extension: the user should hear about it).
Any failure returns None, i.e. notify as before: a rare double beats a missed opportunity.
"""
import logging
import math
from urllib.parse import urlparse

from pydantic import BaseModel, Field

import db
from config import GEMINI_EMBED_MODEL
from eligibility import AGGREGATORS, SKIP_HOSTS
from gemini import DATA_RULE, fence, generate_structured
from semantic import _from_blob, ensure_embeddings

logger = logging.getLogger(__name__)

LOOKBACK_DAYS = 60   # compare with notifications from this far back
MAX_JUDGED = 3       # candidates sent to the LLM judge
MIN_SIMILARITY = 0.75  # below this, not even a candidate (unrelated posts measure ~0.65-0.72)

JUDGE_PROMPT = """You decide whether a NEW Telegram post announces the SAME opportunity as one of \
some EARLIER posts (same event/programme/competition/scholarship and the same edition), possibly \
worded differently, in another language, or with another title.

Same: identical prize amounts, dates, organisers, venue or link details, even if the title differs \
("Zero to One AI Hackathon" and "SI Hackathon" with the same 48 mln prize pool and the same website).
Different: another event of the same kind (two different hackathons in the same city), another \
edition or year, or another programme by the same organiser. If unsure, answer null.
""" + DATA_RULE


class TwinVerdict(BaseModel):
    same_as: int | None = Field(description="The id of the EARLIER post that is the same opportunity, or null")
    reason: str = Field(description="One short sentence")


def normalise_url(url: str | None) -> str | None:
    """host + path, lowercase, no www/scheme/query/trailing slash; None for links that don't identify
    an opportunity (social networks, Telegram, aggregator sites)."""
    if not url or not url.startswith("http"):
        return None
    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").lower().removeprefix("www.")
    if not host or any(s in host for s in SKIP_HOSTS) or any(host.endswith(a) for a in AGGREGATORS):
        return None
    return host + parsed.path.rstrip("/").lower()


def deadlines_compatible(a, b) -> bool:
    """Equal, or at least one unknown (a repost often leaves the deadline out)."""
    return a is None or b is None or str(a) == str(b)


def _describe(o: dict) -> str:
    fields = ("title", "type", "deadline_raw", "deadline_parsed", "country", "apply_url", "summary",
              "benefits", "funding_details", "eligibility_requirements")
    return "\n".join(f"{k}: {o.get(k)}" for k in fields if o.get(k) not in (None, "", []))


async def _judge(new: dict, candidates: list[dict]) -> int | None:
    text = ("NEW POST:\n" + fence("NEW POST", _describe(new)) + "\n\n"
            + "\n\n".join(f"EARLIER POST id={c['id']}:\n" + fence("EARLIER POST", _describe(c))
                          for c in candidates))
    verdict = await generate_structured(JUDGE_PROMPT, text, TwinVerdict)
    ids = {c["id"] for c in candidates}
    if verdict.same_as in ids:
        logger.info("Duplicate of #%s: %s", verdict.same_as, verdict.reason)
        return verdict.same_as
    return None


async def notified_twin(opportunity_id: int, opp: dict, user_id: str) -> int | None:
    """`opp`: the new post's extracted fields (OpportunityData as a JSON dict). Id of an earlier post about the same opportunity that this user was already notified about,
    or None (no twin, or the check failed)."""
    try:
        earlier = [o for o in await db.recently_notified(user_id, LOOKBACK_DAYS, exclude_id=opportunity_id)
                   if deadlines_compatible(o.get("deadline_parsed"), opp.get("deadline_parsed"))]
        if not earlier:
            return None
        if (url := normalise_url(opp.get("apply_url"))) is not None:
            for o in earlier:
                if normalise_url(o.get("apply_url")) == url:
                    logger.info("#%s has the same link as #%s: duplicate", opportunity_id, o["id"])
                    return o["id"]

        ids = [opportunity_id] + [o["id"] for o in earlier]
        await ensure_embeddings(ids)
        vectors = await db.load_embeddings(ids, GEMINI_EMBED_MODEL)
        if opportunity_id not in vectors:
            return None
        mine = _from_blob(vectors[opportunity_id])
        scored = sorted(((math.fsum(a * b for a, b in zip(mine, _from_blob(vectors[o["id"]]))), o)
                         for o in earlier if o["id"] in vectors), key=lambda x: x[0], reverse=True)
        close = [o for sim, o in scored[:MAX_JUDGED] if sim >= MIN_SIMILARITY]
        if not close:
            return None
        return await _judge({"id": opportunity_id, **opp}, close)
    except Exception as exc:  # embeddings/Gemini down: notify rather than risk dropping a post
        logger.warning("Duplicate check for #%s failed: %s: %s", opportunity_id, type(exc).__name__, exc)
        return None
