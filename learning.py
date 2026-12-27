"""Learning from the user's feedback (ROADMAP levels 2-3 + bandit exploration).

Each part switches itself on only when there's enough feedback; before that, behaviour is unchanged.

Level 2, learned preferences (>= MIN_FOR_PREFERENCES decisions): once a week Gemini turns the user's
  saves/dismissals into up to MAX_LEARNED short notes, stored as memory notes starting "Learned: ".
  Scoring already reads memory notes, so they shape new scores; the user sees them in /memory and
  can delete one (db.delete_memory remembers it as rejected: never re-added).
Level 3, personal threshold (>= MIN_FOR_THRESHOLD decisions on notified posts): once a week, a
  deterministic rule moves the user's notify threshold by STEP:
  - up, if posts notified just above it (threshold .. +BAND) are mostly dismissed (>= DISMISS_RATE);
  - down, if bandit posts just below it are often saved (>= SAVE_RATE).
  Kept within MIN_THRESHOLD..MAX_THRESHOLD. "Seen it already" dismissals don't count.
Bandit (explore): a post that just missed the threshold (threshold - BAND .. threshold), fits, and isn't
  ruled out is sent with probability EPSILON, at most one a day, marked 🔍. Without it the bot could
  never find out that its threshold is too strict: the user never sees what it doesn't send.
"""
import logging
import random
from datetime import datetime, timedelta

from pydantic import BaseModel, Field

import db
from gemini import generate_structured, usage as gemini_usage

logger = logging.getLogger(__name__)

MIN_FOR_PREFERENCES = 20
MIN_FOR_THRESHOLD = 30
MAX_LEARNED = 5
STEP = 5
BAND = 10
MIN_THRESHOLD, MAX_THRESHOLD = 45, 80
DISMISS_RATE = 0.75
MIN_ABOVE = 8     # decided posts in the band above the threshold, before raising it
SAVE_RATE = 0.5
MIN_EXPLORED = 3  # decided bandit posts, before lowering it
EPSILON = 0.15
WEEK = timedelta(days=7)
KEPT = ("saved", "applied")


def decided(rows: list[dict]) -> list[dict]:
    """Notifications the user gave real feedback on ('seen it already' dismissals don't say anything)."""
    return [r for r in rows if r["action"] in KEPT
            or (r["action"] == "dismissed" and (r.get("notes") or "") != "reason:known")]


def threshold_rule(rows: list[dict], threshold: int) -> int:
    """Level 3: the new threshold from notified posts' scores and decisions (pure, testable)."""
    rows = decided(rows)
    if len(rows) < MIN_FOR_THRESHOLD:
        return threshold
    above = [r for r in rows if not r["explore"] and r["score"] is not None and threshold <= r["score"] < threshold + BAND]
    explored = [r for r in rows if r["explore"]]
    if len(explored) >= MIN_EXPLORED and sum(r["action"] in KEPT for r in explored) / len(explored) >= SAVE_RATE:
        return max(MIN_THRESHOLD, threshold - STEP)
    if len(above) >= MIN_ABOVE and sum(r["action"] == "dismissed" for r in above) / len(above) >= DISMISS_RATE:
        return min(MAX_THRESHOLD, threshold + STEP)
    return threshold


async def threshold_for(user_id: str, default: int) -> int:
    """The user's learned notify threshold, or the default."""
    learned = (await db.get_learning_state(user_id))["threshold"]
    return learned if learned is not None else default


def explore_candidate(match: dict, threshold: int) -> bool:
    """Just below the threshold, fits, not ruled out by eligibility or the hard filters."""
    score = match.get("relevance_score")
    return (match.get("passed_hard_filters", True) and score is not None
            and threshold - BAND <= score < threshold and match.get("eligibility") != "not_eligible")


async def should_explore(user_id: str, match: dict, threshold: int, rng=random.random) -> bool:
    if not explore_candidate(match, threshold) or rng() >= EPSILON:
        return False
    return not await db.explored_today(user_id)


class LearnedPreferences(BaseModel):
    notes: list[str] = Field(description=f"At most {MAX_LEARNED} short preference statements, English, one sentence each")


PREFERENCES_PROMPT = f"""You learn a person's taste in opportunities from what they did with posts a \
bot sent them (saved / applied = wanted it; dismissed = didn't, with a reason when given: field = not \
their field, cost = too expensive, eligibility = not eligible).

Write at most {MAX_LEARNED} short statements about their preferences that the decisions clearly show: \
each must be supported by at least 3 decisions and contradicted by none. Start with "Prefers", \
"Usually saves", "Usually dismisses", "Not interested in", e.g. "Usually dismisses paid online \
courses". Don't restate their profile or existing notes, don't guess from one or two examples, and \
never write a statement the person removed before (listed below). Fewer is better than weak ones; \
an empty list is fine."""


def _decision_line(d: dict) -> str:
    fields = ", ".join(d.get("eligible_fields") or [])
    reason = f" (reason: {d['reason']})" if d.get("reason") else ""
    return (f"- {d['action'].upper()}{reason}: {d['title']} | type {d.get('type')} | fields {fields or '-'} | "
            f"country {d.get('country')} | fee {d.get('application_fee') or '-'}")


async def refresh_preferences(user_id: str, feedback: list[dict]) -> list[str] | None:
    """Level 2. None = not enough feedback yet (nothing changed)."""
    if len(feedback) < MIN_FOR_PREFERENCES:
        return None
    profile = await db.get_user_profile(user_id)
    own_notes = [m["text"] for m in await db.get_memories(user_id) if not m["text"].startswith(db.LEARNED_PREFIX)]
    rejected = await db.rejected_learned(user_id)
    text = (f"PROFILE: {profile.model_dump_json() if profile else '-'}\n\nTHEIR OWN NOTES:\n"
            + ("\n".join(f"- {n}" for n in own_notes) or "-")
            + "\n\nREMOVED BEFORE (never write these again):\n" + ("\n".join(f"- {r}" for r in rejected) or "-")
            + "\n\nDECISIONS (newest first):\n" + "\n".join(_decision_line(d) for d in feedback))
    learned = await generate_structured(PREFERENCES_PROMPT, text, LearnedPreferences)
    rejected_lower = {r.lower() for r in rejected}
    notes = [" ".join(n.split()) for n in learned.notes if n.strip()]
    notes = [n for n in notes if n.lower() not in rejected_lower][:MAX_LEARNED]
    await db.replace_learned_notes(user_id, notes)
    return notes


async def weekly_update(user_id: str, default_threshold: int) -> dict:
    """Both levels for one user; records the run so it happens once a week."""
    state = await db.get_learning_state(user_id)
    feedback = await db.get_feedback_examples(user_id, limit=60)
    notes, counted = None, len(feedback)
    if state["feedback_count"] != len(feedback):  # new decisions since the last run
        try:
            with gemini_usage("learning", [user_id]):
                notes = await refresh_preferences(user_id, feedback)
        except Exception as exc:  # Gemini down: keep the old notes, retry next week (not every 30 minutes)
            logger.warning("Learned preferences for %s failed: %s: %s", user_id, type(exc).__name__, exc)
            counted = state["feedback_count"]
    old = state["threshold"] if state["threshold"] is not None else default_threshold
    new = threshold_rule(await db.notified_decisions(user_id), old)
    await db.save_learning_state(user_id, new if new != default_threshold or state["threshold"] is not None else None,
                                 counted)
    if new != old:
        logger.info("Learning: threshold for %s %s -> %s", user_id, old, new)
    return {"notes": notes, "threshold": new}


async def run_weekly(default_threshold: int, now: datetime | None = None) -> int:
    """Called from reminders.run_forever: every user whose last learning run is a week old."""
    now = now or datetime.utcnow()  # updated_at is SQLite CURRENT_TIMESTAMP = UTC
    done = 0
    for user_id in await db.all_user_ids():
        updated = (await db.get_learning_state(user_id))["updated_at"]
        if updated and now - datetime.fromisoformat(str(updated)) < WEEK:
            continue
        try:
            await weekly_update(user_id, default_threshold)
            done += 1
        except Exception as exc:  # Gemini down etc.: try again at the next check
            logger.warning("Learning update for %s failed: %s: %s", user_id, type(exc).__name__, exc)
    return done
