import re
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, field_validator
from pydantic.json_schema import SkipJsonSchema

OpportunityType = Literal[
    "scholarship", "internship", "competition", "grant", "fellowship",
    "program", "conference", "research", "reminder", "other",
]
EducationLevel = Literal["high school", "gap-year", "undergraduate", "masters", "phd", "anyone"]
Language = Literal["en", "uz", "ru", "other"]


# Rolling / ongoing applications, en / uz (Latin + Cyrillic) / ru. A post with no date and none of these is a
# reminder, ad, teaser or follow-up (seen: hackathon follow-ups without the date shown as "open" for weeks).
ROLLING = re.compile(
    r"rolling|until (the )?(positions?|spots?|places?) (are|is) filled|year[- ]round|no deadline|"
    r"(apply|applications?|accepted|admission|enrol\w*)\W+(\w+\W+){0,3}?(any ?time|ongoing)|ongoing (basis|admissions?|recruitment)|"
    r"open all year|doimiy|istalgan vaqt|har doim|muddatsiz|yil davomida|доимий|исталган вақт|муддатсиз|"
    r"в любое время|постоянн|бессрочн|круглый год|без дедлайна", re.I)
ROLLING_DAYS = 45  # a rolling post counts as open this long after it was stored; a repost restarts it


def deadline_kind(deadline_parsed, *texts: str | None) -> str:
    """'date' (a deadline was found), 'rolling' (the post says applications are ongoing) or 'none' (no
    deadline stated: treated as not open). Decided in code, not by the model."""
    if deadline_parsed:
        return "date"
    return "rolling" if any(t and ROLLING.search(t) for t in texts) else "none"


class OpportunityData(BaseModel):
    title: str = Field(description="Official name of the opportunity, in the post's original language")
    type: OpportunityType
    deadline_raw: str | None = Field(description="Deadline exactly as written in the post")
    deadline_parsed: date | None = Field(
        default=None,
        description="The deadline as a YYYY-MM-DD date; null for rolling/open/no deadline",
    )
    eligibility_requirements: str | None = Field(
        description="Age limits, citizenship, GPA, language scores, experience, etc."
    )
    eligible_countries: list[str] = Field(
        description="Countries/regions whose citizens or residents may apply, in English, only if the post "
        "restricts this (e.g. ['EU'], ['Uzbekistan'], ['USA', 'Canada']); ['worldwide'] if explicitly "
        "open to all countries; [] if not stated"
    )
    education_level: list[EducationLevel] = Field(
        description="Levels that can apply; 'anyone' only if explicitly open to all; empty if not stated"
    )
    eligible_fields: list[str] = Field(description="Fields of study/work, e.g. ['ML', 'CS', 'engineering']")
    benefits: list[str] = Field(
        description="What participants get, e.g. '$500 cash prize', 'travel covered', 'publication'"
    )
    funding_details: str | None = Field(description="What specifically is funded/covered")
    country: str = Field(description="Host country, 'online', or 'unknown' if not stated")
    apply_url: str | None
    application_fee: str | None = Field(description="e.g. '$15' or 'free'; null if not mentioned")
    summary: str = Field(
        description="2-3 sentences in the post's original language: what it is, where (online/offline + location), key dates"
    )
    is_opportunity: bool = Field(description="False for news, updates, ads, or promos")
    original_language: Language = Field(description="Dominant language of the post")
    listed_count: int = Field(
        default=1,
        description="How many SEPARATE opportunities the post announces or lists, each with its own name and its "
        "own link or deadline (a digest of 5 programs = 5). 1 for a post about one opportunity, even with "
        "several tracks, prizes, cities or dates")
    # Set from Telegram metadata (e.g. "@EduGrandsUz"), never by the LLM: hidden from Gemini's schema.
    source_channel: SkipJsonSchema[str | None] = None

    @field_validator("deadline_parsed", mode="before")
    @classmethod
    def _invalid_date_to_none(cls, value):
        """A malformed LLM date shouldn't fail the whole extraction; deadline_raw is still kept."""
        if isinstance(value, str):
            try:
                return date.fromisoformat(value.strip())
            except ValueError:
                return None
        return value


MAX_LISTED = 10  # items taken from one list post (each is scored per user)


class ListedOpportunity(OpportunityData):
    """One opportunity of a post that lists several (extract.extract_listed)."""
    listed_count: SkipJsonSchema[int] = 1
    source_excerpt: str = Field(
        description="Only the lines of the post about THIS opportunity, copied verbatim (name, details, "
        "deadline, link)")


class ListedOpportunities(BaseModel):
    opportunities: list[ListedOpportunity] = Field(description="Every opportunity the post lists, in order")


# ---------- Layer 2: matching ----------

MatchAction = Literal["highly_relevant", "worth_a_look", "not_for_you", "apply_but_email_first"]
Eligibility = Literal["eligible", "not_eligible", "unclear"]


class UserProfile(BaseModel):
    location: str
    age: int
    education_level: str
    fields_of_interest: list[str]
    skills: list[str] = []  # no longer asked in /start (2026-12-30): added in chat ("I'm good at Python")
    languages: list[str]
    max_application_fee: float | None = None  # USD; None means no limit
    no_fee_preferred: bool = False
    goals: str = ""  # no longer asked in /start: added in chat

    # Length caps (2027-01-02, prompt-injection hardening): profiles go into scoring prompts, batched with
    # other people's; a real interest or goal is short, a long hidden instruction doesn't fit. Applied on
    # every load and save, so older stored profiles are capped too.
    @field_validator("location", "education_level", mode="before")
    @classmethod
    def _cap_short(cls, value):
        return value[:MAX_SHORT_FIELD].strip() if isinstance(value, str) else value

    @field_validator("goals", mode="before")
    @classmethod
    def _cap_goals(cls, value):
        return value[:MAX_GOALS_CHARS].strip() if isinstance(value, str) else value

    @field_validator("fields_of_interest", "skills", "languages", mode="before")
    @classmethod
    def _cap_list(cls, value):
        if not isinstance(value, list):
            return value
        items = [v[:MAX_ITEM_CHARS].strip() if isinstance(v, str) else v for v in value]
        return [v for v in items if v != ""][:MAX_LIST_ITEMS]


MAX_SHORT_FIELD = 100   # location, education level
MAX_GOALS_CHARS = 500
MAX_ITEM_CHARS = 80     # one interest / skill / language
MAX_LIST_ITEMS = 20


class MatchResult(BaseModel):
    opportunity_title: str
    passed_hard_filters: bool
    filter_failures: list[str] = []  # e.g. ["deadline_passed: expired 2026-01-15"]
    relevance_score: int | None = Field(default=None, ge=0, le=100)  # final score (only set if passed filters)
    match_explanation: str
    education_flag: str | None = None  # eligibility doubt worth an email (set when eligibility is 'unclear')
    action: MatchAction
    # Why the score is what it is: topic fit and eligibility are judged separately, then combined in code
    # (matcher.decide). eligibility_source/quote are set when the official page was read (eligibility.py).
    fit_score: int | None = Field(default=None, ge=0, le=100)
    eligibility: Eligibility | None = None
    eligibility_reason: str | None = None
    eligibility_source: str | None = None
    eligibility_quote: str | None = None
