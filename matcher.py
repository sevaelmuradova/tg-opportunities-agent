"""Layer 2: decide whether an extracted opportunity is worth sending to the user.

Stage 1 - hard_filter(): pure Python, no LLM. Rejects only on clear-cut facts.
Stage 2 - llm_score(): Gemini scores relevance for opportunities that survive Stage 1.

Everything in Stage 1 is deliberately conservative: when a value can't be parsed with
confidence (e.g. no deadline_parsed, an unknown currency, an unfamiliar region),
the opportunity passes and Stage 2 judges it.
"""
import re
from datetime import date

from pydantic import BaseModel, Field

from gemini import generate_structured
from models import MatchAction, MatchResult, OpportunityData, UserProfile

# ---------------------------------------------------------------- text helpers


def _normalize(text: str) -> str:
    """Lowercase and unify the many apostrophe variants used in Uzbek Latin (o‘, oʻ, o’ -> o')."""
    return re.sub(r"[‘’ʻʼ`]", "'", text.lower())


# ---------------------------------------------------------------- fee parsing

_FREE_WORDS = ("free", "no fee", "bepul", "tekin", "бесплатн", "бепул")
# Approximate rates to USD; only used to compare against a limit, so rough is fine.
_CURRENCIES = [
    (("$", "usd", "dollar", "доллар"), 1.0),
    (("€", "eur", "евро", "yevro"), 1.08),
    (("£", "gbp", "pound", "фунт"), 1.27),
    (("₽", "rub", "руб"), 0.011),
    (("so'm", "uzs", "сум", "сўм"), 0.000078),
]


def parse_fee_usd(raw: str | None) -> float | None:
    """Convert application_fee text to USD. None if missing or unparseable (unknown currency)."""
    if not raw:
        return None
    text = _normalize(raw)
    if any(word in text for word in _FREE_WORDS):
        return 0.0

    m = re.search(r"\d[\d\s,.]*", text)
    if not m:
        return None
    number = re.sub(r"\s", "", m.group()).rstrip(".,")
    if re.fullmatch(r"\d{1,3}(,\d{3})+(\.\d+)?", number):  # 1,000 / 1,000.50
        number = number.replace(",", "")
    else:  # 15,50 -> 15.50
        number = number.replace(",", ".")
    try:
        amount = float(number)
    except ValueError:
        return None
    if amount == 0:
        return 0.0

    for symbols, usd_rate in _CURRENCIES:
        if any(s in text for s in symbols):
            return amount * usd_rate
    return None  # number without a known currency: don't guess


# ---------------------------------------------------------------- country eligibility
# Works for any user location. Each eligible_countries entry is judged for the user's country:
# yes / no / can't tell. The post is rejected only when EVERY entry is a clear "no"; anything we
# can't judge (unknown region, "developing countries", an unrecognised user location) passes.


def _names(text: str) -> frozenset[str]:
    return frozenset(n.strip() for n in text.split(",") if n.strip())


_EU = _names("austria, belgium, bulgaria, croatia, cyprus, czechia, denmark, estonia, finland, france, germany, "
             "greece, hungary, ireland, italy, latvia, lithuania, luxembourg, malta, netherlands, poland, portugal, "
             "romania, slovakia, slovenia, spain, sweden")
_EEA = _EU | _names("iceland, liechtenstein, norway")
_CENTRAL_ASIA = _names("kazakhstan, kyrgyzstan, tajikistan, turkmenistan, uzbekistan, afghanistan")
_REGIONS: dict[str, frozenset[str]] = {
    "eu": _EU,
    "eea": _EEA,
    "schengen": (_EEA - _names("cyprus, ireland")) | _names("switzerland"),
    # Transcontinental countries (russia, turkey, caucasus, kazakhstan) count as in: conservative.
    "europe": _EEA | _names("switzerland, united kingdom, albania, andorra, belarus, bosnia and herzegovina, kosovo, "
                            "moldova, monaco, montenegro, north macedonia, san marino, serbia, ukraine, vatican, russia, "
                            "turkey, georgia, armenia, azerbaijan, kazakhstan"),
    "nordic": _names("denmark, finland, iceland, norway, sweden"),
    "g7": _names("canada, france, germany, italy, japan, united kingdom, united states"),
    "nato": _names("albania, belgium, bulgaria, canada, croatia, czechia, denmark, estonia, finland, france, germany, "
                   "greece, hungary, iceland, italy, latvia, lithuania, luxembourg, montenegro, netherlands, "
                   "north macedonia, norway, poland, portugal, romania, slovakia, slovenia, spain, sweden, turkey, "
                   "united kingdom, united states"),
    "oecd": _names("australia, austria, belgium, canada, chile, colombia, costa rica, czechia, denmark, estonia, "
                   "finland, france, germany, greece, hungary, iceland, ireland, israel, italy, japan, south korea, "
                   "latvia, lithuania, luxembourg, mexico, netherlands, new zealand, norway, poland, portugal, slovakia, "
                   "slovenia, spain, sweden, switzerland, turkey, united kingdom, united states"),
    "central asia": _CENTRAL_ASIA,
    "cis": _names("armenia, azerbaijan, belarus, kazakhstan, kyrgyzstan, moldova, russia, tajikistan, turkmenistan, "
                  "uzbekistan"),
    "asia": _CENTRAL_ASIA | _names(
        "armenia, azerbaijan, bahrain, bangladesh, bhutan, brunei, cambodia, china, cyprus, georgia, hong kong, india, "
        "indonesia, iran, iraq, israel, japan, jordan, kuwait, laos, lebanon, malaysia, maldives, mongolia, myanmar, "
        "nepal, north korea, oman, pakistan, palestine, philippines, qatar, russia, saudi arabia, singapore, "
        "south korea, sri lanka, syria, taiwan, thailand, timor-leste, turkey, united arab emirates, vietnam, yemen"),
    "africa": _names(
        "algeria, angola, benin, botswana, burkina faso, burundi, cabo verde, cameroon, central african republic, "
        "chad, comoros, congo, dr congo, djibouti, egypt, equatorial guinea, eritrea, eswatini, ethiopia, gabon, "
        "gambia, ghana, guinea, guinea-bissau, ivory coast, kenya, lesotho, liberia, libya, madagascar, malawi, mali, "
        "mauritania, mauritius, morocco, mozambique, namibia, niger, nigeria, rwanda, sao tome and principe, senegal, "
        "seychelles, sierra leone, somalia, south africa, south sudan, sudan, tanzania, togo, tunisia, uganda, zambia, "
        "zimbabwe"),
    "latin america": _names(
        "argentina, bolivia, brazil, chile, colombia, costa rica, cuba, dominican republic, ecuador, el salvador, "
        "guatemala, haiti, honduras, mexico, nicaragua, panama, paraguay, peru, puerto rico, uruguay, venezuela"),
}
_REGION_ALIASES = {
    "european union": "eu", "eu member states": "eu", "eu countries": "eu", "european economic area": "eea",
    "schengen area": "schengen", "schengen countries": "schengen", "european countries": "europe",
    "nordic countries": "nordic", "nordics": "nordic", "g7 countries": "g7", "nato countries": "nato",
    "oecd countries": "oecd", "commonwealth of independent states": "cis", "cis countries": "cis",
    "asian countries": "asia", "african countries": "africa", "latin american countries": "latin america",
    "south america": "latin america",
}
_COUNTRIES = frozenset().union(*_REGIONS.values()) | _names(
    "united states, canada, mexico, australia, new zealand, japan, south korea, china, india")
_COUNTRY_ALIASES = {
    "us": "united states", "usa": "united states", "u.s.": "united states", "united states of america": "united states",
    "america": "united states", "uk": "united kingdom", "u.k.": "united kingdom", "great britain": "united kingdom",
    "britain": "united kingdom", "england": "united kingdom", "korea": "south korea", "republic of korea": "south korea",
    "türkiye": "turkey", "turkiye": "turkey", "czech republic": "czechia", "uae": "united arab emirates",
    "holland": "netherlands", "the netherlands": "netherlands", "côte d'ivoire": "ivory coast",
    "cote d'ivoire": "ivory coast", "democratic republic of the congo": "dr congo", "drc": "dr congo",
    # Uzbek / Russian spellings (users type their location in /start in any language)
    "o'zbekiston": "uzbekistan", "ozbekiston": "uzbekistan", "uzbekiston": "uzbekistan", "узбекистан": "uzbekistan",
    "ўзбекистон": "uzbekistan", "qozog'iston": "kazakhstan", "казахстан": "kazakhstan", "қазақстан": "kazakhstan",
    "qirg'iziston": "kyrgyzstan", "кыргызстан": "kyrgyzstan", "киргизия": "kyrgyzstan", "tojikiston": "tajikistan",
    "таджикистан": "tajikistan", "turkmaniston": "turkmenistan", "туркменистан": "turkmenistan",
    "rossiya": "russia", "россия": "russia",
}
# Any entry containing one of these means "open to everyone".
_GLOBAL_TERMS = ("worldwide", "global", "international", "all countries", "any country", "all nationalities",
                 "any nationality", "everyone", "open to all")


def _clean_country(entry: str) -> str:
    entry = re.sub(r"\b(citizens?|residents?|nationals?|only|students?|from)\b", " ", _normalize(entry))
    return re.sub(r"\s+", " ", entry).strip(" .,()")


def _canon_country(name: str) -> str | None:
    name = _COUNTRY_ALIASES.get(name, name)
    return name if name in _COUNTRIES else None


def user_country(location: str) -> str | None:
    """'Uzbekistan', "O'zbekiston", 'Tashkent, Uzbekistan' -> 'uzbekistan'; a bare city -> None (unknown)."""
    cleaned = _clean_country(location)
    if country := _canon_country(cleaned):
        return country
    for part in re.split(r"[,/;()]", cleaned):
        if country := _canon_country(part.strip()):
            return country
    return None


def _entry_includes(entry: str, country: str) -> bool | None:
    """Can someone from `country` apply under this entry? True / False / None (can't tell)."""
    if any(term in _normalize(entry) for term in _GLOBAL_TERMS):
        return True
    cleaned = _clean_country(entry)
    if named := _canon_country(cleaned):
        return named == country
    region = _REGION_ALIASES.get(cleaned, cleaned)
    if region in _REGIONS:
        return country in _REGIONS[region]
    return None  # e.g. "developing countries", "LMIC", an unknown name


def country_excluded(opp: OpportunityData, location: str) -> bool:
    """True only when eligibility is explicitly limited to places that clearly exclude the user's country."""
    entries = [c for c in opp.eligible_countries if c.strip()]
    country = user_country(location)
    if not entries or country is None:
        return False  # not stated, or we don't know where the user is -> not explicit
    return all(_entry_includes(entry, country) is False for entry in entries)


# ---------------------------------------------------------------- enrollment proof

# Only documents that prove *current university enrollment*. A plain "transcript" is NOT here:
# a gap-year applicant has a school transcript, so that case goes to Stage 2 instead.
# Applied only to users we KNOW aren't at university; enrolled students have these documents, and an
# unrecognised education_level is left to Stage 2.
_ENROLLMENT_PROOF = (
    "enrollment letter", "enrolment letter", "proof of enrollment", "proof of enrolment",
    "enrollment certificate", "enrolment certificate", "certificate of enrollment",
    "certificate of enrolment", "enrollment verification", "enrolment verification",
    "university transcript", "transcript of records", "student id", "student card",
    "справка с места учебы", "справка об обучении", "студенческий билет",
    "o'qish joyidan ma'lumotnoma", "talabalik guvohnomasi", "talaba guvohnomasi",
)


NOT_ENROLLED_LEVELS = {"high_school", "gap_year", "working"}


def education_key(level: str) -> str:
    """'Gap year' / 'gap-year' / 'gap_year' -> 'gap_year'."""
    return re.sub(r"[\s\-]+", "_", level.strip().lower())


# ---------------------------------------------------------------- Stage 1


def hard_filter(opp: OpportunityData, profile: UserProfile, today: date | None = None) -> list[str]:
    """Deterministic checks. Returns failure reasons; an empty list means the opportunity passed."""
    today = today or date.today()
    failures: list[str] = []

    if not opp.is_opportunity:
        failures.append(f"is_not_opportunity: post type is '{opp.type}'")

    # deadline_parsed is resolved by the LLM in Layer 1; None (rolling/unknown) passes to Stage 2.
    if opp.deadline_parsed is not None and opp.deadline_parsed < today:
        failures.append(f"deadline_passed: expired {opp.deadline_parsed.isoformat()}")

    if country_excluded(opp, profile.location):
        failures.append(f"country_excluded: only for {', '.join(opp.eligible_countries)}")

    fee = parse_fee_usd(opp.application_fee)
    if fee is not None and profile.max_application_fee is not None and fee > profile.max_application_fee:
        failures.append(
            f"fee_too_high: {opp.application_fee} (~${fee:.2f}) > ${profile.max_application_fee:.2f}"
        )

    level = education_key(profile.education_level)
    requirements = _normalize(opp.eligibility_requirements or "")
    if level in NOT_ENROLLED_LEVELS and (proof := next((p for p in _ENROLLMENT_PROOF if p in requirements), None)):
        failures.append(f"education_hard_reject: requires proof of university enrollment ('{proof}'), you're {level}")

    return failures


# ---------------------------------------------------------------- Stage 2

SCORING_PROMPT = """You decide how relevant one opportunity is for one specific person.

You receive the person's profile and the opportunity as JSON (extracted earlier from a Telegram post; \
some text fields may be in Uzbek or Russian). The opportunity already passed hard filters (deadline, \
country, fee, proof of enrollment), so do not reject it for those reasons.

relevance_score (0-100):
- 80-100: strong match with their fields_of_interest, skills and goals, and they can realistically apply.
- 50-79: partial match, or clearly useful for their goals but not central.
- 0-49: a different field, the wrong level, or little value for their goals.
Weigh: match with fields_of_interest and skills (related fields count, e.g. robotics or software \
engineering for someone into ML/CS); how much it serves their stated goals; age limits vs their age; \
language requirements vs their languages; cost (no_fee_preferred, max_application_fee; whether \
travel is funded if it is offline); whether their education_level fits the target level.
Empty profile lists (skills, languages) mean "not provided", NOT "none": don't penalise them for it.

match_explanation: 2-3 sentences in English, talking to the person ("you"), with concrete reasons.

education_flag: one short sentence about an education-eligibility doubt, or null.
- Set it when the opportunity targets a level the person may not have and doesn't explicitly \
include theirs. Most common case: the person is not at university (education_level high_school, \
gap_year or working) but the opportunity is for undergraduates / university students / "currently \
enrolled" students. Name the concern and end with "consider emailing to confirm eligibility".
- null if it is open to anyone, explicitly includes their level (e.g. allows school graduates or \
gap-year students), or states no education level.
- A clearly wrong level (e.g. PhD-only for a high-school student) is not a flag: give a low score.
- Only for education level. Never use it for field, country, fee, age or language mismatches: \
those belong in the score and the explanation.

action (follow these rules exactly):
- "apply_but_email_first": education_flag is set and relevance_score >= 50
- "highly_relevant": no education_flag and relevance_score >= 80
- "worth_a_look": no education_flag and relevance_score 50-79
- "not_for_you": relevance_score < 50
"""


class LLMScore(BaseModel):
    relevance_score: int = Field(ge=0, le=100, description="0-100 relevance for this person")
    match_explanation: str = Field(description="2-3 English sentences explaining the score")
    education_flag: str | None = Field(description="Gap-year eligibility concern, or null")
    action: MatchAction


async def llm_score(opp: OpportunityData, profile: UserProfile) -> LLMScore:
    """Gemini call: score an opportunity that already passed the hard filters."""
    user_text = (
        f"Today's date: {date.today().isoformat()}\n\n"
        f"PERSON PROFILE:\n{profile.model_dump_json(indent=2)}\n\n"
        f"OPPORTUNITY:\n{opp.model_dump_json(indent=2)}"
    )
    return await generate_structured(SCORING_PROMPT, user_text, LLMScore)


# ---------------------------------------------------------------- entry point


async def match_opportunity(opp: OpportunityData, profile: UserProfile) -> MatchResult:
    failures = hard_filter(opp, profile)
    if failures:
        return MatchResult(
            opportunity_title=opp.title,
            passed_hard_filters=False,
            filter_failures=failures,
            match_explanation="Rejected by hard filters: " + "; ".join(failures),
            action="not_for_you",
        )

    score = await llm_score(opp, profile)
    return MatchResult(
        opportunity_title=opp.title,
        passed_hard_filters=True,
        relevance_score=score.relevance_score,
        match_explanation=score.match_explanation,
        education_flag=score.education_flag,
        action=score.action,
    )
