"""Run: python tests/test_matching.py  (cases that pass the hard filters call the real Gemini API)"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]  # the bot's modules + scripts/ (tests import eval_run)
import asyncio
from datetime import date, timedelta

from matcher import hard_filter, match_opportunity, user_country
from models import MatchResult, OpportunityData
from sample_profile import SAMPLE_PROFILE


def make_opp(**overrides) -> OpportunityData:
    """A neutral, valid opportunity; each test case overrides only what it's about."""
    base = dict(
        title="Test Opportunity",
        type="program",
        deadline_raw="March 1, 2027",
        deadline_parsed=date(2027, 3, 1),
        eligibility_requirements=None,
        eligible_countries=[],
        education_level=[],
        eligible_fields=[],
        benefits=[],
        funding_details=None,
        country="online",
        apply_url="https://example.com/apply",
        application_fee="free",
        summary="A test opportunity.",
        is_opportunity=True,
        original_language="en",
    )
    return OpportunityData(**(base | overrides))


PERFECT_MATCH = make_opp(
    title="Global ML Research Internship 2027",
    type="internship",
    deadline_raw="February 15, 2027",
    deadline_parsed=date(2027, 2, 15),
    eligibility_requirements="Open to students and recent school graduates from any country, ages 18+. "
    "Strong Python and PyTorch skills; experience with LLMs or speech models is a plus.",
    eligible_countries=["worldwide"],
    education_level=["anyone"],
    eligible_fields=["ML", "NLP", "AI"],
    benefits=["$3,000 monthly stipend", "mentorship from ML researchers", "co-authorship on papers"],
    funding_details="Fully remote, stipend paid monthly",
    summary="A 12-week remote research internship on LLM inference and speech recognition, "
    "open worldwide with no application fee.",
)

DEADLINE_PASSED = make_opp(
    title="AI Summer School 2026",
    deadline_raw="January 15, 2026",
    deadline_parsed=date(2026, 1, 15),
    eligible_fields=["AI"],
)

EU_ONLY = make_opp(
    title="Erasmus Tech Fellowship",
    type="fellowship",
    eligibility_requirements="Only EU citizens may apply.",
    eligible_countries=["EU"],
    eligible_fields=["CS", "AI"],
)

AMBIGUOUS_EDUCATION = make_opp(
    title="NLP Summer Research Program",
    type="research",
    deadline_raw="2027-yil 28-fevralgacha",
    deadline_parsed=date(2027, 2, 28),
    eligibility_requirements="Open to undergraduate students interested in NLP. Basic Python required.",
    eligible_countries=["worldwide"],
    education_level=["undergraduate"],
    eligible_fields=["NLP", "ML", "CS"],
    benefits=["research mentorship", "certificate", "travel and housing covered"],
    country="Germany",
    summary="An 8-week in-person NLP research program in Berlin for undergraduates, fully funded.",
)

HIGH_FEE = make_opp(
    title="International Data Science Olympiad",
    type="competition",
    application_fee="$50",
    eligible_fields=["data science", "ML"],
)

IRRELEVANT_FIELD = make_opp(
    title="Global Nursing Excellence Scholarship",
    type="scholarship",
    eligibility_requirements="For students planning to study nursing or midwifery.",
    eligible_countries=["worldwide"],
    education_level=["undergraduate"],
    eligible_fields=["nursing", "midwifery", "healthcare"],
    benefits=["full tuition for a nursing degree"],
    summary="A scholarship covering tuition for nursing and midwifery degrees.",
)

# Great fit for the profile, but an explicit age range a 20-year-old is outside of.
AGE_EXCLUDED = make_opp(
    title="Young AI Researchers Fellowship", type="fellowship",
    eligibility_requirements="Open to students aged 14-18 only.",
    eligible_countries=["worldwide"], eligible_fields=["AI", "ML", "NLP"],
    benefits=["mentorship from ML researchers", "research project"], apply_url=None,
    summary="An online ML research fellowship for teenagers, fully free.",
)
# Great fit, but aimed at "high-school students": a gap-year person may or may not count.
HIGH_SCHOOL_ONLY = make_opp(
    title="AI Research Mentorship for High-School Students", type="research",
    eligibility_requirements="For high-school students passionate about AI.",
    education_level=["high school"], eligible_countries=["worldwide"], eligible_fields=["AI", "ML"],
    benefits=["1:1 mentorship", "paper publication"], apply_url=None,
    summary="Online AI research mentorship resulting in a research paper.",
)
# The real post the owner labelled (stored as #53): the eligibility is on the official page.
OXFORD = make_opp(
    title="The Oxford Essay Prize", type="competition", deadline_raw="in 60 days",
    deadline_parsed=date.today() + timedelta(days=60),  # a post with no deadline is now filtered (2026-12-29)
    # the age rule only on the official page (as a post often leaves it out): this case tests the page check;
    # a stated "Yosh toifasi: 14-18" is now a hard filter in code
    eligibility_requirements=None, eligible_countries=["worldwide"],
    eligible_fields=["essay writing", "interdisciplinary"], benefits=["£9,000+ prizes", "scholarships"],
    apply_url="https://edugrants.uz/scholarships/the-oxford-essay-prize-2027", original_language="uz",
    summary="The Oxford Essay Prize 14-18 yoshdagi o'quvchilarni esse yozishga chorlaydi. Onlayn, barcha davlatlar uchun ochiq.",
)
# A profile clearly about essays, so the fit is high and the official-page check runs.
ESSAY_PROFILE = SAMPLE_PROFILE.model_copy(update={"fields_of_interest": ["essay writing", "philosophy", "humanities"],
                                              "skills": ["academic writing"], "goals": "Win essay competitions."})

# (name, opportunity, checks: list of (description, predicate on MatchResult))
CASES = [
    ("1. perfect match", PERFECT_MATCH, [
        ("passes filters", lambda r: r.passed_hard_filters),
        ("score >= 80", lambda r: (r.relevance_score or 0) >= 80),
        ("action highly_relevant", lambda r: r.action == "highly_relevant"),
        ("eligibility eligible", lambda r: r.eligibility == "eligible"),
    ]),
    ("2. deadline passed", DEADLINE_PASSED, [
        ("rejected", lambda r: not r.passed_hard_filters),
        ("deadline_passed failure", lambda r: any(f.startswith("deadline_passed") for f in r.filter_failures)),
    ]),
    ("3. EU citizens only", EU_ONLY, [
        ("rejected", lambda r: not r.passed_hard_filters),
        ("country_excluded failure", lambda r: any(f.startswith("country_excluded") for f in r.filter_failures)),
    ]),
    ("4. ambiguous education", AMBIGUOUS_EDUCATION, [
        ("passes filters", lambda r: r.passed_hard_filters),
        ("education_flag set", lambda r: r.education_flag is not None),
        ("action apply_but_email_first", lambda r: r.action == "apply_but_email_first"),
        ("eligibility unclear (not 'not eligible')", lambda r: r.eligibility == "unclear"),
    ]),
    ("5. high fee ($50)", HIGH_FEE, [
        ("rejected", lambda r: not r.passed_hard_filters),
        ("fee_too_high failure", lambda r: any(f.startswith("fee_too_high") for f in r.filter_failures)),
    ]),
    ("6. irrelevant field (nursing)", IRRELEVANT_FIELD, [
        ("passes filters", lambda r: r.passed_hard_filters),
        ("score < 50", lambda r: r.relevance_score is not None and r.relevance_score < 50),
        ("action not_for_you", lambda r: r.action == "not_for_you"),
        ("low because of FIT (fit < 50)", lambda r: (r.fit_score or 0) < 50),
    ]),
    ("6b. great fit, outside the age range (14-18)", AGE_EXCLUDED, [
        # since 2027-01-01 the stated age range is checked in code (hard filter), before any Gemini call
        ("rejected in code by the age limit", lambda r: not r.passed_hard_filters
         and any(f.startswith("age_limit") for f in r.filter_failures)),
        ("no notification", lambda r: (r.relevance_score or 0) <= 20 and r.action == "not_for_you"),
    ]),
    ("6c. great fit, 'for high-school students' (gap year?)", HIGH_SCHOOL_ONLY, [
        ("fit stays high (>= 70)", lambda r: (r.fit_score or 0) >= 70),
        ("eligibility unclear, NOT not_eligible", lambda r: r.eligibility == "unclear"),
        ("still notified, with an email hint", lambda r: r.action == "apply_but_email_first"),
    ]),
]


def per_user_filter_checks() -> list[tuple[str, bool]]:
    """Offline (no API): hard filters use the user's own location and education level."""
    def fails(opp, **profile) -> list[str]:
        return [f.split(":")[0] for f in hard_filter(opp, SAMPLE_PROFILE.model_copy(update=profile))]

    kz_only = make_opp(eligible_countries=["Kazakhstan"])
    eu_only = make_opp(eligible_countries=["EU citizens"])
    enrolled_only = make_opp(eligibility_requirements="Applicants must submit a proof of enrollment.")
    return [
        ("location spellings: \"O'zbekiston\", 'Tashkent, Uzbekistan' -> uzbekistan",
         user_country("O'zbekiston") == user_country("Tashkent, Uzbekistan") == "uzbekistan"),
        ("Kazakhstan-only: rejected for Uzbekistan", fails(kz_only, location="Uzbekistan") == ["country_excluded"]),
        ("Kazakhstan-only: kept for a user in Kazakhstan", fails(kz_only, location="Kazakhstan") == []),
        ("EU-only: rejected for Uzbekistan, kept for Germany",
         fails(eu_only, location="Uzbekistan") == ["country_excluded"] and fails(eu_only, location="Germany") == []),
        ("a city the bot knows counts as its country ('Tashkent' -> Uzbekistan -> EU-only rejected)",
         fails(eu_only, location="Tashkent") == ["country_excluded"]),
        ("unknown location (a place it can't place) -> never country-rejected", fails(eu_only, location="Springfield") == []),
        ("proof of enrollment: rejected for gap year", fails(enrolled_only) == ["education_hard_reject"]),
        ("proof of enrollment: kept for an undergraduate",
         fails(enrolled_only, education_level="undergraduate") == []),
        ("'Gap year' spelling variant still recognised",
         fails(enrolled_only, education_level="Gap year") == ["education_hard_reject"]),
    ]


ROBOTICS_CAMP = make_opp(
    title="Robotics Summer Camp 2027", type="program", eligible_fields=["robotics", "mechanical engineering"],
    eligible_countries=["worldwide"], education_level=["anyone"],
    summary="A 3-week online camp building small robots with Arduino.",
)
ROBOTICS_DISMISSALS = [  # learning level 1: this person keeps dismissing robotics as "not my field"
    {"title": "FIRST Robotics Mentorship", "type": "program", "eligible_fields": ["robotics"],
     "application_fee": "free", "action": "dismissed", "reason": "field"},
    {"title": "Drone Building Workshop", "type": "competition", "eligible_fields": ["robotics", "hardware"],
     "application_fee": "free", "action": "dismissed", "reason": "field"},
]


async def main() -> None:
    passed = total = 0
    print("\n===== 0. per-user hard filters (offline) =====")
    for description, ok in per_user_filter_checks():
        passed += ok
        total += 1
        print(f"  {'PASS' if ok else 'FAIL'}  {description}")
    for name, opp, checks in CASES:  # sequential: gentler on the free-tier rate limit
        # web_check off: these cases test the post-based judgment (their links are placeholders)
        result: MatchResult = await match_opportunity(opp, SAMPLE_PROFILE, web_check=False)
        print(f"\n===== {name} =====")
        print(result.model_dump_json(indent=2))
        for description, check in checks:
            ok = check(result)
            passed += ok
            total += 1
            print(f"  {'PASS' if ok else 'FAIL'}  {description}")
    print("\n===== 6d. official page: real Oxford Essay Prize post (edugrants.uz -> organiser's page) =====")
    result = await match_opportunity(OXFORD, ESSAY_PROFILE)
    print(result.model_dump_json(indent=2))
    for description, ok in [
        ("fit >= 50 (essay profile)", (result.fit_score or 0) >= 50),
        ("official page read: not_eligible with a quote", result.eligibility == "not_eligible" and bool(result.eligibility_quote)),
        ("source is the organiser's page, not edugrants.uz", "edugrants" not in (result.eligibility_source or "edugrants")),
    ]:
        passed += ok
        total += 1
        print(f"  {'PASS' if ok else 'FAIL'}  {description}")

    print("\n===== 7. learning from feedback (same post, with vs without) =====")
    plain = await match_opportunity(ROBOTICS_CAMP, SAMPLE_PROFILE, web_check=False)
    with_feedback = await match_opportunity(ROBOTICS_CAMP, SAMPLE_PROFILE, ROBOTICS_DISMISSALS, web_check=False)
    print(f"  score without feedback: {plain.relevance_score}, after 2 'not my field' robotics dismissals: "
          f"{with_feedback.relevance_score}\n  explanation: {with_feedback.match_explanation}")
    ok = (with_feedback.fit_score or 0) < (plain.fit_score or 0)
    passed += ok
    total += 1
    print(f"  {'PASS' if ok else 'FAIL'}  dismissals of similar posts lower the score")
    print(f"\n{passed}/{total} checks passed")


if __name__ == "__main__":
    asyncio.run(main())
