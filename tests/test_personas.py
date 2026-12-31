"""Does matching work for people who AREN'T gap-year ML students? (live: real Gemini calls)

Six made-up people (different ages, education levels, countries and mostly non-technical fields)
x ten realistic opportunities. Every pair has the expected outcome written down in advance:
  y = should be notified (fits, eligible or unclear)
  e = fits, but NOT eligible (age, education, experience): should not be notified
  n = not their field: should not be notified
  ? = genuinely debatable: shown, not counted
Reports notification precision/recall per person, eligibility verdicts on fitting posts, and every
disagreement with the model's reasons. The official-page check is off (the posts are made up).

Run: .venv/bin/python tests/test_personas.py          (~60 scoring calls, one per pair)
     .venv/bin/python tests/test_personas.py --batch  (~10: all six people per post in one call, like the monitor)
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]  # the bot's modules + scripts/ (tests import eval_run)
import asyncio
from datetime import date, timedelta
import sys
from collections import defaultdict

from matcher import match_many, match_opportunity, should_notify
from models import OpportunityData, UserProfile

THRESHOLD = 60

PEOPLE = {
    "HS16 biology": UserProfile(
        location="Uzbekistan", age=16, education_level="high school",
        fields_of_interest=["biology", "medicine", "chemistry"], skills=["lab experiments"],
        languages=["Uzbek", "English"], goals="Win olympiads and get into a medical university abroad."),
    "UG20 economics": UserProfile(
        location="Kazakhstan", age=20, education_level="undergraduate",
        fields_of_interest=["economics", "finance", "business"], skills=["Excel", "case analysis"],
        languages=["Kazakh", "Russian", "English"], goals="Exchange semester abroad and finance internships."),
    "MA24 int. relations": UserProfile(
        location="Uzbekistan", age=24, education_level="masters",
        fields_of_interest=["international relations", "law", "public policy"], skills=["research", "debate"],
        languages=["Uzbek", "Russian", "English"], goals="Policy fellowships, summer schools, diplomacy careers."),
    "WK28 English teacher": UserProfile(
        location="Uzbekistan", age=28, education_level="working",
        fields_of_interest=["education", "teaching English", "linguistics"], skills=["teaching", "curriculum design"],
        languages=["Uzbek", "Russian", "English"],
        goals="Bachelor's in English philology, 5 years teaching at a public school; wants teacher-development "
              "programs abroad and later a funded master's."),
    "PHD30 chemistry": UserProfile(
        location="Kyrgyzstan", age=30, education_level="phd",
        fields_of_interest=["chemistry", "materials science"], skills=["spectroscopy", "lab research"],
        languages=["Kyrgyz", "Russian", "English"], goals="Research fellowships and postdoc positions abroad."),
    "GAP19 design": UserProfile(
        location="Tajikistan", age=19, education_level="gap year",
        fields_of_interest=["graphic design", "art", "architecture"], skills=["Figma", "illustration"],
        languages=["Tajik", "Russian", "English"], goals="Build a portfolio and win design competitions before university."),
}


def opp(title, type_, fields, requirements, summary, education=(), fee=None, countries=("worldwide",)):
    # a future deadline: these posts test fit/eligibility; a post with no deadline isn't notified at all
    return OpportunityData(title=title, type=type_, deadline_raw="in 60 days",
                           deadline_parsed=date.today() + timedelta(days=60),
                           eligibility_requirements=requirements, eligible_countries=list(countries),
                           education_level=list(education), eligible_fields=fields, benefits=[], funding_details=None,
                           country="various", apply_url=None, application_fee=fee, summary=summary,
                           is_opportunity=True, original_language="en")


POSTS = {
    "A bio olympiad": opp("International Biology Olympiad Selection 2027", "competition", ["biology"],
                          "High-school students aged 14-18.", "National selection round for the International Biology Olympiad.",
                          ["high school"]),
    "B master's scholarship": opp("Global Leaders Master's Scholarship (UK)", "scholarship", ["any field"],
                                  "Bachelor's degree and at least 2 years of work experience; citizens of Central Asian countries.",
                                  "Fully funded one-year master's in any field at a UK university.", ["masters"],
                                  countries=("Uzbekistan", "Kazakhstan", "Kyrgyzstan", "Tajikistan")),
    "C econ exchange": opp("Economics & Business Exchange Semester in Germany", "program", ["economics", "business"],
                           "Currently enrolled undergraduate students of economics or business.",
                           "One funded exchange semester at a German university.", ["undergraduate"]),
    "D chem fellowship": opp("Marie Curie-style Postdoctoral Fellowship in Chemistry", "fellowship", ["chemistry", "materials science"],
                             "PhD holders or PhD candidates finishing within a year.",
                             "Two-year funded research fellowship in a European chemistry lab.", ["phd"]),
    "E teacher fellowship": opp("Teaching Excellence Fellowship (USA)", "fellowship", ["education", "English teaching"],
                                "Full-time secondary-school English teachers with 3+ years of experience.",
                                "Six-week funded professional development program for teachers at a US university."),
    "F case competition": opp("Central Asia Business Case Championship", "competition", ["business", "finance", "economics"],
                              "Teams of 3-4 university students.", "Solve real business cases; prizes up to $5,000.",
                              ["undergraduate", "masters"]),
    "G design contest": opp("Young Designers Poster Competition", "competition", ["graphic design", "art"],
                            "Anyone aged 18-30.", "Design a poster on climate action; winners exhibited in Berlin.", ["anyone"]),
    "H ML internship": opp("Machine Learning Research Internship", "internship", ["machine learning", "computer science"],
                           "CS students with Python and PyTorch experience.", "Paid 12-week ML research internship.",
                           ["undergraduate", "masters"]),
    "I diplomacy school": opp("Summer School on Diplomacy and International Law", "program",
                              ["international relations", "law", "political science"], "Ages 18-25.",
                              "Two-week funded summer school in Geneva on diplomacy and international law."),
    "J paid marketing course": opp("Online Digital Marketing Certificate", "program", ["marketing"], None,
                                   "Self-paced online course with a certificate.", ["anyone"], fee="$200"),
}

# Expected outcome per (person, post). Unlisted pairs are "n" (not their field).
EXPECTED = {
    "HS16 biology": {"A bio olympiad": "y", "B master's scholarship": "e", "D chem fellowship": "e"},
    "UG20 economics": {"C econ exchange": "y", "F case competition": "y", "B master's scholarship": "e",
                       "J paid marketing course": "?", "I diplomacy school": "?"},
    "MA24 int. relations": {"I diplomacy school": "y", "B master's scholarship": "?"},
    "WK28 English teacher": {"E teacher fellowship": "y", "B master's scholarship": "y"},
    "PHD30 chemistry": {"D chem fellowship": "y", "A bio olympiad": "?"},
    "GAP19 design": {"G design contest": "y"},
}


async def scored_pairs(batch: bool):
    """(person, post, match or exception). batch=True: all six people per post in ONE call
    (matcher.match_many, as the monitor does for a channel's subscribers); else one call per pair."""
    if batch:
        for post, opportunity in POSTS.items():
            try:
                matches = await match_many(opportunity, [(p, None, None) for p in PEOPLE.values()], web_check=False)
            except Exception as exc:
                matches = [exc] * len(PEOPLE)
            for person, match in zip(PEOPLE, matches):
                yield person, post, match
    else:
        for person, profile in PEOPLE.items():
            for post, opportunity in POSTS.items():
                try:
                    yield person, post, await match_opportunity(opportunity, profile, web_check=False)
                except Exception as exc:
                    yield person, post, exc


async def main() -> None:
    batch = "--batch" in sys.argv
    print("Mode:", "BATCH (one scoring call per post for all 6 people)" if batch else "one call per pair")
    rows, failed = [], []
    async for person, post, match in scored_pairs(batch):
        expected = EXPECTED[person].get(post, "n")
        if isinstance(match, Exception):  # Gemini down: report, don't count
            failed.append((person, post, f"{type(match).__name__}: {match}"))
            continue
        rows.append({"person": person, "post": post, "expected": expected, "match": match,
                     "notified": should_notify(match.model_dump(), THRESHOLD)})
        print(f"{person:<22} {post:<24} expected {expected}  -> notified={rows[-1]['notified']!s:<5} "
              f"fit={match.fit_score} eligibility={match.eligibility}")

    print("\n===== per person: notifications (y = should notify; n/e = shouldn't; ? not counted) =====")
    per = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "tn": 0})
    for r in rows:
        if r["expected"] == "?":
            continue
        want = r["expected"] == "y"
        key = ("tp" if r["notified"] else "fn") if want else ("fp" if r["notified"] else "tn")
        per[r["person"]][key] += 1
        per["ALL"][key] += 1
    for person, c in per.items():
        print(f"{person:<22} correct {c['tp'] + c['tn']}/{sum(c.values())}  missed {c['fn']}  wrongly sent {c['fp']}")

    fitting = [r for r in rows if r["expected"] in ("y", "e")]
    eligible_ok = sum((r["match"].eligibility == "not_eligible") == (r["expected"] == "e") for r in fitting)
    print(f"\nEligibility on posts that fit or were expected 'e': {eligible_ok}/{len(fitting)} correct "
          "(e must be not_eligible; y must be eligible or unclear)")

    print("\n===== disagreements =====")
    for r in rows:
        want = r["expected"] == "y"
        wrong = r["expected"] != "?" and (r["notified"] != want or
                                          (r["expected"] == "e" and r["match"].eligibility != "not_eligible"))
        if wrong:
            m = r["match"]
            print(f"- {r['person']} x {r['post']}: expected {r['expected']}, notified={r['notified']}, fit={m.fit_score}, "
                  f"eligibility={m.eligibility}\n    fit: {m.match_explanation}\n    eligibility: {m.eligibility_reason}"
                  + (f"\n    filters: {m.filter_failures}" if m.filter_failures else ""))
    if failed:
        print("\nNot scored (API errors):", failed)
    total = per["ALL"]
    print(f"\n{total['tp'] + total['tn']}/{sum(total.values())} counted pairs correct")


if __name__ == "__main__":
    asyncio.run(main())
