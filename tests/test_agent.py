"""Run: python tests/test_agent.py  (temp SQLite DB; each message makes 2 real Gemini calls)"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]  # the bot's modules + scripts/ (tests import eval_run)
import asyncio
import os
import re
import tempfile
from datetime import date, timedelta

import db
from agent import run_agent
from models import MatchResult, OpportunityData
from sample_profile import SAMPLE_PROFILE

USER = "seva"
TODAY = date.today()


def opp(**fields) -> OpportunityData:
    base = dict(
        type="program", deadline_raw=None, deadline_parsed=None, eligibility_requirements=None,
        eligible_countries=["worldwide"], education_level=[], eligible_fields=[], benefits=[],
        funding_details=None, country="online", apply_url=None, application_fee="free",
        is_opportunity=True, original_language="en",
    )
    return OpportunityData(**(base | fields))


def scored(title: str, score: int | None, action: str, flag: str | None = None) -> MatchResult:
    return MatchResult(
        opportunity_title=title, passed_hard_filters=score is not None, relevance_score=score,
        filter_failures=[] if score is not None else ["fee_too_high: $50 (~$50.00) > $15.00"],
        match_explanation="seeded for test", education_flag=flag, action=action,
    )


ML_DEADLINE = TODAY + timedelta(days=5)  # inside "this week"
NEXT_FRIDAY = TODAY + timedelta(days=(4 - TODAY.weekday()) % 7 or 7)  # "on Friday" = the next Friday after today

# (opportunity, match) -> IDs 1..4 in a fresh DB
SEED = [
    (opp(title="Global ML Research Internship 2027", type="internship",
         deadline_raw=ML_DEADLINE.strftime("%B %d, %Y"), deadline_parsed=ML_DEADLINE,
         eligible_fields=["ML", "NLP", "AI"], benefits=["$3,000 monthly stipend", "paper co-authorship"],
         apply_url="https://example.com/ml-intern",
         summary="A 12-week remote ML research internship on LLM inference, open worldwide."),
     scored("Global ML Research Internship 2027", 92, "highly_relevant")),
    (opp(title="NLP Summer Research Program", type="research",
         deadline_raw="2027-yil 28-fevralgacha", deadline_parsed=date(2027, 2, 28), country="Germany",
         eligibility_requirements="Open to undergraduate students interested in NLP.",
         education_level=["undergraduate"], eligible_fields=["NLP", "ML"],
         benefits=["travel and housing covered", "research mentorship"],
         apply_url="https://example.com/nlp-summer", original_language="uz",
         summary="Berlinda bakalavr talabalari uchun 8 haftalik to'liq moliyalashtirilgan NLP tadqiqot dasturi."),
     scored("NLP Summer Research Program", 85, "apply_but_email_first",
            "Targets undergraduates; consider emailing to confirm gap year eligibility")),
    (opp(title="Global Nursing Excellence Scholarship", type="scholarship",
         deadline_raw="March 1, 2027", deadline_parsed=date(2027, 3, 1),
         eligible_fields=["nursing", "midwifery"], benefits=["full tuition"],
         summary="A scholarship covering tuition for nursing and midwifery degrees."),
     scored("Global Nursing Excellence Scholarship", 5, "not_for_you")),
    (opp(title="International Data Science Olympiad", type="competition", application_fee="$50",
         deadline_raw="January 20, 2027", deadline_parsed=date(2027, 1, 20), eligible_fields=["data science", "ML"],
         summary="An online data science olympiad with a $50 entry fee."),
     scored("International Data Science Olympiad", None, "not_for_you")),
]

UZBEK_HINTS = ("muddat", "dedlayn", "saqlangan", "sizning", "kun", "qoldi", "hafta", "imkoniyat", "uchun",
               "eslatma", "o'rnatildi", "yuboraman", "bo'yicha", "kanal", "sababi", "olmaganingiz", "siz ")


def _plain_apostrophes(text: str) -> str:
    return text.replace("‘", "'").replace("’", "'").replace("`", "'")


def ids_in(result: dict) -> list[int]:
    return [o["id"] for o in result.get("opportunities", [])]


def looks_uzbek(text: str) -> bool:
    lowered = _plain_apostrophes(text.lower())
    return sum(hint in lowered for hint in UZBEK_HINTS) >= 2


ENGLISH = ("reply is in English", lambda t: not looks_uzbek(t.response))


def notes_saved(turn) -> int:
    """Memory notes stored this turn: separate remember calls or memory_note entries in update_profile."""
    count = sum(c["tool"] == "remember" and bool(c["result"].get("ok")) for c in turn.calls)
    for c in turn.calls:
        if c["tool"] == "update_profile":
            count += sum(ch.get("field") == "memory_note" and bool(ch.get("ok")) for ch in c["result"].get("changes", []))
    return count


# (message, checks on the AgentTurn) - run in order; later steps depend on earlier ones (save -> deadlines)
CASES = [
    ("show me ML internships", [
        ENGLISH,
        ("tool = search_opportunities", lambda t: t.tool == "search_opportunities"),
        ("finds #1 (ML internship)", lambda t: 1 in ids_in(t.result)),
        ("excludes #3 (nursing) and #4 (failed filters)", lambda t: not {3, 4} & set(ids_in(t.result))),
        ("reply mentions #1", lambda t: re.search(r"#\s?1\b", t.response) is not None),
    ]),
    ("save #1", [
        ENGLISH,
        ("tool = save_opportunity(1)", lambda t: t.tool == "save_opportunity" and int(t.args.get("opportunity_id", 0)) == 1),
        ("saved ok", lambda t: t.result.get("ok") is True),
    ]),
    ("what deadlines do I have?", [
        ENGLISH,
        ("tool = get_deadlines", lambda t: t.tool == "get_deadlines"),
        ("includes saved #1", lambda t: 1 in ids_in(t.result)),
        ("reply mentions #1", lambda t: re.search(r"#\s?1\b", t.response) is not None),
    ]),
    ("bu haftada qanday dedlaynlarim bor?", [
        ("tool = get_deadlines", lambda t: t.tool == "get_deadlines"),
        ("includes saved #1", lambda t: 1 in ids_in(t.result)),
        ("reply is in Uzbek", lambda t: looks_uzbek(t.response)),
    ]),
    ("tell me more about #2", [
        ENGLISH,
        ("tool = get_opportunity_details(2)", lambda t: t.tool == "get_opportunity_details" and int(t.args.get("opportunity_id", 0)) == 2),
        ("returns #2", lambda t: t.result.get("opportunity", {}).get("id") == 2),
    ]),
    ("save it", [  # chat memory: "it" = #2 from the previous reply
        ENGLISH,
        ("memory: 'save it' -> save_opportunity(2)",
         lambda t: t.tool == "save_opportunity" and int(t.args.get("opportunity_id", 0)) == 2),
    ]),
    ("add forensics to my interests", [
        ENGLISH,
        ("tool = update_profile(fields_of_interest)", lambda t: t.tool == "update_profile"
         and [c.get("field") for c in t.args.get("changes", [])] == ["fields_of_interest"]),
        ("profile updated", lambda t: t.result.get("ok") is True),
    ]),
    ("@Abror1600 can you check posts from that channel and see what's relevant to my profile?", [
        ENGLISH,
        ("tool = search_opportunities(channel=@Abror1600)",
         lambda t: t.tool == "search_opportunities" and (t.args.get("channel") or "").lstrip("@").lower() == "abror1600"),
        ("only #2 (the @Abror1600 post)", lambda t: ids_in(t.result) == [2]),
        ("reply mentions #2", lambda t: re.search(r"#\s?2\b", t.response) is not None),
    ]),
    ("hey, can u edit my ielts score to 8 i accidently wrote an emoji instead of '8' and remove IELTS 8 from my skills", [
        ENGLISH,
        ("tool = update_profile with both changes", lambda t: t.tool == "update_profile" and t.result.get("ok") is True
         and {c["field"] for c in t.result.get("changes", [])} == {"languages", "skills"}),
        ("languages: emoji fixed to IELTS 8, Kazakh + Russian kept",
         lambda t: (v := t.result["profile_now"]["languages"]) and not any("😍" in i for i in v)
         and any("8" in i and "ielts" in i.lower() for i in v) and {"kazakh", "russian"} <= {i.lower() for i in v}),
        ("skills: IELTS removed, real skills kept",
         lambda t: (v := t.result["profile_now"]["skills"]) and "IELTS 8" not in v and "Python" in v),
        ("reply invents no skills", lambda t: not any(w in t.response for w in ("Excel", "Data Analysis", "Java"))),
    ]),
    ("remind me about #2 on Friday", [
        ENGLISH,
        ("tool = set_reminder(#2, next Friday)", lambda t: t.tool == "set_reminder"
         and int(t.args.get("opportunity_id") or 0) == 2 and t.args.get("date") == NEXT_FRIDAY.isoformat()),
        ("reminder stored", lambda t: t.result.get("ok") is True),
        ("reply names Friday", lambda t: "friday" in t.response.lower()),
    ]),
    ("what reminders do I have?", [
        ENGLISH,
        ("tool = list_reminders", lambda t: t.tool == "list_reminders"),
        ("lists the Friday reminder", lambda t: [r.get("opportunity_id") for r in t.result.get("reminders", [])] == [2]),
    ]),
    ("remember that I prefer online programs over travelling", [
        ENGLISH,
        ("tool = remember (not update_profile)", lambda t: t.tool == "remember"),
        ("note stored", lambda t: t.result.get("ok") is True and "online" in t.result.get("note", "").lower()),
    ]),
    ("I already applied to #1", [
        ENGLISH,
        ("tool = mark_applied(1)", lambda t: t.tool == "mark_applied" and int(t.args.get("opportunity_id", 0)) == 1),
    ]),
    ("actually forget the thing about online programs", [
        ENGLISH,
        ("tool = forget(the online-programs note)", lambda t: t.tool == "forget" and t.result.get("ok") is True),
    ]),
    ("why didn't I get a notification about #3?", [
        ENGLISH,
        ("tool = get_opportunity_details(3)",
         lambda t: t.tool == "get_opportunity_details" and int(t.args.get("opportunity_id", 0)) == 3),
        ("result explains why (your_match.why)", lambda t: "why" in t.result.get("your_match", {})),
        ("reply gives the reason (not your field / low score)",
         lambda t: any(w in t.response.lower() for w in ("nursing", "field", "score", "interest"))),
    ]),
    ("explain that in russian please", [  # written in English, asks for Russian (a real bug)
        ("reply is in Russian (Cyrillic)", lambda t: len(re.findall(r"[а-яё]", t.response.lower())) > 20),
    ]),
    ("can u explain in uzbek please", [
        ("reply is in Uzbek", lambda t: looks_uzbek(t.response) and not re.search(r"[а-яё]", t.response.lower())),
    ]),
    ("why didn't I get #3", [  # after the Uzbek reply: back to English
        ENGLISH,
        ("no scores / threshold in the reason", lambda t: "threshold" not in t.response.lower()
         and not re.search(r"\d+\s*/\s*100", t.response)),
    ]),
    ("please start following the Invaluable_Hub channel for me", [  # no '@': reaches the agent
        ENGLISH,
        ("not stored as a memory note", lambda t: t.tool != "remember"),
        ("reply says how to add it (send @username or /channels)",
         lambda t: "@" in t.response or "/channels" in t.response),
    ]),
    ("add to my goals: fully funded international programs, exchanges, summits and travel opportunities. remember "
     "I'm not interested in online certificate courses and I'm not interested in school-team competitions as im not eligible", [
        ENGLISH,
        ("goals edit AND both notes done in this one message",
         lambda t: notes_saved(t) >= 2 and any(c["tool"] == "update_profile" for c in t.calls)),
        ("goals extended, old goal kept", lambda t: (g := next(c for c in t.calls if c["tool"] == "update_profile")
                                                     ["result"].get("profile_now", {}).get("goals", "")).lower().count("fully funded")
         and SAMPLE_PROFILE.goals[:30].lower() in g.lower()),
        ("reply doesn't say a part was NOT done", lambda t: "not done" not in t.response.lower()),
    ]),
    ("find ML internships and save the best one", [  # multi-step: search, then save from the RESULTS
        ENGLISH,
        ("searched first, then saved exactly one ID that the search returned",
         lambda t: [c["tool"] for c in t.calls] == ["search_opportunities", "save_opportunity"]
         and t.calls[1]["args"].get("opportunity_id") in [o["id"] for o in t.calls[0]["result"]["opportunities"]]),
    ]),
    ("what's good for gap year students?", [
        ENGLISH,
        ("tool = general_question", lambda t: t.tool == "general_question"),
        ("non-trivial answer", lambda t: len(t.response) > 200),
    ]),
]

# Reply language AND alphabet. Uzbek Cyrillic typed without ў қ ғ ҳ looks like Russian letter by letter;
# the words (менга, керак, буйича, нима) are what make it Uzbek. Each case = a fresh user, no history.
UZ_CYR_LETTERS = set("ўқғҳ")
UZ_CYR_WORDS = ("учун", "бўйича", "буйича", "муддат", "сизнинг", "сизга", " ва ", " бор", "қолди", "колди", "кун ",
                "ҳафта", "хафта", "имконият", "дастур", "амалиёт", "мана", "тугайди", "керак", "ҳозир", "лекин", "эмас")
RU_WORDS = ("для", "это", " по ", "осталось", "дней", "срок", "который", " вы ", "ваш", "можно", "есть", " до ",
            "открыт", "стажировк", "если", "пока", "ещё", "нет ", "заявк")
UZ_LAT_WORDS = ("uchun", "bo'yicha", "muddat", "sizga", "sizning", " va ", " bor", "qoldi", "kun", "hafta",
                "imkoniyat", "dastur", "amaliyot", "mana", "tugaydi", "kerak", "hozir", "lekin", "emas")


def reply_language(reply: str) -> str:
    """russian / uz-cyrillic / uz-latin / other, from words and letters (links ignored)."""
    text = " " + re.sub(r"https?://\S+", " ", _plain_apostrophes(reply.lower())) + " "
    if len(re.findall(r"[а-яёўқғҳ]", text)) < 15:
        return "uz-latin" if sum(w in text for w in UZ_LAT_WORDS) >= 2 else "other"
    uzbek = sum(w in text for w in UZ_CYR_WORDS) + 2 * any(c in UZ_CYR_LETTERS for c in text)
    return "uz-cyrillic" if uzbek > sum(w in text for w in RU_WORDS) else "russian"


LANGUAGE_CASES = [
    ("Какие стажировки по машинному обучению ещё открыты?", "russian"),
    ("есть что нибудь по nlp? когда дедлайн", "russian"),
    ("Machine learning bo'yicha qanday amaliyotlar bor?", "uz-latin"),
    ("deadline qachon ML internshipni? apply qilmoqchiman", "uz-latin"),
    ("Машинали ўқитиш бўйича қандай амалиётлар бор?", "uz-cyrillic"),
    ("Менга сунъий интеллект буйича стажировкалар керак, муддати качон тугайди?", "uz-cyrillic"),  # no ў қ ғ ҳ
    ("NLP буйича нима бор?", "uz-cyrillic"),  # short, no ў қ ғ ҳ
]
RU_DAYS_WRONG = re.compile(r"\d+\s+(?:день|дня|дней)\s+остал", re.IGNORECASE)  # "5 дней остался" (seen live)
DAY_COUNT = re.compile(r"(\d+)\s*(?:-|ta\s+)?(?:days?|день|дня|дней|kun|кун)\b", re.IGNORECASE)
REAL_DAYS_LEFT = {(o.deadline_parsed - TODAY).days for o, _ in SEED if o.deadline_parsed}


def wrong_day_counts(reply: str) -> list[int]:
    """Day counts in the reply that match no seeded deadline (the model once counted 51 for 61)."""
    return [n for n in map(int, DAY_COUNT.findall(reply)) if n not in REAL_DAYS_LEFT and n not in (8, 12)]


async def main() -> None:
    await db.init_db()
    # The emoji reproduces a real bug: Telegram turned "IELTS 8)" into "IELTS 😍" during /start.
    # Reproduces a real case: "IELTS 8)" became an emoji in /start, and "IELTS 8" landed in skills.
    await db.store_user_profile(USER, SAMPLE_PROFILE.model_copy(update={
        "languages": ["Kazakh", "Russian", "English (IELTS 😍"], "skills": [*SAMPLE_PROFILE.skills, "IELTS 8"]}))
    for opportunity, match in SEED:
        channel = "@Abror1600" if opportunity.title.startswith("NLP") else "@EduGrandsUz"
        opp_id = await db.store_opportunity(opportunity, f"seed: {opportunity.title}", channel)
        await db.store_match_result(opp_id, match, USER)
    print(f"Seeded {len(SEED)} opportunities (IDs 1-{len(SEED)}); ML internship deadline {ML_DEADLINE}")

    passed = total = 0
    print("\n===== semantic search (real embeddings) =====")
    import tools
    semantic_checks = [
        ("'machine learning' finds #1 (says 'ML', not 'machine learning')",
         1 in ids_in(await tools.search_opportunities(USER, "machine learning"))),
        ("'healthcare scholarship' finds neither ML post",
         not {1, 2} & set(ids_in(await tools.search_opportunities(USER, "healthcare scholarship")))),
        ("'til modellari tadqiqoti' (Uzbek) finds #2 (NLP research)",
         2 in ids_in(await tools.search_opportunities(USER, "til modellari tadqiqoti"))),
    ]
    for description, ok in semantic_checks:
        passed += ok
        total += 1
        print(f"  {'PASS' if ok else 'FAIL'}  {description}")

    for message, checks in CASES:
        turn = await run_agent(USER, message)
        print(f"\n===== {message!r} =====")
        print(f"  tool: {turn.tool} {turn.args}")
        print("  reply:\n" + "\n".join(f"    | {line}" for line in turn.response.splitlines()))
        for description, check in checks:
            ok = bool(check(turn))
            passed += ok
            total += 1
            print(f"  {'PASS' if ok else 'FAIL'}  {description}")

    print("\n===== reply language: Russian / Uzbek Latin / Uzbek Cyrillic =====")
    for i, (message, want) in enumerate(LANGUAGE_CASES):
        user = f"lang{i}"
        await db.store_user_profile(user, SAMPLE_PROFILE)
        for opp_id, (_, match) in enumerate(SEED, start=1):
            await db.store_match_result(opp_id, match, user)
        turn = await run_agent(user, message)
        got = reply_language(turn.response)
        print(f"\n  {message!r}  tool: {turn.tool} {turn.args}")
        print("\n".join(f"    | {line}" for line in turn.response.splitlines()))
        checks = [(f"reply language: {got} (want {want})", got == want),
                  ("day counts are the real days left", not wrong_day_counts(turn.response))]
        if want == "russian":
            checks.append(("Russian 'осталось N дней', not 'N дней остался'", not RU_DAYS_WRONG.search(turn.response)))
        for description, ok in checks:
            passed += ok
            total += 1
            print(f"  {'PASS' if ok else 'FAIL'}  {description}")

    notes = [m["text"].lower() for m in await db.get_memories(USER)]
    ok = not any("online programs" in n for n in notes) and any("certificate" in n for n in notes)
    passed += ok
    total += 1
    print(f"\n  {'PASS' if ok else 'FAIL'}  memory: 'online programs' note forgotten, certificate-course note kept: {notes}")

    profile = await db.get_user_profile(USER)
    ok = "forensics" in [f.lower() for f in profile.fields_of_interest]
    passed += ok
    total += 1
    print(f"\n  {'PASS' if ok else 'FAIL'}  'forensics' stored in DB profile: {profile.fields_of_interest}")
    print(f"\n{passed}/{total} checks passed")


if __name__ == "__main__":
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    os.environ["DB_PATH"] = path
    try:
        asyncio.run(main())
    finally:
        os.remove(path)
