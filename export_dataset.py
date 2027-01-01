"""Labelled dataset of real notifications, for accuracy work (error analysis, feature checks, offline
re-scoring). Run ON THE SERVER by the owner; it only reads the database and prints what you ask for,
so you decide what leaves the server. Users are numbered by join date (the dashboard's numbers); no
names, Telegram ids or chat text.

    .venv/bin/python export_dataset.py summary            # counts only: which features separate saves from dismissals
    .venv/bin/python export_dataset.py errors             # the cases the bot got wrong (profile fields + post + verdict)
    .venv/bin/python export_dataset.py errors --limit 15
    .venv/bin/python export_dataset.py csv dataset.csv    # everything, to a file that stays on the server
    .venv/bin/python export_dataset.py patterns           # 'not eligible' cases WITHOUT any user data: the post's
                                                          # public rules + yes/no checks computed here (safe to share)
    .venv/bin/python export_dataset.py patterns --label wrong_field

One row per notification. label (from what the user did):
    good               saved or applied
    wrong_field        dismissed: "Not my field"
    wrong_eligibility  dismissed: "Not eligible"
    too_expensive      dismissed: "Too expensive"
    already_seen       dismissed: "Seen it already"
    dismissed          dismissed, no reason given
    no_reaction        nothing tapped (or only Details): unknown, maybe read and ignored
"""
import argparse
import asyncio
import csv
import json
import re
import sys
from datetime import date

import config  # noqa: F401  -- loads .env (DB_PATH)
import analytics

REASON_LABELS = {"field": "wrong_field", "eligibility": "wrong_eligibility", "cost": "too_expensive",
                 "known": "already_seen"}
TRIM = 160


def _list(value) -> list:
    if isinstance(value, list):
        return value
    try:
        return json.loads(value or "[]")
    except (TypeError, ValueError):
        return []


def _trim(text, n: int = TRIM) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[: n - 1] + "…"


def english_level(languages: list[str]) -> str:
    for lang in languages:
        if lang.lower().startswith("english"):
            low = lang.lower()
            for level in ("none", "basic", "good", "fluent"):
                if level in low:
                    return level
            return "given (old format)"
    return "not given"


async def build_dataset(days: int = 90, private: bool = False) -> list[dict]:
    """private=True adds "_profile" (the user's profile dict) and "_raw" (the post text) to each row, for
    the `patterns` checks that run here; they are never printed, exported or sent to the dashboard."""
    rows = await analytics.notification_outcomes(days)
    profiles = {r["user_id"]: r for r in await analytics._rows(
        "SELECT user_id, profile_data FROM user_profiles ORDER BY created_at")}
    number = {uid: i for i, uid in enumerate(profiles, 1)}
    for r in rows:  # notified but no profile (e.g. an old test account): numbered after everyone else
        number.setdefault(str(r["user_id"]), len(number) + 1)
    opps = {r["id"]: r for r in await analytics._rows(
        "SELECT id, title, eligible_fields, education_level, eligibility_requirements, country, deadline_parsed, "
        "eligible_countries, raw_text FROM opportunities")}
    matches = {(str(r["user_id"]), r["opportunity_id"]): r for r in await analytics._rows(
        "SELECT user_id, opportunity_id, eligibility_reason, match_explanation, eligibility_source "
        "FROM match_results ORDER BY id")}  # (latest wins)
    reasons = {(str(r["user_id"]), r["opportunity_id"]): r["notes"] for r in await analytics._rows(
        "SELECT user_id, opportunity_id, notes FROM user_actions WHERE action = 'dismissed' ORDER BY id")}
    out = []
    for r in rows:
        uid, oid = str(r["user_id"]), r["opportunity_id"]
        profile = json.loads(profiles.get(uid, {}).get("profile_data") or "{}") if uid in profiles else {}
        opp, match = opps.get(oid, {}), matches.get((uid, oid), {})
        if r["outcome"] in ("saved", "applied"):
            label = "good"
        elif r["outcome"] == "dismissed":
            note = reasons.get((uid, oid)) or ""
            label = REASON_LABELS.get(note.split(":", 1)[1], "dismissed") if note.startswith("reason:") else "dismissed"
        else:
            label = "no_reaction"
        deadline = opp.get("deadline_parsed")
        try:
            days_left = (date.fromisoformat(str(deadline)[:10]) - date.fromisoformat(r["day"])).days if deadline else None
        except ValueError:
            days_left = None
        out.append({
            "user": number[uid], "notified_on": r["day"], "label": label, "outcome": r["outcome"],
            "education": profile.get("education_level"), "age": profile.get("age"), "country": profile.get("location"),
            "fields": ", ".join(profile.get("fields_of_interest") or []),
            "english": english_level(profile.get("languages") or []),
            "opportunity": oid, "title": opp.get("title"), "type": r["type"], "channel": r["channel"],
            "post_fields": ", ".join(_list(opp.get("eligible_fields"))),
            "post_education": ", ".join(_list(opp.get("education_level"))),
            "requirements": _trim(opp.get("eligibility_requirements")), "post_country": opp.get("country"),
            "funding": r["funding"], "days_left_when_sent": days_left, "source": "bandit" if r["explore"] else r["source"],
            "fit_score": r["score"], "score_band": r["band"], "eligibility": r["eligibility"],
            "eligibility_reason": _trim(match.get("eligibility_reason")),
            "eligibility_from_page": bool(match.get("eligibility_source")),
            "why_fit": _trim(match.get("match_explanation")),
        })
        if private:
            out[-1] |= {"_profile": profile, "_raw": opp.get("raw_text") or "",
                        "_countries": _list(opp.get("eligible_countries")),
                        "_levels": _list(opp.get("education_level")),
                        "_requirements": " ".join(str(opp.get("eligibility_requirements") or "").split())}
    return out


def _days_bucket(d) -> str:
    if d is None:
        return "no date"
    return "≤7 days" if d <= 7 else "8-30 days" if d <= 30 else "31-90 days" if d <= 90 else ">90 days"


FEATURES = {
    "fit score band": lambda r: r["score_band"], "eligibility verdict": lambda r: r["eligibility"],
    "eligibility read from the official page": lambda r: r["eligibility_from_page"],
    "funding": lambda r: r["funding"], "kind of post": lambda r: r["type"], "source": lambda r: r["source"],
    "user's education": lambda r: r["education"], "user's English": lambda r: r["english"],
    "deadline when sent": lambda r: _days_bucket(r["days_left_when_sent"]),
}
LABELS = ("good", "wrong_field", "wrong_eligibility", "too_expensive", "already_seen", "dismissed", "no_reaction")


def print_summary(data: list[dict]) -> None:
    reacted = [r for r in data if r["label"] != "no_reaction"]
    print(f"{len(data)} notifications · {len(reacted)} with a reaction · "
          f"{sum(r['label'] == 'good' for r in data)} saved/applied\n")
    print("Labels:", ", ".join(f"{l} {sum(r['label'] == l for r in data)}" for l in LABELS), "\n")
    for name, key in FEATURES.items():
        print(f"== {name}  (good % = saved among those with a reaction)")
        groups: dict = {}
        for r in data:
            groups.setdefault(str(key(r)), []).append(r)
        for value, rs in sorted(groups.items(), key=lambda kv: -len(kv[1])):
            react = [r for r in rs if r["label"] != "no_reaction"]
            good = sum(r["label"] == "good" for r in rs)
            counts = " ".join(f"{l}:{n}" for l in LABELS[1:-1] if (n := sum(r["label"] == l for r in rs)))
            share = f"{good / len(react):.0%}" if react else "-"
            print(f"  {value[:28]:28} n={len(rs):3}  reacted={len(react):3}  good={good:3} ({share:>4})  {counts}")
        print()


def print_errors(data: list[dict], limit: int) -> None:
    """The cases to learn from: confident but rejected, and judged eligible but 'not eligible'."""
    groups = [
        ("Scored high (70+) but dismissed as 'not my field'",
         [r for r in data if r["label"] == "wrong_field" and (r["fit_score"] or 0) >= 70]),
        ("Dismissed as 'not eligible' (the bot's verdict shown)", [r for r in data if r["label"] == "wrong_eligibility"]),
        ("Saved or applied (what good looks like)", [r for r in data if r["label"] == "good"]),
    ]
    for title, rs in groups:
        print(f"== {title}: {len(rs)}")
        for r in sorted(rs, key=lambda r: -(r["fit_score"] or 0))[:limit]:
            print(f"- user {r['user']} ({r['education']}, {r['age']}, {r['country']}; fields: {r['fields']}; "
                  f"English {r['english']})\n  #{r['opportunity']} \"{_trim(r['title'], 90)}\" [{r['type']}, {r['funding']}] "
                  f"post fields: {r['post_fields'] or '-'}; for: {r['post_education'] or '-'}\n"
                  f"  rules: {r['requirements'] or '-'}\n"
                  f"  bot: fit {r['fit_score']}, {r['eligibility']} ({r['eligibility_reason'] or '-'})\n"
                  f"  bot's fit reason: {r['why_fit'] or '-'}")
        print()


ERROR_GROUPS = (
    ("high_fit_wrong_field", "Scored high (70+) but dismissed as \"not my field\"",
     lambda r: r["label"] == "wrong_field" and (r["fit_score"] or 0) >= 70),
    ("wrong_field", "All \"not my field\" dismissals", lambda r: r["label"] == "wrong_field"),
    ("wrong_eligibility", "Dismissed as \"not eligible\"", lambda r: r["label"] == "wrong_eligibility"),
    ("too_expensive", "Dismissed as \"too expensive\"", lambda r: r["label"] == "too_expensive"),
    ("already_seen", "Dismissed as \"seen it already\"", lambda r: r["label"] == "already_seen"),
    ("dismissed", "Dismissed, no reason given", lambda r: r["label"] == "dismissed"),
    ("good", "Saved or applied (what good looks like)", lambda r: r["label"] == "good"),
)


async def accuracy_data(days: int = 90) -> dict:
    """The dashboard's Accuracy page (dashboard.py /api/accuracy): the summary tables + the cases."""
    data = await build_dataset(days)
    features = []
    for name, key in FEATURES.items():
        groups: dict = {}
        for r in data:
            groups.setdefault(str(key(r)), []).append(r)
        rows = []
        for value, rs in sorted(groups.items(), key=lambda kv: -len(kv[1])):
            react = [r for r in rs if r["label"] != "no_reaction"]
            good = sum(r["label"] == "good" for r in rs)
            rows.append({"value": value, "n": len(rs), "reacted": len(react), "good": good,
                         "good_share": round(good / len(react), 3) if react else None,
                         "labels": {l: sum(r["label"] == l for r in rs) for l in LABELS}})
        features.append({"name": name, "rows": rows})
    return {
        "days": days, "total": len(data), "labels": {l: sum(r["label"] == l for r in data) for l in LABELS},
        "features": features,
        "groups": [{"key": key, "title": title,
                    "cases": sorted((r for r in data if test(r)), key=lambda r: -(r["fit_score"] or 0))}
                   for key, title, test in ERROR_GROUPS],
    }


# ---------------------------------------------------------------- patterns: rules vs the user, checked here
# Prints NO user data (no age, country, fields, user number, nor the bot's written reason, which can
# quote the person): only the post's public rules and yes/no answers computed on the server.

_AGE_UNIT = r"(?:years?|yrs?|y\.?o\.?|yosh\w*|лет|год\w*)"
_AGE_RANGE = (re.compile(r"(?<!\d)(\d{1,2})\s*(?:-|–|—|to|dan|до)\s*(\d{1,2})\s*" + _AGE_UNIT, re.I),
              re.compile(r"\bage[sd]?\s*(?:between\s*)?(\d{1,2})\s*(?:-|–|—|to|and)\s*(\d{1,2})", re.I),
              re.compile(r"от\s*(\d{1,2})\s*до\s*(\d{1,2})\s*лет", re.I))
_AGE_MAX = ((re.compile(r"\b(?:under|below|younger than)\s*(?:the age of\s*)?(\d{1,2})", re.I), -1),
            (re.compile(r"\b(?:up to|not older than|no older than|maximum age(?: of)?|max\.? age)\s*(\d{1,2})", re.I), 0),
            (re.compile(r"(\d{1,2})\s*yosh(?:gacha| ?dan kichik)", re.I), 0),
            (re.compile(r"до\s*(\d{1,2})\s*лет", re.I), 0))
_AGE_MIN = ((re.compile(r"(?<![\d.])(\d{1,2})\s*\+(?!\d)"), 0),
            (re.compile(r"\b(?:over|older than)\s*(\d{1,2})", re.I), 1),
            (re.compile(r"\b(?:at least|minimum age(?: of)?|min\.? age)\s*(\d{1,2})", re.I), 0),
            (re.compile(r"(\d{1,2})\s*yosh(?:dan| ?dan katta)", re.I), 0),
            (re.compile(r"(?:от|старше)\s*(\d{1,2})\s*лет", re.I), 0))
_GRADES = re.compile(r"\bgrades?\s*\d|\d{1,2}\s*(?:-|–)\s*\d{1,2}\s*(?:th\s*)?(?:grade|sinf|класс)|\bhigh school students?\b"
                     r"|maktab o['‘’`]?quvchi|школьник|старшеклассник", re.I)
_ENROLLED = re.compile(r"currently enrolled|current(?:ly)? (?:a )?(?:university |undergraduate |graduate )?students?"
                       r"|enrolled (?:in|at)|full[- ]time students?|talaba|студент", re.I)
_NATIONALITY = re.compile(r"citizens?(?:hip)?\b|nationals?\b|nationality|residents?\b|passport|fuqaro|гражданств|гражданин|резидент", re.I)
_LANGUAGE = re.compile(r"ielts|toefl|duolingo|cefr|\b[bc][12]\b|english proficiency|fluent in|proficiency in|language certificate"
                       r"|til sertifikat|знание (?:английского|языка)", re.I)
_USER_LEVEL_TO_POST = {"high_school": "high school", "gap_year": "gap-year", "undergraduate": "undergraduate",
                       "masters": "masters", "phd": "phd"}


def age_limits(text: str) -> tuple[int | None, int | None]:
    """(min, max) age stated in the text, or None where not stated. Only 10-40 count (not years or scores)."""
    ok = lambda n: 10 <= n <= 40
    for rx in _AGE_RANGE:
        if (m := rx.search(text)) and ok(int(m[1])) and ok(int(m[2])) and int(m[1]) <= int(m[2]):
            return int(m[1]), int(m[2])
    low = next((int(m[1]) + d for rx, d in _AGE_MIN if (m := rx.search(text)) and ok(int(m[1]))), None)
    high = next((int(m[1]) + d for rx, d in _AGE_MAX if (m := rx.search(text)) and ok(int(m[1]))), None)
    return low, high


def rule_checks(r: dict) -> dict:
    """The post's rules vs this user's profile -> short yes/no answers (no profile values in them)."""
    from matcher import NO_DEGREE_LEVELS, _entry_includes, education_key, requires_degree, user_country
    from models import OpportunityData
    profile, req = r["_profile"], r["_requirements"]
    text = f"{req}\n{r['_raw']}"
    out = {}
    low, high = age_limits(req) if any(age_limits(req)) else age_limits(r["_raw"])
    try:
        age = int(profile.get("age"))
    except (TypeError, ValueError):
        age = None
    if low is None and high is None:
        out["age limit"] = "none found"
    else:
        span = f"{low if low is not None else '…'}-{high if high is not None else '…'}"
        inside = None if age is None else (low is None or age >= low) and (high is None or age <= high)
        out["age limit"] = f"{span} · user inside: " + ("unknown" if inside is None else "yes" if inside else "NO")
    level = education_key(profile.get("education_level") or "")
    levels = [l for l in r["_levels"] if l != "anyone"]
    if levels:
        mine = _USER_LEVEL_TO_POST.get(level)
        out["education levels"] = f"{', '.join(levels)} · user's level listed: " + (
            "yes" if mine in levels else "NO" if level else "unknown")
    else:
        out["education levels"] = "not limited"
    if _GRADES.search(text):
        out["school grades/pupils only"] = "yes · user at school: " + ("yes" if level in ("middle_school", "high_school") else "NO")
    if _ENROLLED.search(req):
        out["needs current university enrolment"] = "yes · user enrolled: " + (
            "yes" if level in ("undergraduate", "masters", "phd") else "NO")
    try:
        degree = requires_degree(OpportunityData.model_construct(education_level=r["_levels"], eligibility_requirements=req))
    except Exception:
        degree = False
    if degree:
        out["needs a completed degree / master's-PhD level"] = "yes · user can have one: " + (
            "NO" if level in NO_DEGREE_LEVELS else "maybe")
    country = user_country(profile.get("location") or "")
    entries = [c for c in r["_countries"] if str(c).strip()]
    if entries:
        verdicts = [_entry_includes(str(e), country) for e in entries] if country else []
        allowed = "unknown" if not country or all(v is None for v in verdicts) else "yes" if any(verdicts) else "NO"
        out["countries listed"] = f"{', '.join(map(str, entries))[:80]} · user's country allowed: {allowed}"
    if _NATIONALITY.search(req):
        out["citizenship/residency rule in text"] = "yes (read it)"
    if _LANGUAGE.search(req):
        english = english_level(profile.get("languages") or [])
        out["language test/level in text"] = f"yes · user's English good or fluent: " + (
            "yes" if english in ("good", "fluent") else "NO" if english in ("none", "basic") else "not given")
    return out


def print_patterns(data: list[dict], label: str) -> None:
    cases = [r for r in data if r["label"] == label]
    print(f"== {len(cases)} notifications labelled {label!r}. No user data below: only each post's public rules and "
          "yes/no checks computed on this server.\n")
    tally: dict[str, int] = {}
    for i, r in enumerate(sorted(cases, key=lambda r: r["opportunity"]), 1):
        checks = rule_checks(r)
        print(f"{i}. #{r['opportunity']} \"{_trim(r['title'], 90)}\" [{r['type']}, {r['channel']}]")
        print(f"   rules: {_trim(r['_requirements'], 300) or '-'}")
        for k, v in checks.items():
            print(f"   - {k}: {v}")
            if "NO" in v.split("·")[-1]:
                tally[k] = tally.get(k, 0) + 1
        print(f"   bot: fit {r['fit_score']}, said {r['eligibility']}"
              f"{' (read the official page)' if r['eligibility_from_page'] else ' (post only)'}\n")
    print("== rules the user clearly fails (a NO above), by kind:")
    for k, n in sorted(tally.items(), key=lambda kv: -kv[1]):
        print(f"   {k}: {n}")
    if not tally:
        print("   none found in code: the problem is a rule the checks can't read (read the 'rules' lines)")
    dups = len(cases) - len({r["opportunity"] for r in cases})
    if dups:
        print(f"   ({dups} of these are the same post dismissed by more than one person)")


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("summary", "errors", "csv", "patterns"))
    parser.add_argument("path", nargs="?", help="csv: output file")
    parser.add_argument("--days", type=int, default=90)
    parser.add_argument("--limit", type=int, default=10, help="errors: cases per group")
    parser.add_argument("--label", default="wrong_eligibility", choices=LABELS, help="patterns: which cases")
    args = parser.parse_args()
    data = await build_dataset(args.days, private=args.mode == "patterns")
    if args.mode == "patterns":
        print_patterns(data, args.label)
    elif args.mode == "summary":
        print_summary(data)
    elif args.mode == "errors":
        print_errors(data, args.limit)
    else:
        if not args.path:
            sys.exit("csv needs an output file, e.g. export_dataset.py csv dataset.csv")
        with open(args.path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]) if data else ["user"])
            writer.writeheader()
            writer.writerows(data)
        print(f"{len(data)} rows -> {args.path} (keep it on the server; *.csv is not committed)")


if __name__ == "__main__":
    asyncio.run(main())
