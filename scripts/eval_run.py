"""Measure how well scoring agrees with your labels (from eval_label.py).

Run:  .venv/bin/python scripts/eval_run.py                  (current prompts + profile + feedback examples)
      .venv/bin/python scripts/eval_run.py --no-feedback    (same, without learning level 1: to compare)
      .venv/bin/python scripts/eval_run.py --reextract      (also re-run extraction from the raw post text)
      .venv/bin/python scripts/eval_run.py --no-web         (eligibility from the post only, no official-page check)

"Would notify" uses the live rule (matcher.should_notify). Each labelled post is re-scored with Gemini (one call per post that passes the hard filters; two with
--reextract; plus one official-page read for posts that fit but aren't clearly eligible, cached).
The only database writes are to that eligibility cache (eligibility_checks). Results are
saved to eval_results/<time>.json and compared with the previous run.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # the bot's modules live in the repo root
import argparse
import asyncio
import json
from datetime import datetime
from pathlib import Path

import config  # noqa: F401  -- loads .env
import db
from eval_label import load_labels
from extract import extract_opportunity
from matcher import FIT_MIN, match_opportunity, should_notify
from models import OpportunityData

RESULTS_DIR = Path(__file__).resolve().parent.parent / "eval_results"
DELAY = 0.5  # seconds between posts (free tier)


WANTED = {"y", "u"}             # labels you'd want a notification for
RELEVANT = {"y", "e", "u"}      # labels meaning "my field"
EXPECTED_ELIGIBILITY = {"y": "eligible", "e": "not_eligible", "u": "unclear"}


def compute_metrics(items: list[dict]) -> dict:
    """items: {label: y|n|e|u|x, notify, is_opportunity, fit, eligibility}. Wanted = y or u.
    Precision = of the posts it would notify, how many you wanted; recall = of the posts you wanted,
    how many it would notify. Fit and eligibility are also checked on their own, so a miss can be
    traced to "judged it off-topic" vs "judged you ineligible"."""
    tp = sum(i["label"] in WANTED and i["notify"] for i in items)
    fp = sum(i["label"] not in WANTED and i["notify"] for i in items)
    fn = sum(i["label"] in WANTED and not i["notify"] for i in items)
    tn = len(items) - tp - fp - fn
    detect_ok = sum((i["label"] == "x") == (not i["is_opportunity"]) for i in items)

    def ratio(a: int, b: int) -> float | None:
        return round(a / b, 3) if b else None

    judged = [i for i in items if i.get("fit") is not None]  # passed the hard filters
    fit_ok = sum((i["label"] in RELEVANT) == (i["fit"] >= FIT_MIN) for i in judged)
    elig = [i for i in judged if i["label"] in EXPECTED_ELIGIBILITY]
    elig_ok = sum(i["eligibility"] == EXPECTED_ELIGIBILITY[i["label"]] for i in elig)
    wrongly_excluded = sum(i["label"] in WANTED and i["eligibility"] == "not_eligible" for i in elig)
    return {
        "posts": len(items), "true_pos": tp, "false_pos": fp, "false_neg": fn, "true_neg": tn,
        "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn), "accuracy": ratio(tp + tn, len(items)),
        "opportunity_detection_accuracy": ratio(detect_ok, len(items)),
        "fit_accuracy": ratio(fit_ok, len(judged)),
        "eligibility_accuracy": ratio(elig_ok, len(elig)),
        "wrongly_excluded_as_ineligible": wrongly_excluded,
    }


async def score_post(opp_id: int, label: str, user_id: str, profile, threshold: int,
                     use_feedback: bool, reextract: bool, web_check: bool = True) -> dict:
    row = await db.get_opportunity_by_id(opp_id)
    if row is None:
        return {"id": opp_id, "label": label, "error": "post no longer in the database"}
    if reextract:
        opp = (await extract_opportunity(row["raw_text"])).model_copy(update={"source_channel": row["source_channel"]})
    else:
        opp = OpportunityData.model_validate({k: row[k] for k in OpportunityData.model_fields if k in row})
    feedback = await db.get_feedback_examples(user_id, exclude_opportunity_id=opp_id) if use_feedback else None
    notes = [m["text"] for m in await db.get_memories(user_id, 30)]
    match = await match_opportunity(opp, profile, feedback, notes, raw_text=row["raw_text"], opportunity_id=opp_id,
                                    web_check=web_check)
    score = match.relevance_score
    return {"id": opp_id, "title": opp.title, "label": label, "is_opportunity": opp.is_opportunity,
            "channel": (row["source_channel"] or "(unknown)").lower(),
            "score": score, "notify": should_notify(match.model_dump(), threshold),
            "fit": match.fit_score, "eligibility": match.eligibility, "eligibility_reason": match.eligibility_reason,
            "eligibility_source": match.eligibility_source,
            "filter_failures": match.filter_failures, "explanation": match.match_explanation}


def metrics_by_channel(items: list[dict]) -> dict[str, dict]:
    """compute_metrics per source channel, so a weak area points at where its posts come from."""
    channels: dict[str, list[dict]] = {}
    for item in items:
        channels.setdefault(item.get("channel", "(unknown)"), []).append(item)
    return {channel: compute_metrics(group) for channel, group in sorted(channels.items())}


def _fmt(value) -> str:
    return "  -  " if value is None else f"{value:.2f}"


def report_channels(by_channel: dict[str, dict]) -> None:
    if len(by_channel) < 2:
        return
    print("\nBy channel (- = no posts of that kind):")
    print(f"  {'channel':24} {'posts':>5} {'precision':>9} {'recall':>6} {'fit acc':>7} {'elig acc':>8} {'wrongly excl':>12}")
    for channel, m in by_channel.items():
        print(f"  {channel[:24]:24} {m['posts']:>5} {_fmt(m['precision']):>9} {_fmt(m['recall']):>6} "
              f"{_fmt(m['fit_accuracy']):>7} {_fmt(m['eligibility_accuracy']):>8} {m['wrongly_excluded_as_ineligible']:>12}")


def report(run: dict, previous: dict | None) -> None:
    m = run["metrics"]
    print(f"\n{m['posts']} posts | threshold {run['threshold']} | feedback examples: {run['use_feedback']}"
          f" | re-extracted: {run['reextract']}")
    print(f"  would notify & you wanted it:     {m['true_pos']}")
    print(f"  would notify, you didn't want it: {m['false_pos']}")
    print(f"  missed (you wanted it):           {m['false_neg']}")
    print(f"  correctly stayed quiet:           {m['true_neg']}")
    print(f"  wrongly judged NOT eligible:      {m['wrongly_excluded_as_ineligible']}")
    for key in ("precision", "recall", "accuracy", "opportunity_detection_accuracy", "fit_accuracy",
                "eligibility_accuracy"):
        line = f"  {key:32} {m[key]}"
        if previous and m[key] is not None and previous["metrics"].get(key) is not None:
            line += f"   (previous run: {previous['metrics'][key]}, {m[key] - previous['metrics'][key]:+.3f})"
        print(line)
    wrong = [i for i in run["items"] if "error" not in i and (i["label"] in WANTED) != i["notify"]]
    if wrong:
        print("\nDisagreements:")
        for i in wrong:
            kind = "MISSED" if i["label"] in WANTED else "UNWANTED"
            print(f"  {kind:8} #{i['id']} score={i['score']} (you: {i['label']})  {i['title'][:60]}")
            if i["filter_failures"]:
                print(f"           hard filter: {'; '.join(i['filter_failures'])[:160]}")
            else:
                print(f"           fit {i['fit']}: {i['explanation'][:140]}")
                print(f"           {i['eligibility']}: {(i['eligibility_reason'] or '')[:140]}"
                      + (f" [{i['eligibility_source']}]" if i.get("eligibility_source") else ""))


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--threshold", type=int, default=int(__import__("os").environ.get("NOTIFICATION_THRESHOLD", 60)))
    parser.add_argument("--no-feedback", action="store_true", help="score without recent saves/dismissals")
    parser.add_argument("--reextract", action="store_true", help="re-run extraction from raw post text first")
    parser.add_argument("--no-web", action="store_true", help="don't read official pages for eligibility")
    args = parser.parse_args()

    data = load_labels()
    if not data["labels"]:
        raise SystemExit("No labels yet: run .venv/bin/python scripts/eval_label.py first")
    user_id = data["user_id"]
    profile = await db.get_user_profile(user_id)

    items = []
    for n, (opp_id, entry) in enumerate(data["labels"].items(), 1):
        if n > 1:
            await asyncio.sleep(DELAY)
        try:
            item = await score_post(int(opp_id), entry["label"], user_id, profile, args.threshold,
                                    not args.no_feedback, args.reextract, not args.no_web)
        except Exception as exc:  # Gemini down etc.: report, keep going
            item = {"id": int(opp_id), "label": entry["label"], "error": f"{type(exc).__name__}: {exc}"}
        items.append(item)
        print(f"  {n}/{len(data['labels'])} #{opp_id}: {item.get('score', item.get('error'))}", flush=True)

    scored = [i for i in items if "error" not in i]
    run = {"at": datetime.now().isoformat(timespec="seconds"), "threshold": args.threshold,
           "use_feedback": not args.no_feedback, "reextract": args.reextract,
           "profile": profile.model_dump(), "metrics": compute_metrics(scored),
           "by_channel": metrics_by_channel(scored), "items": items}
    RESULTS_DIR.mkdir(exist_ok=True)
    previous_files = sorted(RESULTS_DIR.glob("*.json"))
    previous = json.loads(previous_files[-1].read_text()) if previous_files else None
    out = RESULTS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}.json"
    for n in range(2, 100):  # two runs in the same second must not overwrite each other
        if not out.exists():
            break
        out = out.with_name(f"{datetime.now():%Y%m%d-%H%M%S}-{n}.json")
    out.write_text(json.dumps(run, ensure_ascii=False, indent=2))
    report(run, previous)
    report_channels(run["by_channel"])
    if failed := len(items) - len(scored):
        print(f"\n{failed} posts failed (see {out.name}); metrics cover the rest.")
    print(f"\nSaved {out.relative_to(RESULTS_DIR.parent)}")


if __name__ == "__main__":
    asyncio.run(main())
