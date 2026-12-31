"""Label real stored posts for the eval set.

Run:  .venv/bin/python scripts/eval_label.py            (resumes where you left off)
      .venv/bin/python scripts/eval_label.py --relabel  (go through already-labelled posts again)

For each post:
  y = my field and I can apply          n = not my field / not useful
  e = my field, but I'm NOT eligible    u = my field, eligibility unclear (I'd email them)
  x = not an opportunity (news, chat, ads)        s = skip, q = save and quit
"Would want a notification" = y or u. e/u let the eval check fit and eligibility separately. Labels go to eval_labels.json, which is gitignored: it's your personal
preferences. Read-only on the database, so it's safe while the bot is running.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # the bot's modules live in the repo root
import argparse
import json
import sqlite3
import textwrap
from datetime import datetime
from pathlib import Path

import config  # noqa: F401  -- loads .env (DB_PATH)
import db

LABELS_PATH = Path(__file__).resolve().parent.parent / "eval_labels.json"
CHOICES = {"y": "relevant + eligible", "n": "not relevant", "e": "relevant, NOT eligible",
           "u": "relevant, eligibility unclear", "x": "not an opportunity"}


def load_labels() -> dict:
    if LABELS_PATH.exists():
        return json.loads(LABELS_PATH.read_text())
    return {"user_id": None, "labels": {}}


def save_labels(data: dict) -> None:
    LABELS_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2))


def pick_user(conn: sqlite3.Connection, wanted: str | None) -> str:
    users = [r[0] for r in conn.execute("SELECT user_id FROM user_profiles")]
    if wanted:
        if wanted not in users:
            raise SystemExit(f"No profile for user {wanted!r}. Known: {users}")
        return wanted
    if len(users) != 1:
        raise SystemExit(f"Several users {users}: pass --user ID")
    return users[0]


def posts(conn: sqlite3.Connection, user_id: str) -> list[sqlite3.Row]:
    """Every stored post, newest first, with this user's latest score and latest bot action."""
    return conn.execute(
        """
        SELECT o.id, o.title, o.source_channel, o.raw_text, o.is_opportunity,
               (SELECT relevance_score FROM match_results WHERE opportunity_id = o.id AND user_id = :u
                ORDER BY id DESC LIMIT 1) AS score,
               (SELECT eligibility FROM match_results WHERE opportunity_id = o.id AND user_id = :u
                ORDER BY id DESC LIMIT 1) AS eligibility,
               (SELECT filter_failures FROM match_results WHERE opportunity_id = o.id AND user_id = :u
                ORDER BY id DESC LIMIT 1) AS filter_failures,
               (SELECT action FROM user_actions WHERE opportunity_id = o.id AND user_id = :u
                ORDER BY id DESC LIMIT 1) AS bot_action
        FROM opportunities o ORDER BY o.id DESC
        """,
        {"u": user_id},
    ).fetchall()


def rejected_hint(post) -> str:
    """Why a post has no score: the fixed rule that rejected it (deadline, fee, country, enrollment)."""
    failures = json.loads(post["filter_failures"] or "[]")
    if not failures:
        return "not scored for you yet"
    readable = [f"{code.replace('_', ' ')}:{detail}" for code, _, detail in (f.partition(":") for f in failures)]
    hint = "rejected by a rule: " + "; ".join(readable)
    if any(f.startswith("deadline_passed") for f in failures):
        hint += "  -> expired: press s"
    return hint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--user", help="user_id (default: the only user)")
    parser.add_argument("--relabel", action="store_true", help="also show posts you already labelled")
    args = parser.parse_args()

    conn = sqlite3.connect(f"file:{db._db_path()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    data = load_labels()
    user_id = pick_user(conn, args.user or data.get("user_id"))
    if data.get("user_id") not in (None, user_id):
        raise SystemExit(f"eval_labels.json belongs to user {data['user_id']}; move it away to label for {user_id}")
    data["user_id"] = user_id
    labels = data["labels"]

    todo = [p for p in posts(conn, user_id) if args.relabel or str(p["id"]) not in labels]
    print(f"{len(labels)} labelled so far, {len(todo)} to go. Aim for 30-50, mixing good and bad posts.\n")
    for i, post in enumerate(todo, 1):
        text = textwrap.shorten(" ".join((post["raw_text"] or "").split()), 700, placeholder=" ...")
        hints = [f"current score: {post['score']}" if post["score"] is not None else rejected_hint(post)]
        if post["eligibility"]:
            hints.append(f"bot thinks: {post['eligibility']}")
        if post["bot_action"]:
            hints.append(f"you {post['bot_action']} it in the bot")
        if str(post["id"]) in labels:
            hints.append(f"labelled: {CHOICES[labels[str(post['id'])]['label']]}")
        print(f"[{i}/{len(todo)}] #{post['id']} {post['title']}  ({post['source_channel']})")
        print(textwrap.fill(text, 100, initial_indent="    ", subsequent_indent="    "))
        print(f"    ({'; '.join(hints)})")
        prompt = "    [y] fit+eligible [n] not my field [e] fit, NOT eligible [u] fit, unclear [x] not an opp [s]kip [q]uit: "
        while (answer := input(prompt).strip().lower()) not in (*CHOICES, "s", "q"):
            pass
        if answer == "q":
            break
        if answer in CHOICES:
            labels[str(post["id"])] = {"label": answer, "labelled_at": datetime.now().isoformat(timespec="seconds")}
            save_labels(data)  # after every answer: nothing is lost if you stop
        print()

    counts = {name: sum(v["label"] == k for v in labels.values()) for k, name in CHOICES.items()}
    print(f"Saved {len(labels)} labels to {LABELS_PATH.name}: {counts}")


if __name__ == "__main__":
    main()
