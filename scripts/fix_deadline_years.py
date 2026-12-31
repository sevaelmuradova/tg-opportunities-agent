"""One-time repair: stored opportunities whose year-less deadline ("15-dekabr") got the wrong year
from the model (before extract.fix_year existed). Uses the day the post was stored (created_at) as
the publish date. Prints only opportunity ids, titles and dates (public channel data).

    .venv/bin/python scripts/fix_deadline_years.py          # dry run: shows what would change
    .venv/bin/python scripts/fix_deadline_years.py --apply  # writes the changes
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # the bot's modules live in the repo root
import os
import sqlite3
import sys
from datetime import date

from extract import fix_year


def repair(conn: sqlite3.Connection, apply: bool) -> list[tuple[int, str, str, str]]:
    rows = conn.execute("SELECT id, title, deadline_raw, deadline_parsed, created_at FROM opportunities "
                        "WHERE deadline_parsed IS NOT NULL AND deadline_raw IS NOT NULL").fetchall()
    changes = []
    for opp_id, title, raw, parsed, created in rows:
        old = date.fromisoformat(parsed[:10])
        new = fix_year(raw, old, date.fromisoformat(created[:10]))
        if new != old:
            changes.append((opp_id, title, old.isoformat(), new.isoformat()))
            if apply:
                conn.execute("UPDATE opportunities SET deadline_parsed = ? WHERE id = ?", (new.isoformat(), opp_id))
    if apply:
        conn.commit()
    return changes


if __name__ == "__main__":
    apply = "--apply" in sys.argv
    conn = sqlite3.connect(os.environ.get("DB_PATH", "./opportunity_bot.db"), timeout=15)
    changes = repair(conn, apply)
    for opp_id, title, old, new in changes:
        print(f"#{opp_id} {title[:60]}: {old} -> {new}")
    print(f"{len(changes)} {'fixed' if apply else 'would change (dry run; add --apply to write)'}")
