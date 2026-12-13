#!/bin/sh
# Daily SQLite backup (safe while the bot runs: uses SQLite's online backup API). Keeps 7 days.
# Cron (as tgbot):  0 3 * * * /home/tgbot/tg-agent/deploy/backup.sh
set -e
APP=/home/tgbot/tg-agent
DEST=/home/tgbot/backups
mkdir -p "$DEST" && chmod 700 "$DEST"
"$APP/.venv/bin/python" -I -c "
import sqlite3, sys
src = sqlite3.connect('$APP/opportunity_bot.db'); dst = sqlite3.connect(sys.argv[1])
src.backup(dst); dst.close(); src.close()
" "$DEST/opportunity_bot-$(date +%F).db"
find "$DEST" -name 'opportunity_bot-*.db' -mtime +7 -delete
