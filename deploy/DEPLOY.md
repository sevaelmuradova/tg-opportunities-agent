# Deploying tg-agent 24/7 (Google Cloud free e2-micro)

Cost: $0 within Google Cloud's Always Free tier (1 e2-micro VM in us-west1 / us-central1 / us-east1,
30 GB standard disk). The bot needs no open ports: it polls Telegram, nothing connects to it.

## 1. Create the server (Google Cloud console, browser)

1. console.cloud.google.com → create a **new project** (e.g. `tg-agent-server`). Do **not** reuse the
   project your Gemini API key belongs to: linking billing there would move Gemini to paid.
2. Billing: add a card (required even for free resources). This also starts the $300 / 90-day trial;
   nothing is charged. **Before day 90, upgrade to a paid account** (Billing → Upgrade), otherwise the
   trial account closes and the VM stops. After upgrading, the e2-micro stays free.
3. Billing → Budgets & alerts → budget **$1** with email alerts (warns you if anything ever costs money).
4. Compute Engine → VM instances → Create:
   - Region **us-central1** (or us-west1 / us-east1; others aren't free), machine type **e2-micro**
   - Boot disk: **Ubuntu 24.04 LTS**, **Standard persistent disk**, 30 GB (not "Balanced": that costs)
   - Firewall: leave HTTP/HTTPS **unticked**
5. Click **SSH** next to the VM: a terminal opens in the browser (key-based, no password login).

## 2. Prepare the server (in that SSH terminal)

```sh
sudo timedatectl set-timezone Asia/Tashkent        # reminders/digest use local time
sudo fallocate -l 1G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab   # 1 GB RAM + 1 GB swap
sudo apt update && sudo apt install -y python3-venv git
sudo adduser --disabled-password --gecos "" tgbot    # the bot runs as its own user, not root
sudo -iu tgbot
git clone https://github.com/sevaelmuradova/tg-opportunities-agent.git tg-agent
cd tg-agent && python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt
exit
```

## 3. Copy the secret files from your Mac

**Stop the bot on your Mac first** (Ctrl+C). Only one copy may run: two pollers of the same bot token
conflict, and one session used from two places can get logged out.

The browser SSH window has an **Upload file** button (gear/⬆ icon): upload `.env`, `monitor.session`
and `opportunity_bot.db` from `~/Desktop/tg-agent`. They land in your own home folder; move them:

```sh
sudo mv ~/.env ~/monitor.session ~/opportunity_bot.db /home/tgbot/tg-agent/
sudo chown tgbot:tgbot /home/tgbot/tg-agent/{.env,monitor.session,opportunity_bot.db}
sudo chmod 600 /home/tgbot/tg-agent/{.env,monitor.session,opportunity_bot.db}
```

(No session file? Run `sudo -iu tgbot` → `cd tg-agent && .venv/bin/python main.py` once, log in with
the code Telegram sends, Ctrl+C, `exit`.)

Optional, for testers: in `.env` add `TELEGRAM_OWNER_ID=<your Telegram id>` (so `/feedback` reaches you and
`/stats` works) and `INVITE_CODE=<a secret word>`; share `t.me/<your_bot>?start=<that word>` with testers
(`sudo -u tgbot nano /home/tgbot/tg-agent/.env`, then restart).

## 4. Start it as a service

```sh
sudo cp /home/tgbot/tg-agent/deploy/tg-agent.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now tg-agent
systemctl status tg-agent          # should say "active (running)"
journalctl -u tg-agent -f          # live log (Ctrl+C to leave)
```

Then send the bot a message in Telegram to check it answers.

## 5. Daily backup

```sh
(sudo -u tgbot crontab -l 2>/dev/null; echo '0 3 * * * /home/tgbot/tg-agent/deploy/backup.sh') | sudo -u tgbot crontab -
```
Backups: `/home/tgbot/backups`, last 7 days. Now and then download one (SSH window → Download file).

## Everyday commands

| What | Command |
| --- | --- |
| Log | `journalctl -u tg-agent -f` (last hour: `--since "1 hour ago"`) |
| Restart | `sudo systemctl restart tg-agent` |
| Stop (e.g. to run on the Mac) | `sudo systemctl stop tg-agent` |
| Update to the latest GitHub code | `sudo -u tgbot git -C /home/tgbot/tg-agent pull && sudo systemctl restart tg-agent` |
| New dependency | `sudo -u tgbot /home/tgbot/tg-agent/.venv/bin/python -m pip install -r /home/tgbot/tg-agent/requirements.txt` |

## If something goes wrong

- Session stolen / server compromised: Telegram → Settings → Devices → end the session; BotFather →
  /revoke the bot token; Google AI Studio → delete the Gemini key.
- Ubuntu installs security updates automatically (unattended-upgrades is on by default).
