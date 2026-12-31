# tg-opportunities-agent

A personal Telegram agent that watches opportunity channels (scholarships, internships,
competitions, grants), scores every new post against your profile with Gemini, and sends you the
relevant ones. You can also chat with it in Uzbek, Russian or English: "show me ML internships",
"save #3", "what deadlines do I have?", "remind me about #3 on Friday".

## How it works

1. **Monitor** (`monitor.py`, Telethon): reads new posts from the channels you added, using your
   own Telegram account.
2. **Pipeline** (`pipeline.py`): pulls structured data out of each post with Gemini, scores it
   against your profile, and stores both in SQLite.
3. **Bot** (`bot.py`, python-telegram-bot): sends you posts that score at least
   `NOTIFICATION_THRESHOLD`, each with Save / Dismiss / Details buttons. It also answers your
   messages through the agent (`agent.py`).
4. **Reminders** (`reminders.py`): every morning it messages you about saved opportunities whose
   deadline is 7, 3 or 1 days away or today, plus any reminder you asked for.

## Project layout
```
main.py, bot.py, db.py, matcher.py, …   the bot itself (flat: modules import each other by name)
tests/     test files (+ sample_profile.py, a made-up user)
scripts/   tools you run by hand: eval_label.py, eval_run.py, fix_deadline_years.py
web/       the private dashboard pages (dashboard.html, accuracy.html)
deploy/    server setup (systemd service, backups, DEPLOY.md)
```
Run everything from the repo root, e.g. `.venv/bin/python tests/test_bot.py`.

## First-run setup

### 1. Create a bot with BotFather
1. In Telegram, open [@BotFather](https://t.me/BotFather) and send `/newbot`.
2. Choose a name and a username ending in `bot`.
3. Copy the **token** it gives you (looks like `123456789:AA...`).

### 2. Get `api_id` and `api_hash`
These let the monitor read channels with your account.
1. Log in at <https://my.telegram.org> with your phone number.
2. Open **API development tools** and create an app (any title and short name).
3. Copy **App api_id** (a number) and **App api_hash**.

### 3. Fill `.env`
Create a `.env` file in the project root. It is gitignored; never commit it:

```env
GEMINI_API_KEY=your-gemini-key

TELEGRAM_BOT_TOKEN=123456789:AA...
TELEGRAM_API_ID=1234567
TELEGRAM_API_HASH=0123456789abcdef0123456789abcdef
TELEGRAM_PHONE=+998901234567
NOTIFICATION_THRESHOLD=60
# Reminders are sent from this hour (local time of the machine running the bot), default 9.
REMINDER_HOUR=9

# Recommended: only these Telegram user ids may use the bot (comma-separated).
# Get your id from @userinfobot.
TELEGRAM_ALLOWED_USERS=123456789
# Your own id: /feedback from users is forwarded to you, and only you can use /feedbacks and /stats.
TELEGRAM_OWNER_ID=123456789
# Invite link for testers: t.me/<your_bot>?start=<code>. Anyone who opens it gets access (kept even if
# you change the code later; a new code just stops new people joining with the old link).
INVITE_CODE=pick-a-secret-word

# Optional, for many users (defaults shown):
# MAX_CHANNELS_PER_USER=15          channels one person can monitor
# GEMINI_CONCURRENCY=4              Gemini calls in flight at once (more wait their turn)
# GEMINI_BACKGROUND_CONCURRENCY=2   of those, how many post scoring / channel scans may use
# GEMINI_RPM=0                      >0 spaces calls to this many per minute (your key's limit), 0 = off
# GEMINI_PRICE_INPUT=  GEMINI_PRICE_OUTPUT=   $ per 1M tokens from Google's pricing page: /stats then
#                                   estimates what the counted usage would cost on a paid key
```

Then install the dependencies:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

### 4. First run: Telegram login (one time)

```bash
.venv/bin/python main.py
```

Telethon asks in the terminal for the login code Telegram sends you, and your 2FA password if you
have one. It then saves the login to `monitor.session`, so later runs start without asking.
**`monitor.session` gives full access to your Telegram account**: it's gitignored, so keep it
private and never share it.

### 5. Add channels
Open your bot in Telegram:
1. Send `/start` and answer the 7 profile questions. The last step asks for the channels to watch:
   send their usernames such as `@EduGrandsUz` (or `t.me/...` links, several at once), or forward any
   post from a channel. Setup finishes once at least one channel is added.
2. Add more later the same way: send a channel's username or forward one of its posts. The monitor
   account joins the channel so it receives new posts. `/channels` lists them, with Remove buttons.
   Someone who set up without a channel (e.g. pressed /cancel) gets one reminder a day later.
3. Adding a channel also scans its posts from the last 14 days (up to 100) automatically, in the
   background: you get a notification for each one that matches your profile (nothing if none match).
   Scans run one at a time, so with several people adding channels it can take a while. Each person
   can monitor up to `MAX_CHANNELS_PER_USER` channels (default 15).

### 6. It's monitoring
Keep `main.py` running. If you stop it, nothing is lost: on the next start it first processes the posts
published while it was off (per channel, up to 200 posts / 30 days). Every new text post in your channels goes through extraction and scoring.
When a post scores at least `NOTIFICATION_THRESHOLD` (default 60), you get the original post
(with a **View in channel** button), then a short line with its number, title and deadline, and **Save / Dismiss / Details**
buttons. Only when your eligibility is unclear does it add why, with a link to check the rules.

## Testing changes on a second bot (locally)
Try new features on a separate test bot before the live one gets them (the server only changes when you
`git pull` there). Create a test bot with BotFather, then on your computer:
```bash
TELEGRAM_BOT_TOKEN=<test bot token> TELEGRAM_PHONE=<monitor account number> MONITOR_SESSION=dev \
  DB_PATH=dev.db CHANNEL_SCAN=off .venv/bin/python main.py
```
These override `.env` for that run only: its own Telegram login file (`dev.session`; the first run asks for
a login code), its own empty database, and no channel scans (fewer Gemini calls). Ctrl+C to stop.

## Commands
Type `/` in the chat to see this list with descriptions (in English, Uzbek or Russian, following your
Telegram language). You can also ask "why didn't I get #53?" to see how a post was judged for you.
- `/start`: set up or redo your profile
- `/channels`: list, add and remove monitored channels
- `/saved`: your saved opportunities
- `/deadlines [days]`: saved opportunities due soon (default 7 days)
- `/reminders`: reminders you scheduled, with Cancel buttons
- `/digest`: your weekly digest right now (it also arrives automatically every Sunday morning; say "send the digest on Fridays" or "turn off the weekly digest" to change that)
- `/pause` / `/resume`: stop everything the bot sends by itself for a while (or say "don't send anything until Monday"); channels are still read, and what matched meanwhile is listed when you resume
- `/deletemydata`: permanently deletes everything stored about you (asks to confirm first).
- `/feedback`: send the developer feedback; you choose to send it with your name or anonymously (anonymous feedback is stored with no name or id). The owner (`TELEGRAM_OWNER_ID`) gets each one in Telegram right away and can list the latest with `/feedbacks`
- `/memory`: what the bot remembers about you, with Forget buttons. After about 20 Save/Dismiss presses it also adds weekly "Learned: …" notes from your choices; forget one and it won't come back
- `/cancel`: stop the profile setup
- Anything else is a message to the agent, for example "add Python to my skills" or
  "tell me more about #4".

## Fit and eligibility
Every post gets two separate judgments: **fit** (does it match your interests and goals?) and
**eligibility** (can you apply: ✅ eligible / ❌ not eligible / ⚠️ unclear, with the reason). A post
you can't apply to is never notified, however well it fits.
- If a post fits but the post alone doesn't settle eligibility (e.g. "for high-school students" when
  you're on a gap year), the bot reads the **official page**: the post's link, or for aggregator
  sites like edugrants.uz the organiser's link on that page. It only trusts a verdict with an exact
  quote from a page it actually read (ask "why did I get / not get #N?" to see it).
- If the page doesn't say either, you're still notified whenever the post fits (fit ≥ 50, even
  below `NOTIFICATION_THRESHOLD`), marked "⚠️ Eligibility unclear" with a link to check the rules
  or email the organisers.
- For gap-year/school/working users, "not eligible because of education level" from the post alone
  is treated as unclear: only the official page can rule you out on that.

## Reminders and memory
- **Automatic deadline alerts** for everything you **saved** that has a clear deadline: 7, 3 and
  1 days before, and on the day. Each alert has **I applied ✓** (stops the alerts) and **Details**.
  Dismissing a saved post also stops them. If the bot was off on an alert day, you get the next
  one when it starts again (e.g. "closes in 5 days").
- **Your own reminders:** write "remind me about #26 on Friday" or "remind me in 3 days to email
  the professor". They arrive on that morning; there is no time of day.
- **Long-term memory:** tell it lasting facts that aren't part of your profile, e.g. "remember I
  prefer online programs" or "I already applied to Livops". These notes are used in answers and
  when scoring new posts. See or delete them with `/memory`, or write "forget that ...".
- **Conversation memory:** the agent sees your last 10 messages from the past 24 hours, so "save
  it" works after "tell me about #26".

## Notes
- **Text only:** posts with only a photo or video and no text are skipped. The notification
  repeats the post's text and formatting, not its media; use **View in channel** to see those.
- **No repeat notifications:** the same opportunity posted again, even in another channel, is
  not sent twice.
- **Access:** if `TELEGRAM_ALLOWED_USERS` is empty, anyone who finds the bot can use it, spend
  your Gemini quota, and make your account join channels. Set it.

## Measuring quality (eval set)
```bash
.venv/bin/python scripts/eval_label.py   # label your real stored posts (keys below)
.venv/bin/python scripts/eval_run.py     # re-score them, see precision/recall and where the bot disagrees with you
```
Labels: **y** my field and I can apply · **n** not my field · **e** my field but I'm not eligible ·
**u** my field, eligibility unclear (I'd email) · **x** not an opportunity. The report checks fit and
eligibility separately, so a miss shows whether the bot judged the topic or your eligibility wrong,
and (with posts from 2+ channels) breaks the results down per channel to show where it's weak.
Labels and results stay on your machine (gitignored). Run `eval_run.py` before and after changing a
prompt to see whether it actually got better.

## Tests
```bash
.venv/bin/python tests/test_bot.py         # offline, no API calls
.venv/bin/python tests/test_extraction.py  # these call the real Gemini API
.venv/bin/python tests/test_matching.py
.venv/bin/python tests/test_db.py
.venv/bin/python tests/test_agent.py
```
