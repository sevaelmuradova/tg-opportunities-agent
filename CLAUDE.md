# tg-agent

Personal Telegram agent: monitors opportunity channels (scholarships, internships, competitions, grants — mostly Uzbek/Russian/English posts, e.g. @EduGrandsUz), extracts structured data from each post with Gemini, scores it against the owner's profile, and will eventually notify and converse with the owner inside Telegram. Single user for now (`user_id` 'seva'), but keep data structures multi-user ready.

## Architecture (5 layers)
1. **Extraction** — post text → `OpportunityData`. BUILT (`extract.py`)
2. **Matching** — `OpportunityData` + `UserProfile` → `MatchResult`. Stage 1 deterministic hard filters (deadline passed, country excluded, not an opportunity, fee > max, explicit proof of university enrollment); Stage 2 Gemini relevance score. BUILT (`matcher.py`)
3. **State/memory** — SQLite (aiosqlite, raw SQL): opportunities, match_results, user_actions, user_profiles; `process_post()` pipeline. BUILT (`db.py`, `pipeline.py`)
4. **Conversational agent** — text in → text out, exactly 2 Gemini calls per message (forced function call to pick ONE tool → run tool → reply in the user's language). BUILT (`agent.py`, `tools.py`, `tool_schemas.py`); no Telegram code yet
5. **Telegram integration** — Telethon monitor (owner's user session) + python-telegram-bot interface, one asyncio process. BUILT (`monitor.py`, `bot.py`, `main.py`)

Plan / next steps: `docs/ROADMAP.md` (phased, with checkboxes). Read it before proposing new work and tick items when done.

## Tech stack
Python 3.11+ (venv runs 3.12) · raw `httpx` to the Gemini REST API · Pydantic v2 · asyncio · aiosqlite · Telethon 1.x (user session) · python-telegram-bot 21+/22. No frameworks, no ORM, no LangChain, no Gemini SDK.

## File map
- `config.py` — loads `.env` with a small built-in loader (python-dotenv is NOT used); `GEMINI_MODELS` fallback list (default `gemini-3.5-flash`, `gemini-3.5-flash-lite`, `gemini-3.1-flash-lite`; override via `GEMINI_MODELS` env), `REQUEST_TIMEOUT`, `get_api_key()`
- `gemini.py` — shared Gemini plumbing: Pydantic schema → Gemini `responseSchema`, retries + model fallback on 404/429/5xx/timeouts, `generate_structured(system_prompt, text, Model)`
- `models.py` — `OpportunityData` (Layer 1 output; Field descriptions are sent to Gemini as part of the schema; `deadline_parsed` is LLM-resolved, `source_channel` is hidden from the LLM schema and set from Telegram), `UserProfile`, `MatchResult`, `MatchAction`
- `extract.py` — extraction system prompt + `extract_opportunity(text)`
- `matcher.py` — `hard_filter()` (pure Python, per user: deadline check on `deadline_parsed` — None passes; multilingual fee parsing; country filter judged for the user's `location` via `user_country()` + country/region member lists + Uzbek/Russian aliases — rejects only if every entry is a clear "no", unknown location/region passes; enrollment-proof keywords only for `education_key(level)` in high_school/gap_year/working). `SCORING_PROMPT` is profile-driven (no gap-year/ML assumptions; empty skills/languages = "not provided"; `education_flag` only for education level), `llm_score()`, `match_opportunity(opp, profile)`
- `my_profile.py` — hardcoded `MY_PROFILE`
- `db.py` — SQLite schema + all queries (raw SQL), incl. `search_opportunities()` (keyword LIKE over text columns, user's latest score >= min_score, dismissed excluded, optional `channel` = source_channel, case-insensitive; `normalize_channel()` adds the '@') and `monitored_channels` (channel_username like '@EduGrandsUz', COLLATE NOCASE). DB path: `DB_PATH` env, default `./opportunity_bot.db`. Lists stored as JSON text, dates as ISO text. `notifications` (one row per user+opportunity notified; `claim_notification()` before sending, `release_notification()` if the send fails; "seen before" = notified, NOT scored) and `interaction_events` ('details_viewed', detail 'button'|'chat'); dismiss reasons go in `user_actions.notes` as `reason:<field|cost|eligibility|known>` (`set_dismiss_reason`). These are the feedback data for learning (ROADMAP). Dedup: exact `raw_text`, or expression unique index on (title, COALESCE(deadline_raw,''), COALESCE(country,'')). "Saved" = the user's latest action on it is 'saved'
- `pipeline.py` — `process_post(text, source_channel, user_id)`: extract → store → match (profile loaded from DB) → store match
- `agent.py` — `handle_message(user_id, message) -> str` (and `run_agent()` returning tool/args/result/response for tests). Selection prompt + response prompt live here. The selection call also gets the user's current profile JSON (so profile edits pick the right field/items); the response prompt forbids stating any user data not in the tool result and requires saying which part of a multi-part request wasn't done
- `tools.py` — 8 tools as plain async functions over `db.py` (no LLM), each returns a dict, errors as `{"error": ...}`; `TOOLS` registry. `get_opportunity_details(user_id, opportunity_id, source)` records a 'details_viewed' event. `update_profile(changes=[{field, value, mode}, ...])` (field/value/mode = single-edit shorthand): several edits per message, applied in order and saved together; list fields take mode add (default) / remove / set (set = full corrected list, how a wrong item is fixed); a failing change is reported and skipped; result has per-change status + `profile_now`. `search_opportunities` takes an optional `channel`; with one it also returns `channel_posts_stored` + a note, because chat can only search already-processed posts (it can't fetch channel history)
- `tool_schemas.py` — Gemini `functionDeclarations`. `user_id` is never a tool parameter: the agent injects it, so the model can't touch other users' data
- `monitor.py` — `ChannelMonitor`: joins monitored channels (Telethon only gets posts from joined channels), `expand_links()` turns hidden text links + URL buttons into visible URLs for the LLM (UTF-16 offsets!), `to_bot_entities()` keeps post formatting for the bot, `handle_post()` runs `process_post` per subscriber and notifies if score >= threshold and the user wasn't notified about it before (`db.claim_notification`). `backfill_channel(client, channel, user_id, bot, days=30, threshold)` (wrapped as `ChannelMonitor.backfill()`): `iter_messages` up to 200 posts / `days` back, same skip/link-expansion/threshold/notified-before rules as live, 0.5s (`BACKFILL_DELAY`) between pipeline calls, then live-format notifications for matches only. No scan status/summary messages to users (owner's choice); counts and failures go to the log. monitor.py imports `send_notification` from bot.py; bot.py must never import monitor.py (cycle) — it reaches the monitor via `bot_data["monitor"]`
- `bot.py` — handlers (/start 7-question ConversationHandler: education, interests, skills, languages, location, age, goals; "skip" = empty list, /channels, /saved, /deadlines, text → agent, inline buttons `save:/dismiss:/details:/rmchan:/why:<id>:<reason>` — Dismiss shows 4 optional reason buttons), `send_notification()`, `build_application()`. Adding a channel silently starts the backfill with `application.create_task` (PTB handles updates sequentially, so awaiting it would freeze the bot); `_run_backfill` logs an outright failure (no user message). Text handlers use `filters.UpdateType.MESSAGE`: without it PTB also routes EDITED messages to them, where `update.message` is None. Edited messages go only to `edited_answer`: an edit of a /start answer (message id → field in `user_data['answer_msgs']`, in memory, lost on restart) is re-parsed with the same `PROFILE_ANSWERS` parser and updates the profile (or the in-progress answers); other edits are ignored. Bot API requests use `_telegram_request()`: httpx transport with `retries=3` (connect failures only, so never a duplicate send) + 15/20 s timeouts; `on_error` logs NetworkError/TimedOut as one line. A /start step whose reply failed stays on that step (user re-answers). user_id = Telegram user id as str. Optional `TELEGRAM_ALLOWED_USERS` allowlist
- `main.py` — reads Telegram env vars, init DB, starts monitor (first run: interactive login → `monitor.session`) then bot polling in the same loop
- `test_bot.py` — offline (fake Telegram objects, stubbed agent/pipeline): /start, channels, agent routing, notification format, callbacks, link expansion, threshold, backfill (fake Telethon client)
- `README.md` — setup for humans (BotFather, my.telegram.org, .env)
- `test_agent.py` — temp DB seeded with 4 opportunities + scores (no LLM), 8 messages incl. Uzbek and a channel-filtered search; checks tool choice, args, reply language
- `test_db.py` — temp-file DB; full pipeline, dedup, saved, upcoming deadlines
- `test_extraction.py`, `test_matching.py` — run against the real Gemini API; print PASS/FAIL per check
- `pipeline_test.py` — one hardcoded post through Layer 1 → Layer 2, prints both as JSON
- `reports/`, `research_notes/` — unrelated research, gitignored; ignore

## Conventions
- Raw HTTP API calls; only our own thin helpers in `gemini.py`, no SDK/wrapper libraries
- Raw SQL, no ORM
- Every LLM output is validated through a Pydantic model (Gemini structured output + `model_validate_json`)
- Secrets in `.env` (gitignored); never print or commit `GEMINI_API_KEY`
- Async throughout
- Hard filters stay deterministic and conservative: reject only on explicit facts; anything unparseable passes to Stage 2
- Extracted `title`/`summary` stay in the post's original language; `eligible_countries` in English
- Copied Telegram text loses hyperlinks — in tests, add URLs by hand (`Havola (https://...)`)

## Running
Always use the venv: `.venv/bin/python test_extraction.py`, `test_matching.py`, `test_db.py`, `test_agent.py`, `test_bot.py` (offline). Run the bot: `.venv/bin/python main.py`. Install deps with `.venv/bin/python -m pip install ...` and add them to `requirements.txt`. Gemini free tier is often overloaded (503/429/timeouts); the fallback list handles it — don't hammer the API with repeated probes.

## Do NOT
- Add frameworks (LangChain etc.), an ORM, or an LLM SDK
- Refactor or change existing layers without asking
- Add `Co-Authored-By` / Claude attribution to commits — owner's explicit preference
- Commit `.env`, `.venv`, `*.db`, `*.session` (Telegram login = full account access), `reports/`, `research_notes/`

## Current status
All 5 layers built (repo: github.com/sevaelmuradova/tg-opportunities-agent). Layer 5 is tested offline only (`test_bot.py`); first real run needs the Telegram vars in `.env` + one-time Telethon login. Agent is single-turn (no chat history), so "#1" always means opportunity ID 1. Media-only posts are skipped; notifications resend text + formatting, not media. Adding a channel backfills its last 30 days (one extraction call per post per user — costly on the free tier).
