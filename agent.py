"""Layer 4: conversational agent. String in -> string out, exactly 2 Gemini calls per message.

1. Tool selection: message + function declarations -> Gemini picks ONE tool and its arguments
   (native function calling, forced with mode ANY, so the output is always a valid tool call).
2. Code runs the tool (tools.py, pure data operations; user_id injected here, never by the model).
3. Response: message + tool name/args/result -> Gemini writes the reply in the user's language.
"""
import inspect
import json
import logging
import re
from datetime import date

from pydantic import BaseModel

import db
from gemini import post_with_retries
from tool_schemas import FUNCTION_DECLARATIONS
from tools import TOOLS

logger = logging.getLogger(__name__)

TOOL_LIST = "\n".join(f"- {d['name']}: {d['description']}" for d in FUNCTION_DECLARATIONS)

SELECTION_PROMPT = f"""You are an opportunity assistant inside a personal Telegram bot. The bot \
collects opportunities (scholarships, internships, competitions, grants, fellowships, programs, \
research) from Telegram channels, scores them against the user's profile and stores them.

Your job in this step: read the user's message and call exactly ONE tool that best serves it.

Tools:
{TOOL_LIST}

Rules:
- Pick ONE tool per message, never more.
- The user may write in Uzbek (Latin or Cyrillic), Russian or English. Tool arguments are in English.
- "#3", "3-raqam", "№3", "number 3" all refer to opportunity ID 3.
- You never need a user_id; it is filled in automatically.
- search_opportunities is for requests to SEE stored opportunities ("show me", "find", "any ML \
internships?"). Questions asking for advice about what kinds of opportunities suit someone \
("what's good for gap year students?", "should I apply to research programs?") are general_question.
- If nothing else fits (advice, explanations, greetings), use general_question.
- Facts the user tells you about themselves: profile fields (education, interests, skills, languages, \
location, age, fees, goals) -> update_profile; anything else lasting (plans, constraints, preferences, \
what they applied to) -> remember. "I applied to #26" -> mark_applied. "Forget that ..." / "that's \
no longer true" about a remembered note -> forget, with the note's [ID] from WHAT YOU REMEMBER.
- Reminders: resolve the day from today's date and weekday below ("Friday" = the next Friday after \
today; if today is Friday, a week from today).
- Earlier turns of this conversation (if any) come before the current message. Use them to resolve \
references: "save it", "the first one", "that one", "tell me more" refer to the opportunity IDs \
(#N) in the latest replies. Act only on the CURRENT message; never redo an earlier request.
"""

RESPONSE_PROMPT = """You are an opportunity assistant inside a personal Telegram bot. A tool has \
already been run for the user's message; write the reply to the user from its result.

Rules:
- LANGUAGE: if the user explicitly asks for a language ("in Russian please", "o'zbekcha"), use that \
one; translating an earlier reply is a valid request (translate it from EARLIER CONVERSATION). \
Otherwise reply in the language of the USER MESSAGE only. English message -> English reply; \
Uzbek -> Uzbek (same script, Latin or Cyrillic); Russian -> Russian. The tool result and the \
profile often contain Uzbek or Russian text: that must NOT change your reply language. Translate \
descriptive text (summaries, requirements, benefits) into the reply language; keep only official \
opportunity names and URLs unchanged. Don't mix scripts (no Cyrillic words in a Latin-Uzbek reply). \
Earlier conversation turns may be in another language: they never decide the reply language, only \
the CURRENT message does (the user can switch language at any time).
- Whenever you mention an opportunity, include its ID as "#<id>" so the user can act on it \
(e.g. "save #3").
- Use only facts from the tool result; never invent opportunities, dates, links or scores. For \
general_question, answer from general knowledge, tailored to the profile in the result.
- If the result is empty, say so plainly and suggest a next step (e.g. a broader search).
- If the result has an "error", explain it simply and say how to fix it.
- For set_reminder: confirm the day as weekday + date (e.g. "Friday, 11 December"); mention a \
"warning" if present. Saved opportunities already get automatic deadline alerts (7, 3, 1 days before \
and on the day); say so only if the user seems unaware.
- For remember / forget: confirm briefly what you will (no longer) remember; /memory shows all notes.
- For update_profile: for each entry in "changes", say what changed (field + new value) or why it \
failed, exactly as in the result; "profile_now" is the true current profile.
- Never state a fact about the user's data (their skills, saved items, scores...) that isn't in the \
TOOL RESULT or in WHAT YOU REMEMBER ABOUT THE USER. Don't guess or fill in from general knowledge.
- Use the remembered notes when relevant (e.g. don't recommend something they already applied to), \
without listing them back unprompted.
- Say an action was done (saved, reminded, remembered, forgotten, cancelled, changed) ONLY if TOOL \
CALLED is that action and the result shows it succeeded. If the tool that ran doesn't do what the \
user asked, say you couldn't do it and ask them to rephrase.
- If the message asked for several things and the result covers only some, say plainly which part \
wasn't done and ask the user to send it as a separate message.
- Short and scannable: plain text for Telegram, short lines or "-" lists, no tables, no headings.
- When dates matter, mention the deadline and how many days are left if given.
- For get_opportunity_details, "your_match" says how it was judged for this user. If they ask why \
they didn't get / weren't notified about it, give the SPECIFIC reason only: the eligibility rule \
(e.g. the age limit, with the official quote and link if given), the field/topic mismatch from \
fit_explanation, or the hard rule (deadline, fee, country). Never mention scores, points or the \
notification threshold.
- When an opportunity has "eligibility", keep fit and eligibility apart: say if they can apply \
(eligible / not eligible / unclear) with the "eligibility_reason"; for unclear, suggest emailing \
the organisers.
"""


class AgentTurn(BaseModel):
    """Everything that happened for one message (handy for tests and debugging)."""
    tool: str
    args: dict
    result: dict
    response: str


def _parts(response) -> list[dict]:
    return response.json()["candidates"][0]["content"].get("parts", [])


def _history_contents(history: list[dict]) -> list[dict]:
    """Earlier chat turns as Gemini `contents` (role 'user' / 'model')."""
    return [{"role": "model" if turn["role"] == "assistant" else "user", "parts": [{"text": turn["text"]}]}
            for turn in history]


# Tools that change nothing. The reply is told so explicitly: a wrong tool pick ("forget X" -> get_saved)
# must never turn into a reply claiming X was forgotten.
READ_ONLY_TOOLS = {"search_opportunities", "get_saved", "get_deadlines", "get_opportunity_details",
                   "list_reminders", "general_question"}
HISTORY_QUOTE_CHARS = 1500  # per earlier turn in the reply prompt (enough to translate a whole earlier reply)


def _history_block(history: list[dict]) -> str:
    lines = []
    for turn in history:
        text = " ".join(turn["text"].split())
        if len(text) > HISTORY_QUOTE_CHARS:
            text = text[:HISTORY_QUOTE_CHARS] + " ..."
        lines.append(f"{'User' if turn['role'] == 'user' else 'Assistant'}: {text}")
    return "\n".join(lines)


ENGLISH_WORDS = {
    "the", "my", "me", "is", "are", "what", "show", "about", "to", "on", "for", "and", "can", "you", "do", "have",
    "it", "that", "this", "remind", "save", "find", "any", "please", "with", "of", "in", "how", "which", "from",
    "tell", "more", "add", "remove", "remember", "forget", "applied", "already", "reminders", "deadlines", "u",
    "why", "did", "not", "get", "was", "were", "i", "be", "will", "would", "should", "could", "give", "explain",
    "there", "all", "when", "where", "who", "but", "if", "or", "just", "also", "need", "want", "thanks", "hi",
    "hello", "ok", "okay", "yes", "no", "am", "can't", "didn't", "isn't", "don't", "any", "some", "list",
}
UZBEK_WORDS = {"men", "menga", "qanday", "bormi", "uchun", "haqida", "kerak", "va", "bu", "nima", "qaysi", "bor",
               "eslat", "saqla", "ko'rsat", "kanal", "kanaldan", "yo'q", "ha"}


# An explicit request for a reply language ("in Russian please", "на русском", "o'zbekcha") beats
# everything else, including the language the request itself is written in.
LANGUAGE_NAMES = {
    "Russian": r"russian|rus tilida|ruscha|русск|по-русски",
    "Uzbek": r"uzbek|o['‘`’]?zbek|узбек|ўзбек",
    "English": r"english|ingliz|английск|по-английски",
}
REQUEST_HINTS = (r"\b(in|into|to)\s+(\w+\s+)?(russian|uzbek|english)\b|\bplease\b|\btranslate|\bexplain|\banswer|\breply"
                 r"|\brespond|\bwrite|\bspeak|\bsay\b|на\s+\w+ом\b|по-\w+ски|tilida|tarjima|ga o['‘`’]?gir|cha\b|переведи")


def requested_language(message: str) -> str | None:
    """The reply language the user explicitly asks for in this message, or None. A language name
    alone ("do I need English for #3?") isn't a request: it needs a request word ("in", "please",
    "explain", "на ...ом", "tilida", "-cha"...) or a very short message ("RUSSIAN PLEASE", "ruscha")."""
    text = message.lower()
    found = [name for name, pattern in LANGUAGE_NAMES.items() if re.search(pattern, text)]
    if len(found) != 1:
        return None
    if re.search(REQUEST_HINTS, text) or len(text.split()) <= 3:
        return found[0]
    return None


def _language_line(message: str) -> str:
    if requested := requested_language(message):
        return (f"REPLY LANGUAGE: {requested} (the user explicitly asked for it). Reply entirely in {requested}, "
                "translating any text from the tool result or earlier replies.\n\n")
    if _clearly_english(message):
        return ("REPLY LANGUAGE: English (the user wrote in English). Translate any Uzbek or Russian text from the "
                "tool result (summaries, requirements) into English; keep only official names and links.\n\n")
    return ""


def _clearly_english(message: str) -> bool:
    """Deterministic guard for the reply language: True only for plain-ASCII text with English words and
    no Uzbek markers. (Weaker fallback models sometimes answered English messages in Uzbek.) When
    unsure it returns False and the model decides from the message, as before."""
    if not message.isascii():
        return False  # Cyrillic, or Uzbek with o‘/g‘
    words = set(re.findall(r"[a-z']+", message.lower()))
    if words & UZBEK_WORDS or re.search(r"\b[og]'", message.lower()):
        return False
    return bool(words & ENGLISH_WORDS)


def _today() -> str:
    today = date.today()
    return f"{today.isoformat()} ({today:%A})"


def format_memories(memories: list[dict]) -> str:
    """Long-term notes for a prompt, with IDs (so 'forget that' can name one)."""
    return "\n".join(f"- [{m['id']}] {m['text']}" for m in memories) or "(none)"


async def _select_tool(message: str, profile_json: str = "null", history: list[dict] | None = None,
                       memories: list[dict] | None = None) -> tuple[str, dict]:
    """LLM call 1: forced function call. The current profile is included so profile edits can
    target the right field and correct existing items; recent turns resolve "save it"-style references;
    memory notes (with IDs) let "forget that" find the note."""
    system = (f"Today's date: {_today()}\n\n{SELECTION_PROMPT}\n"
              f"USER'S CURRENT PROFILE (JSON):\n{profile_json}\n\n"
              f"WHAT YOU REMEMBER ABOUT THE USER (memory notes, [ID] text):\n{format_memories(memories or [])}\n")
    payload = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [*_history_contents(history or []), {"role": "user", "parts": [{"text": message}]}],
        "tools": [{"functionDeclarations": FUNCTION_DECLARATIONS}],
        "toolConfig": {"functionCallingConfig": {"mode": "ANY"}},
        "generationConfig": {"temperature": 0},
    }
    for part in _parts(await post_with_retries(payload)):
        if call := part.get("functionCall"):
            if call["name"] in TOOLS:
                return call["name"], call.get("args") or {}
            logger.warning("Model picked unknown tool %r", call["name"])
    logger.warning("No valid tool call returned; falling back to general_question")
    return "general_question", {"question": message}


async def _execute_tool(user_id: str, name: str, args: dict) -> dict:
    """Run a tool with only the arguments it accepts; user_id always comes from us."""
    fn = TOOLS[name]
    params = inspect.signature(fn).parameters
    kwargs = {k: v for k, v in args.items() if k in params and k != "user_id"}
    if "user_id" in params:
        kwargs["user_id"] = user_id
    try:
        return await fn(**kwargs)
    except (TypeError, ValueError) as exc:  # missing/garbled arguments from the model
        logger.warning("Tool %s failed with args %r: %s", name, args, exc)
        return {"error": f"Could not run {name}: {exc}"}


async def _write_response(message: str, tool: str, args: dict, result: dict,
                          history: list[dict] | None = None, memories: list[dict] | None = None) -> str:
    """LLM call 2: plain-text reply in the user's language. Earlier turns go in as a quoted block, not
    as real chat turns: as turns, an earlier Uzbek exchange pulled English replies into Uzbek."""
    user_text = (
        f"Today's date: {_today()}\n\n"
        f"WHAT YOU REMEMBER ABOUT THE USER:\n{format_memories(memories or [])}\n\n"
        + (f"EARLIER CONVERSATION (context only; its language does not matter):\n{_history_block(history)}\n\n"
           if history else "")
        + f"TOOL CALLED: {tool}\nARGUMENTS: {json.dumps(args, ensure_ascii=False)}\n"
        + f"\nTOOL RESULT:\n{json.dumps(result, ensure_ascii=False, indent=2, default=str)}\n\n"
        # The message goes last, right before the reply, so its language dominates.
        f"USER MESSAGE:\n{message}\n\n"
        + (f"IMPORTANT: this turn only ran {tool}, which READS data. Nothing was saved, changed, scheduled, "
           "remembered or forgotten. If the message asks for any of that, say clearly that it was NOT done "
           "and ask the user to rephrase; never claim it was done.\n\n" if tool in READ_ONLY_TOOLS else "")
        + _language_line(message)
        + "Write the reply to this message, in the same language as this message (not the language of "
        "earlier turns)."
    )
    payload = {
        "systemInstruction": {"parts": [{"text": RESPONSE_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": user_text}]}],
        "generationConfig": {"temperature": 0.3},
    }
    text = "".join(p["text"] for p in _parts(await post_with_retries(payload))
                   if "text" in p and not p.get("thought"))
    return text.strip()


HISTORY_TURNS = 10  # last 5 exchanges, for tool selection (resolving "it", "the first one")
RESPONSE_HISTORY_TURNS = 2  # the reply only sees the last exchange: more history pulled replies into its language
HISTORY_MINUTES = 24 * 60  # older turns are dropped: "save it" shouldn't reach back days
MEMORY_NOTES = 30  # newest long-term notes sent with every message


async def run_agent(user_id: str, message: str) -> AgentTurn:
    profile = await db.get_user_profile(user_id)
    history = await db.get_recent_chat(user_id, HISTORY_TURNS, HISTORY_MINUTES)
    memories = await db.get_memories(user_id, MEMORY_NOTES)
    tool, args = await _select_tool(message, profile.model_dump_json() if profile else "null", history, memories)
    result = await _execute_tool(user_id, tool, args)
    if tool in ("remember", "forget"):  # the reply should see the notes as they are now
        memories = await db.get_memories(user_id, MEMORY_NOTES)
    response = await _write_response(message, tool, args, result, history[-RESPONSE_HISTORY_TURNS:], memories)
    await db.add_chat_message(user_id, "user", message)
    await db.add_chat_message(user_id, "assistant", response, tool)
    return AgentTurn(tool=tool, args=args, result=result, response=response)


async def handle_message(user_id: str, message: str) -> str:
    """Main entry point: user's message in, agent's reply out."""
    return (await run_agent(user_id, message)).response
