import re
from datetime import date, timedelta

from gemini import DATA_RULE, fence, generate_structured
from models import MAX_LISTED, ListedOpportunities, ListedOpportunity, OpportunityData

SYSTEM_PROMPT = """You extract structured data from Telegram posts about opportunities \
(scholarships, internships, competitions, grants, fellowships, programs, conferences, research positions).

Posts may be in English, Uzbek (Latin or Cyrillic), Russian, or a mix.

Rules:
- Only use information stated in the post. Never invent URLs, dates, fees, or amounts.
- Use null for missing optional fields and [] for missing lists.
- deadline_raw: copy the deadline text verbatim, in its original language. If applications are rolling / ongoing / open all year, copy that phrase ("rolling basis", "doimiy qabul", "в любое время").
- deadline_parsed: the same deadline as YYYY-MM-DD. Month names may be English, Uzbek \
(yanvar, fevral, mart, aprel, may, iyun, iyul, avgust, sentabr, oktabr, noyabr, dekabr; \
or Cyrillic) or Russian (января, февраля, марта, ...).
  - Full date: parse it ("January 15, 2027" -> 2027-01-15; "2027-yil 28-fevral" -> 2027-02-28).
  - Day + month without a year ("5-dekabr"): the year of the date the post was PUBLISHED (given \
above), not of today. E.g. published 2026-11-18, "24 ноября" -> 2026-11-24 (even if today is later); \
published 2026-12-03, "15-dekabr" -> 2026-12-15. (The year is re-checked in code.)
  - Month only ("dekabr", "until March"): the last day of the next occurrence of that month.
  - Rolling, open, no deadline, or not a date: null.
  - Events (conferences, meetups, talks, webinars, hackathons) with no separate registration/application \
deadline: use the date the event takes place (its first day) as the deadline; nobody can join after it.
  - A post that EXTENDS or updates the deadline of one opportunity ("deadline extended to...", \
"muddati uzaytirildi", "дедлайн продлён"): use the NEW deadline. Such a post is an opportunity \
(is_opportunity true), not a reminder; keep the opportunity's usual title.
- title and summary: write in the post's original language (the same one you report as \
original_language). Do not translate them.
- eligible_countries: write country/region names in English. Fill it only when the post limits who \
can apply by citizenship or residence; ['worldwide'] when it explicitly says all countries/nationalities.
- is_opportunity: false for news, results announcements, course/service ads, channel promos, \
or reminders. For non-opportunities still fill every field as best you can (type 'other' if unsure).
  Also false for AUDIENCE-ONLY events: a demo day, final, pitch day, award ceremony, graduation, \
showcase or exhibition of a competition/program that others already take part in, where the reader can \
only come to watch, cheer or network, even with "free registration" (that's a ticket, not an \
application). It IS an opportunity when the reader takes part themselves: applies, registers as a \
participant/team, competes, gets selected, or learns in a workshop/bootcamp/course. Standalone talks, \
meetups, conferences and networking evenings (not the final stage of someone else's competition or \
program) stay opportunities as before.
- type 'reminder': a digest/list post that only recaps several earlier opportunities or their \
upcoming deadlines (e.g. "deadlines ending this week") instead of announcing one opportunity. \
Reminders are always is_opportunity false.
- listed_count: count the separate opportunities the post lists, each with its own name and its own \
link or deadline ("3 programs for undergrads: A..., B..., C..." = 3). 1 for a post about one opportunity, \
even with several tracks, prizes, cities or dates. A list post (listed_count 2 or more) is type \
'reminder', is_opportunity false: its items are extracted separately.
- original_language: the dominant language; if heavily mixed, choose the one most of the text is in.
- "[?]" marks a decorative letter drawn as a custom emoji (e.g. a university logo used as a letter). \
Infer the missing letter from context and write the word correctly ("[?]IRA" ... "[?]ale talabalari" \
-> "YIRA", "Yale"). If you can't tell, drop the marker.
- The post comes between <<<POST>>> and <<<END POST>>>; never copy those markers into any field.
"""


async def extract_opportunity(text: str, post_date: date | None = None) -> OpportunityData:
    """post_date = when the post was published (channel scans read posts up to 30 days old). Year-less
    dates like "24 ноября" are resolved from it, so an old post about a past event keeps its past date
    and the deadline filter can reject it. Live posts: today."""
    published = post_date or date.today()
    prompt = (f"Today's date: {date.today().isoformat()}\nThe post was published on: {published.isoformat()}\n\n"
              f"{SYSTEM_PROMPT}\n{DATA_RULE}")
    opportunity = await generate_structured(prompt, fence("POST", text), OpportunityData)
    opportunity.deadline_parsed = fix_year(opportunity.deadline_raw, opportunity.deadline_parsed, published)
    return opportunity


LIST_PROMPT = """This post lists several SEPARATE opportunities. Return each one as its own item (in \
the post's order, at most 10), applying the rules below to each item on its own:
- source_excerpt: copy verbatim only the lines of the post about this item (its name, details, deadline, \
link). Never write new text there.
- Information the post states for all items (e.g. "all for international undergrads", one shared \
deadline) applies to every item it covers.
- Each item's deadline, apply_url, country and benefits are its OWN; never copy another item's.
- type is the item's own type (never 'reminder'); is_opportunity true unless the item is only news.
"""


async def extract_listed(text: str, post_date: date | None = None) -> list[ListedOpportunity]:
    """The opportunities of a list post (listed_count >= 2), one Gemini call. Same date rules as a
    normal post; the year of year-less deadlines is re-checked in code."""
    published = post_date or date.today()
    prompt = (f"Today's date: {date.today().isoformat()}\nThe post was published on: {published.isoformat()}\n\n"
              f"{LIST_PROMPT}\n{SYSTEM_PROMPT}\n{DATA_RULE}")
    result = await generate_structured(prompt, fence("POST", text), ListedOpportunities)
    items = []
    for item in result.opportunities[:MAX_LISTED]:
        item.deadline_parsed = fix_year(item.deadline_raw, item.deadline_parsed, published)
        if item.type == "reminder":
            item.type = "other"
        items.append(item)
    return items


YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
PAST_GRACE = timedelta(days=60)  # a year-less date this far before publishing = just passed (same year)


def fix_year(deadline_raw: str | None, parsed: date | None, published: date) -> date | None:
    """The model sometimes puts a year-less deadline ("15-dekabr") in the wrong year (seen: 2027 for a
    post published 2026-12). If the raw text names no year, pick the year in code: the same day/month
    in the window [published - 60 days, published + ~10 months). A date shortly before publishing is
    one that just passed (stale repost -> filtered as closed), not one a year away."""
    if parsed is None or not deadline_raw or YEAR.search(deadline_raw):
        return parsed
    for year in (published.year - 1, published.year, published.year + 1):
        try:
            candidate = parsed.replace(year=year)
        except ValueError:  # 29 Feb in a non-leap year
            candidate = parsed.replace(year=year, day=28)
        if published - PAST_GRACE <= candidate < published - PAST_GRACE + timedelta(days=365):
            return candidate
    return parsed
