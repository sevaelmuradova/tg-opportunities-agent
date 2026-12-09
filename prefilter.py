"""Cheap pre-filter: skip posts that obviously aren't opportunities, before the extraction call.

Some channels are mostly blog-style chatter (measured: 97% and 93% non-opportunities in two of
them), and every such post cost a full Gemini extraction call. likely_opportunity() is pure Python:
a post is skipped only if it has NO opportunity word in English, Uzbek (Latin/Cyrillic) or Russian
AND no external link (a link-only post like "MIT Solve 👇 https://..." is kept; Telegram and social
links don't count, blog posts share those all the time).
Anything with one of those words goes to extraction exactly as before, where Gemini still decides
is_opportunity, so the filter can only remove calls, never add a wrong notification.

Deliberately no LLM yes/no pre-call: on the free tier the limit is requests, not tokens, so a
classifier call before every extraction would cost MORE requests than it saves.
"""
import re

from eligibility import links_in, useful_link

# Lowercase stems, matched as substrings (catches suffixes: "ro'yxatdan", "заявки", "applications").
KEYWORDS = (
    # English
    "apply", "applica", "deadline", "regist", "sign up", "signup", "scholarship", "grant", "fellowship",
    "internship", "intern ", "competition", "contest", "hackathon", "olympiad", "olympics", "program",
    "bootcamp", "summer school", "winter school", "course", "conference", "summit", "prize", "funded",
    "stipend", "vacanc", "hiring", "call for", "admission", "workshop", "challenge", "award", "opportunit",
    "enrol", "exchange", "volunteer", "mentorship", "accelerator", "incubator",
    # Uzbek (Latin)
    "ariza", "ro'yxat", "royxat", "muddat", "stipendiya", "tanlov", "musobaqa", "olimpiada", "amaliyot",
    "dastur", "qabul", "imkoniyat", "hakaton", "xakaton", "sovrin", "bepul", "kurs", "vakansiya", "ishtirok",
    "grand", "yozgi maktab", "almashinuv", "ko'ngilli", "tadbir",
    # Uzbek (Cyrillic)
    "ариза", "рўйхат", "муддат", "танлов", "мусобақа", "амалиёт", "дастур", "қабул", "имконият", "соврин",
    "бепул", "иштирок", "тадбир",
    # Russian
    "заявк", "регистрац", "дедлайн", "стипенд", "грант", "конкурс", "стажир", "олимпиад", "хакатон",
    "программ", "приём", "прием", "ваканси", "курс", "участ", "преми", "приз", "бесплатн", "отбор",
    "набор", "форум", "конференц", "волонт", "летн", "обучени",
)
APOSTROPHES = re.compile(r"[‘’ʻʼ`´]")


def likely_opportunity(text: str | None) -> bool:
    """False only when the post has none of the opportunity words and no external link: safe to skip
    extraction. Measured on 98 stored posts: 40 of 54 non-opportunities skipped, 0 of 44 opportunities."""
    normalised = APOSTROPHES.sub("'", (text or "").lower())
    return any(word in normalised for word in KEYWORDS) or any(useful_link(u) for u in links_in(text))
