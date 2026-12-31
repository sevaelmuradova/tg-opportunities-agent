"""Gemini function declarations for the agent's tools (OpenAPI-style schema, as Gemini expects).

user_id is deliberately NOT a parameter of any tool: the agent injects the real user_id in code,
so the model can never read or change another user's data.
"""
from typing import get_args

from models import OpportunityType, UserProfile

OPPORTUNITY_TYPES = list(get_args(OpportunityType))
PROFILE_FIELDS = list(UserProfile.model_fields)

OPPORTUNITY_ID = {
    "type": "INTEGER",
    "description": "The opportunity's ID. '#3', 'number 3' or 'opportunity 3' all mean 3.",
}

FUNCTION_DECLARATIONS = [
    {
        "name": "search_opportunities",
        "description": "Search stored opportunities by keyword, optionally filtered by type, source channel "
        "and minimum relevance score. Returns the top matches (5 with a topic, 10 without, unless `limit` says), best first, still "
        "open by default. 'Still open' / 'deadline not passed' is NOT a topic: it's the default, leave query "
        "empty for it. Use for "
        "'show me / find / any ... ?', 'summer programs I can still apply to', 'hackathons open now' and for "
        "'what's relevant from @SomeChannel?'.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "query": {
                    "type": "STRING",
                    "description": "The topic in a few English words; search is by meaning (finds posts in "
                    "any language that say it differently), e.g. 'machine learning research', 'startup "
                    "accelerator', 'essay competition'. Empty string to list the best matches regardless "
                    "of topic. Don't repeat the type here.",
                },
                "type": {
                    "type": "STRING",
                    "enum": OPPORTUNITY_TYPES,
                    "nullable": True,
                    "description": "Only this kind of opportunity; null for any kind.",
                },
                "channel": {
                    "type": "STRING",
                    "nullable": True,
                    "description": "Only posts from this Telegram channel, as its username, e.g. '@EduGrandsUz', "
                    "when the user names a channel ('@X', 't.me/X', 'X kanalidan'). Null for all channels. "
                    "With a channel and no topic, use an empty query.",
                },
                "limit": {
                    "type": "INTEGER",
                    "nullable": True,
                    "description": "How many to return, 1-15 (default: 5 with a topic, 10 without). Use 15 when the user wants all / "
                    "every / 'the ones that ...' rather than a few suggestions.",
                },
                "min_score": {
                    "type": "INTEGER",
                    "description": "Minimum relevance score 0-100 (default 50). Lower it if the user "
                    "asks for everything.",
                },
                "include_closed": {
                    "type": "BOOLEAN",
                    "nullable": True,
                    "description": "true only if the user asks for past/expired/closed ones too. Default "
                    "false: only opportunities whose deadline hasn't passed (or have none).",
                },
                "deadline_before": {
                    "type": "STRING",
                    "nullable": True,
                    "description": "Only posts whose deadline is on or before this date, as YYYY-MM-DD, when "
                    "the user gives a date or period: 'by Jan 10' / 'before the 10th' / '10-yanvargacha' / "
                    "'до 10 января' -> that date; 'this week' -> today + 6 days; 'this month' -> the month's "
                    "last day. Resolve the year from today's date (the next such date). Null otherwise.",
                },
                "deadline_after": {
                    "type": "STRING",
                    "nullable": True,
                    "description": "Only posts whose deadline is on or after this date (YYYY-MM-DD): 'after "
                    "Jan 10', 'in February' (with deadline_before = Feb's last day). Null otherwise.",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_saved",
        "description": "List the opportunities the user has saved that are still open (deadline not passed; "
        "closed ones are hidden and counted).",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "include_closed": {"type": "BOOLEAN", "nullable": True,
                                   "description": "true only if the user asks for past/expired/closed saved ones too."},
            },
        },
    },
    {
        "name": "get_deadlines",
        "description": "Upcoming deadlines of the user's SAVED opportunities within the next N days.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "days": {
                    "type": "INTEGER",
                    "description": "How many days ahead to look (default 7; 'this week' = 7, "
                    "'this month' = 30). Use 30 if the user doesn't give a period.",
                },
            },
        },
    },
    {
        "name": "get_opportunity_details",
        "description": "Full details of one opportunity: requirements, benefits, fee, link, deadline, AND how it "
        "was judged for the user (fit, eligibility, whether they were notified and why). Use it for 'tell me about "
        "#53' and for 'why didn't I get #53?' / 'why wasn't I notified about X?' / 'can I apply to #53?'.",
        "parameters": {
            "type": "OBJECT",
            "properties": {"opportunity_id": OPPORTUNITY_ID},
            "required": ["opportunity_id"],
        },
    },
    {
        "name": "save_opportunity",
        "description": "Save an opportunity for later (bookmark it).",
        "parameters": {
            "type": "OBJECT",
            "properties": {"opportunity_id": OPPORTUNITY_ID},
            "required": ["opportunity_id"],
        },
    },
    {
        "name": "dismiss_opportunity",
        "description": "Dismiss an opportunity the user is not interested in; it stops appearing in "
        "searches and saved lists.",
        "parameters": {
            "type": "OBJECT",
            "properties": {"opportunity_id": OPPORTUNITY_ID},
            "required": ["opportunity_id"],
        },
    },
    {
        "name": "mark_applied",
        "description": "The user says they applied to / submitted an opportunity. It leaves the saved list "
        "and gets no more deadline alerts.",
        "parameters": {
            "type": "OBJECT",
            "properties": {"opportunity_id": OPPORTUNITY_ID},
            "required": ["opportunity_id"],
        },
    },
    {
        "name": "set_reminder",
        "description": "Schedule a one-time reminder message on a given day: 'remind me about #26 on Friday', "
        "'remind me in 3 days to email the professor'. (Saved opportunities ALREADY get automatic deadline "
        "alerts 7, 3, 1 and 0 days before; use this only when the user asks for a reminder.)",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "date": {
                    "type": "STRING",
                    "description": "The day to send it, YYYY-MM-DD, computed from today's date in the system "
                    "prompt ('Friday' = the next Friday after today, 'tomorrow', 'in 3 days', '2 days before "
                    "the deadline'). Day only; it arrives in the morning.",
                },
                "opportunity_id": {**OPPORTUNITY_ID, "nullable": True,
                                   "description": "The opportunity it's about, if any ('it' = the #ID just discussed)."},
                "note": {
                    "type": "STRING",
                    "nullable": True,
                    "description": "What to remind about, short, in the user's language, e.g. 'submit the "
                    "essay'. Null if it's just about the opportunity.",
                },
            },
            "required": ["date"],
        },
    },
    {
        "name": "list_reminders",
        "description": "Show the user's scheduled (not yet sent) reminders.",
    },
    {
        "name": "cancel_reminder",
        "description": "Cancel a scheduled reminder by its reminder ID (call list_reminders first if the ID "
        "isn't known from this conversation).",
        "parameters": {
            "type": "OBJECT",
            "properties": {"reminder_id": {"type": "INTEGER", "description": "The reminder's ID."}},
            "required": ["reminder_id"],
        },
    },
    {
        "name": "set_digest",
        "description": "Change the weekly digest (a weekly message listing opportunities the user was notified "
        "about but hasn't decided on, and saved deadlines in the next 2 weeks; default: Sundays): turn it off "
        "or on, or move it to another day. 'stop the weekly digest', 'send the digest on Fridays'. With no "
        "arguments it returns the current setting.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "enabled": {"type": "BOOLEAN", "nullable": True,
                            "description": "false = turn off, true = turn on; null = leave as is."},
                "day": {"type": "STRING", "nullable": True,
                        "enum": ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"],
                        "description": "The weekday to send it on; null = leave as is."},
            },
        },
    },
    {
        "name": "pause_notifications",
        "description": "Pause or resume EVERYTHING the bot sends on its own (new-opportunity notifications, "
        "deadline alerts, reminders, weekly digest). 'stop sending for now', 'don't send anything until I say', "
        "'pause notifications until Monday', 'xabar yubormay tur', 'не присылай пока' -> paused true. "
        "'you can send again', 'resume', 'start sending' -> paused false (returns the matches found meanwhile). "
        "Only the weekly digest -> set_digest instead.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "paused": {"type": "BOOLEAN", "description": "true = pause, false = resume."},
                "until": {"type": "STRING", "nullable": True,
                          "description": "Only when the user names an end: the day it ends by itself, YYYY-MM-DD "
                          "(from today's date). null = until the user resumes."},
            },
            "required": ["paused"],
        },
    },
    {
        "name": "remember",
        "description": "Store a lasting fact about the user that ISN'T a profile field (profile fields go "
        "to update_profile): plans, constraints, preferences, history. Never for requests or commands "
        "(e.g. 'add this channel' is NOT a fact). One note per call; for two facts, call it twice. E.g. 'I already applied to Livops', "
        "'I can't travel before June', 'I prefer online programs', 'remember that I want to study in "
        "Korea'. It is used for future answers and for scoring new posts.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "note": {
                    "type": "STRING",
                    "description": "One short third-person sentence in English, self-contained, e.g. "
                    "'Already applied to Livops (#26)', 'Can't travel abroad before June 2027'. Resolve "
                    "relative dates to absolute ones.",
                },
            },
            "required": ["note"],
        },
    },
    {
        "name": "forget",
        "description": "Delete a stored memory note about the user ('forget that ...', 'forget note 12'). The "
        "notes and their IDs are listed in the system prompt. Only a note whose ID or meaning matches the "
        "request; if none matches, don't call this (use general_question: say no such note exists).",
        "parameters": {
            "type": "OBJECT",
            "properties": {"memory_id": {"type": "INTEGER", "description": "The note's ID."}},
            "required": ["memory_id"],
        },
    },
    {
        "name": "update_profile",
        "description": "Change the user's profile (current values are in the system prompt). Put EVERY change "
        "the message asks for into `changes` (e.g. fix one item and remove another = 2 changes). Pick the "
        "field that matches the meaning: test scores like IELTS/TOEFL belong to languages, not skills.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "changes": {
                    "type": "ARRAY",
                    "description": "One entry per change, applied in order.",
                    "items": {
                        "type": "OBJECT",
                        "properties": {
                            "field": {"type": "STRING", "enum": [*PROFILE_FIELDS, "memory_note"],
                                      "description": "A profile field, or 'memory_note' for a lasting fact or "
                                      "preference that isn't a profile field ('not interested in online "
                                      "courses'), one note per change, as a short English sentence."},
                            "value": {
                                "type": "STRING",
                                "description": "In English, e.g. 'forensics', 'Kazakhstan', '20'. For list fields, "
                                "comma-separated items; with mode 'set' the COMPLETE corrected list (keep the items "
                                "that stay). For max_application_fee a USD number or 'none' for no limit.",
                            },
                            "mode": {
                                "type": "STRING",
                                "enum": ["add", "remove", "set"],
                                "description": "List fields: 'add' (default) appends; 'remove' deletes the given "
                                "items; 'set' replaces the whole list (use it to correct an existing item). goals: "
                                "'add' appends to the current goals ('add to my goals'), 'set' replaces them ('my "
                                "goal is now...'). Other fields are always replaced.",
                            },
                        },
                        "required": ["field", "value"],
                    },
                },
            },
            "required": ["changes"],
        },
    },
    {
        "name": "general_question",
        "description": "Advice and explanations rather than a lookup or change of stored data: "
        "'what's good for gap year students?', 'what kind of opportunities suit me?', 'how do I write "
        "a motivation letter?', greetings. The answer uses the user's profile.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "question": {"type": "STRING", "description": "The user's question, as asked."},
            },
            "required": ["question"],
        },
    },
]
