"""Semantic search: rank already-filtered opportunities by meaning, not exact words.

An English query ("machine learning") finds posts that say "ML", or are written in Uzbek/Russian,
because both sides become embedding vectors (gemini-embedding-001, multilingual) compared by cosine
similarity. Embeddings are computed lazily: only for candidates that don't have one yet, in batches.
"""
import math
from array import array

import db
from config import GEMINI_EMBED_MODEL
from gemini import embed_texts

# Measured on this model: related query/post pairs ~0.75, unrelated ~0.45-0.5.
SIM_FLOOR = 0.6   # never return a semantic-only match below this
SIM_BAND = 0.12   # ...nor one far below the best match for this query
KEYWORD_BONUS = 0.1
SCORE_WEIGHT = 0.1  # small tie-breaker: the user's relevance score (0-100) * this / 100


def embedding_text(opp: dict) -> str:
    """What gets embedded for a post: its meaning-bearing fields."""
    parts = [opp.get("title"), opp.get("type"), opp.get("summary"),
             ", ".join(opp.get("eligible_fields") or []), ", ".join(opp.get("benefits") or []),
             opp.get("eligibility_requirements")]
    return "\n".join(p for p in parts if p)


def _normalise(vector: list[float]) -> array:
    norm = math.sqrt(sum(x * x for x in vector)) or 1.0
    return array("f", (x / norm for x in vector))


def _from_blob(blob: bytes) -> array:
    vec = array("f")
    vec.frombytes(blob)
    return vec


async def ensure_embeddings(ids: list[int]) -> None:
    """Embed the posts among `ids` that have no embedding for the current model yet."""
    missing = await db.opportunities_without_embedding(ids, GEMINI_EMBED_MODEL)
    if not missing:
        return
    vectors = await embed_texts([embedding_text(o) for o in missing], "RETRIEVAL_DOCUMENT")
    await db.store_embeddings(GEMINI_EMBED_MODEL,
                              {o["id"]: _normalise(v).tobytes() for o, v in zip(missing, vectors)})


def _keyword_hit(opp: dict, terms: list[str]) -> bool:
    text = " ".join(str(opp.get(k) or "") for k in
                    ("title", "summary", "type", "eligible_fields", "benefits", "eligibility_requirements")).lower()
    return any(term in text for term in terms)


async def rank(query: str, candidates: list[dict], limit: int = 5) -> list[dict]:
    """Best matches for `query` among `candidates` (rows from db.search_opportunities with no keyword
    filter). Keeps keyword hits, plus semantic matches that are close enough (SIM_FLOOR / SIM_BAND).
    Each result gets `similarity`. Raises if the embedding API fails: callers fall back to keywords."""
    if not candidates:
        return []
    ids = [c["id"] for c in candidates]
    await ensure_embeddings(ids)
    query_vec = _normalise((await embed_texts([query], "RETRIEVAL_QUERY"))[0])
    stored = await db.load_embeddings(ids, GEMINI_EMBED_MODEL)
    terms = db.search_terms(query)

    scored = []
    for c in candidates:
        sim = sum(a * b for a, b in zip(query_vec, _from_blob(stored[c["id"]]))) if c["id"] in stored else 0.0
        scored.append((c, sim, _keyword_hit(c, terms)))
    best = max(sim for _, sim, _ in scored)
    keep = [(c, sim, kw) for c, sim, kw in scored if kw or (sim >= SIM_FLOOR and sim >= best - SIM_BAND)]
    keep.sort(key=lambda x: x[1] + KEYWORD_BONUS * x[2] + SCORE_WEIGHT * (x[0].get("relevance_score") or 0) / 100,
              reverse=True)
    return [{**c, "similarity": round(sim, 3)} for c, sim, _ in keep[:limit]]
