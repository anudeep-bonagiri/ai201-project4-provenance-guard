"""Signal 3: lexical and phraseology heuristics (vocabulary distribution).

This is the third member of the ensemble. It is distinct from the stylometry
signal, which measures rhythm (sentence-length variance, contractions, comma
density). This signal looks at *word choice*: the cliche transition phrases and
formal connectives that current models overuse, repeated sentence openers, and
informal residue (slang, lowercase sentence starts, emphatic punctuation) that
points to a person.

What it measures: density of known AI-favored phrases ("it is important to
note", "furthermore", "paradigm shift"), formal connective rate, sentence-opener
repetition, and human informality markers.

Why it is distinct: rhythm and vocabulary can disagree. A human writing in
short, even sentences (AI-like rhythm) still avoids the cliche register; an AI
paragraph with varied sentence lengths (human-like rhythm) still reaches for the
same connectives. Measuring both catches cases either alone would miss.

What it misses: it is a surface lexical filter. It is defeated by a model
prompted to avoid cliches, and it can over-penalize formal human writers who
legitimately use connectives. It says nothing about meaning.

Output: {p_ai, available, features, notes}. Pure Python.
"""

import re

AI_CLICHES = (
    "it is important to note", "it is worth noting", "it is essential to",
    "paradigm shift", "delve into", "navigate the complexities",
    "plays a crucial role", "plays a vital role", "plays a significant role",
    "in today's world", "in conclusion", "a testament to", "ever-evolving",
    "transformative", "leverage", "robust framework", "seamless", "underscore",
    "stakeholders", "holistic", "multifaceted", "in the realm of",
    "it is equally essential", "responsible deployment",
)
FORMAL_CONNECTIVES = (
    "however", "furthermore", "moreover", "additionally", "consequently",
    "therefore", "thus", "nevertheless", "hence", "accordingly",
)
HUMAN_MARKERS = (
    "lol", "honestly", "tbh", "idk", "gonna", "wanna", "kinda", "sorta",
    "ugh", "meh", "yeah", "nah", "anyway", "whatever",
)
WORD_RE = re.compile(r"[A-Za-z']+")
SENT_SPLIT_RE = re.compile(r"[.!?]+")


def _clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def extract_features(text: str) -> dict:
    lower = text.lower()
    words = WORD_RE.findall(text)
    word_count = max(len(words), 1)

    cliche_hits = sum(lower.count(p) for p in AI_CLICHES)
    connective_hits = sum(
        len(re.findall(rf"\b{re.escape(c)}\b", lower)) for c in FORMAL_CONNECTIVES
    )
    connective_rate = connective_hits / word_count * 100
    human_hits = sum(lower.count(m) for m in HUMAN_MARKERS)

    sentences = [s.strip() for s in SENT_SPLIT_RE.split(text) if s.strip()]
    lowercase_starts = sum(1 for s in sentences if s[:1].islower())
    lowercase_start_ratio = lowercase_starts / max(len(sentences), 1)

    emphatic = len(re.findall(r"[!?]{1,}", text)) + len(re.findall(r"\.\.\.", text))

    return {
        "ai_cliche_hits": cliche_hits,
        "formal_connective_hits": connective_hits,
        "formal_connective_rate_per_100w": round(connective_rate, 2),
        "human_marker_hits": human_hits,
        "lowercase_sentence_start_ratio": round(lowercase_start_ratio, 2),
        "emphatic_punctuation": emphatic,
    }


def score(text: str) -> dict:
    f = extract_features(text)
    p = 0.5
    notes = []

    if f["ai_cliche_hits"] >= 1:
        bump = min(f["ai_cliche_hits"] * 0.15, 0.42)
        p += bump
        notes.append(f"{f['ai_cliche_hits']} AI-favored phrase(s)")

    if f["formal_connective_rate_per_100w"] >= 2.0:
        p += 0.12
        notes.append("dense formal connectives")
    elif f["formal_connective_hits"] >= 1:
        p += 0.05

    if f["human_marker_hits"] >= 2:
        p -= 0.20
        notes.append("multiple informal markers")
    elif f["human_marker_hits"] == 1:
        p -= 0.10

    if f["lowercase_sentence_start_ratio"] >= 0.5:
        p -= 0.18
        notes.append("frequent lowercase sentence starts (casual)")

    if f["emphatic_punctuation"] >= 2:
        p -= 0.08

    return {"p_ai": round(_clamp(p), 3), "available": True, "features": f, "notes": notes}
