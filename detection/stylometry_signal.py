"""Signal 2: stylometric heuristics (structural).

This signal measures statistical properties of the writing itself, with no
understanding of meaning. The intuition: generative models tend to produce
text that is rhythmically even and lexically "tidy," while human writing is
burstier and carries more informal residue (contractions, slang, uneven
sentence lengths).

What it measures (each feature nudges a probability up or down):
  burstiness        coefficient of variation of sentence length.
                    Low variation -> more AI-like.
  contractions      contractions per 100 words. More -> more human.
  informal markers  discourse fillers and slang (honestly, lol, gonna...).
                    Presence -> more human.
  comma density     commas per sentence. Very uniform, moderate values are
                    mildly AI-like; humans vary more.
  lexical formality mean word length. Consistently long words -> more AI-like.

What it cannot capture: meaning, factual coherence, or topic. It is fooled
by formal human writing (academic prose scores AI-like) and by AI output
that has been deliberately roughed up. It is also unreliable on very short
text, which is why the caller widens uncertainty under ~40 words.

Output: a dict with a probability `p_ai` in [0, 1] plus the raw features,
so the audit log and README can show exactly why the score landed where it did.
Pure Python, no third-party libraries.
"""

import re
from statistics import mean, pstdev

CONTRACTION_RE = re.compile(r"\b\w+'(t|s|re|ve|ll|d|m)\b", re.IGNORECASE)
INFORMAL_MARKERS = (
    "honestly", "ok", "okay", "lol", "idk", "tbh", "gonna", "wanna",
    "kinda", "sorta", "yeah", "nah", "like,", "i mean", "anyway",
    "basically", "literally", "ugh", "meh", "whatever",
)
WORD_RE = re.compile(r"[A-Za-z']+")
SENT_SPLIT_RE = re.compile(r"[.!?]+")


def _sentences(text: str):
    parts = [s.strip() for s in SENT_SPLIT_RE.split(text)]
    return [s for s in parts if s]


def extract_features(text: str) -> dict:
    words = WORD_RE.findall(text)
    word_count = len(words)
    sentences = _sentences(text)
    sent_count = max(len(sentences), 1)

    sent_lengths = [len(WORD_RE.findall(s)) for s in sentences] or [word_count]
    mean_len = mean(sent_lengths) if sent_lengths else 0.0
    std_len = pstdev(sent_lengths) if len(sent_lengths) > 1 else 0.0
    burstiness = (std_len / mean_len) if mean_len else 0.0

    lower = [w.lower() for w in words]
    unique = len(set(lower))
    ttr = (unique / word_count) if word_count else 0.0

    contractions = len(CONTRACTION_RE.findall(text))
    contraction_rate = (contractions / word_count * 100) if word_count else 0.0

    text_lower = text.lower()
    informal_hits = sum(text_lower.count(m) for m in INFORMAL_MARKERS)

    comma_density = text.count(",") / sent_count
    avg_word_len = mean(len(w) for w in words) if words else 0.0

    return {
        "word_count": word_count,
        "sentence_count": len(sentences),
        "mean_sentence_length": round(mean_len, 2),
        "sentence_length_stdev": round(std_len, 2),
        "burstiness": round(burstiness, 3),
        "type_token_ratio": round(ttr, 3),
        "contraction_rate_per_100w": round(contraction_rate, 2),
        "informal_marker_hits": informal_hits,
        "comma_density": round(comma_density, 2),
        "avg_word_length": round(avg_word_len, 2),
    }


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def score(text: str) -> dict:
    """Return {p_ai, available, features, notes} for the stylometry signal.

    Scoring starts neutral at 0.5 and each feature shifts it. Weights are
    deliberately modest so no single feature dominates; the combined effect
    is what matters. All thresholds are documented in the README.
    """
    f = extract_features(text)
    p = 0.5
    notes = []

    # Burstiness: human writing varies sentence length. Low CV reads AI-like.
    b = f["burstiness"]
    if b < 0.25:
        p += 0.20
        notes.append("very uniform sentence lengths (low burstiness)")
    elif b < 0.45:
        p += 0.08
    elif b > 0.70:
        p -= 0.18
        notes.append("highly variable sentence lengths (human-like burstiness)")
    elif b > 0.55:
        p -= 0.08

    # Contractions: humans contract more in most registers.
    cr = f["contraction_rate_per_100w"]
    if cr == 0 and f["word_count"] >= 40:
        p += 0.12
        notes.append("no contractions in a substantial passage")
    elif cr >= 2.0:
        p -= 0.15
        notes.append("frequent contractions")
    elif cr >= 0.8:
        p -= 0.07

    # Informal markers: slang and discourse fillers point to a person.
    if f["informal_marker_hits"] >= 2:
        p -= 0.16
        notes.append("multiple informal/discourse markers")
    elif f["informal_marker_hits"] == 1:
        p -= 0.06

    # Lexical formality: consistently long words read more machine-like.
    awl = f["avg_word_length"]
    if awl >= 5.3:
        p += 0.10
        notes.append("high average word length (formal register)")
    elif awl <= 3.9:
        p -= 0.06

    # Comma density: very tidy mid-range comma use is mildly AI-like.
    cd = f["comma_density"]
    if 1.0 <= cd <= 2.2 and b < 0.4:
        p += 0.05

    p = _clamp(p)
    return {
        "p_ai": round(p, 3),
        "available": True,
        "features": f,
        "notes": notes,
    }
