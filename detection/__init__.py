"""Detection pipeline: two independent signals, combined into one score.

  llm_signal        semantic / holistic (Groq)
  stylometry_signal structural / statistical (pure Python)
  scoring           weighted combine + asymmetric thresholds + confidence
  labels            reader-facing transparency label

The public entry point is `classify(text)`.
"""

from . import llm_signal, stylometry_signal, scoring, labels

# Below this many words, stylometry is unreliable; nudge toward uncertainty.
MIN_RELIABLE_WORDS = 40


def classify(text: str) -> dict:
    """Run both signals and return the full assessment plus the label."""
    sty = stylometry_signal.score(text)
    llm = llm_signal.score(text)

    combined = scoring.combine(llm, sty)

    word_count = sty["features"]["word_count"]
    if word_count < MIN_RELIABLE_WORDS:
        # Short text: pull toward uncertain and record why.
        al = combined["ai_likelihood"]
        al = 0.5 + (al - 0.5) * 0.5
        combined["ai_likelihood"] = round(al, 3)
        if al >= scoring.AI_THRESHOLD:
            combined["attribution"] = "likely_ai"
        elif al <= scoring.HUMAN_THRESHOLD:
            combined["attribution"] = "likely_human"
        else:
            combined["attribution"] = "uncertain"
        combined["confidence"] = round(max(al, 1 - al), 3)
        combined["notes"] = combined["notes"] + [
            f"short text ({word_count} words); confidence reduced"
        ]

    label = labels.build_label(
        combined["attribution"], combined["confidence"], combined["ai_likelihood"]
    )
    combined["label"] = label
    combined["features"] = sty["features"]
    combined["llm_error"] = llm.get("error")
    return combined
