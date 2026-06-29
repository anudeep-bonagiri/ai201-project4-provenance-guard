"""Detection pipeline: a three-signal ensemble, combined into one score.

  llm_signal        semantic / holistic (Groq)
  stylometry_signal structural rhythm (pure Python)
  lexical_signal    vocabulary and phraseology (pure Python)
  metadata_signal   provenance metadata, for non-text content (pure Python)
  scoring           weighted ensemble vote + conflict resolution + thresholds
  labels            reader-facing transparency labels

Public entry point: `classify(text, content_type, metadata, caption)`.

Text submissions use the three text signals. Image submissions use the
provenance-metadata signal plus lexical analysis of the caption, since the
service does not process pixels (see README "Multi-modal support").
"""

from . import (
    llm_signal,
    stylometry_signal,
    lexical_signal,
    metadata_signal,
    scoring,
    labels,
)

# Below this many words, the text heuristics are unreliable; nudge to uncertain.
MIN_RELIABLE_WORDS = 40


def _apply_short_text_rule(combined: dict, word_count: int) -> dict:
    if word_count >= MIN_RELIABLE_WORDS:
        return combined
    al = 0.5 + (combined["ai_likelihood"] - 0.5) * 0.5
    al = max(0.0, min(1.0, al))
    if al >= scoring.AI_THRESHOLD:
        combined["attribution"] = "likely_ai"
    elif al <= scoring.HUMAN_THRESHOLD:
        combined["attribution"] = "likely_human"
    else:
        combined["attribution"] = "uncertain"
    combined["ai_likelihood"] = round(al, 3)
    combined["confidence"] = round(max(al, 1 - al), 3)
    combined["notes"] = combined["notes"] + [
        f"short content ({word_count} words); confidence reduced"
    ]
    return combined


def _finish(combined: dict, extra: dict) -> dict:
    label = labels.build_label(
        combined["attribution"], combined["confidence"], combined["ai_likelihood"],
        content_type=extra.get("content_type", "text"),
    )
    combined["label"] = label
    combined.update(extra)
    return combined


def classify(text: str = "", content_type: str = "text",
             metadata: dict = None, caption: str = "") -> dict:
    """Run the ensemble appropriate to the content type and return the label."""
    content_type = (content_type or "text").lower()

    if content_type in ("image", "image_metadata", "multimodal"):
        cap = (caption or text or "").strip()
        md_res = metadata_signal.score(metadata or {})
        lex_res = lexical_signal.score(cap) if cap else {"p_ai": None, "available": False}
        combined = scoring.combine(
            {"metadata": md_res, "lexical": lex_res},
            weights={"metadata": 0.7, "lexical": 0.3},
        )
        word_count = len(lexical_signal.WORD_RE.findall(cap))
        return _finish(combined, {
            "content_type": "image",
            "signal_details": {"metadata": md_res, "lexical": lex_res},
            "caption_word_count": word_count,
        })

    # Default: text.
    sty = stylometry_signal.score(text)
    lex = lexical_signal.score(text)
    llm = llm_signal.score(text)
    combined = scoring.combine({"llm": llm, "stylometry": sty, "lexical": lex})

    word_count = sty["features"]["word_count"]
    combined = _apply_short_text_rule(combined, word_count)

    return _finish(combined, {
        "content_type": "text",
        "signal_details": {"llm": llm, "stylometry": sty, "lexical": lex},
        "stylometry_features": sty["features"],
        "lexical_features": lex["features"],
        "llm_reasoning": llm.get("reasoning"),
        "llm_error": llm.get("error"),
    })
