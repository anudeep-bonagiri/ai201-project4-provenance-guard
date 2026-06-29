"""Confidence scoring: combine the two signals into one calibrated number.

Design decisions (the why is in the README):

1. Both signals produce p_ai in [0, 1]. We combine them with a weighted
   average, trusting the LLM more (0.65) than stylometry (0.35) because the
   LLM reasons holistically while stylometry is a noisier proxy.

2. Disagreement shrink. When the two signals conflict, the combined score is
   pulled toward 0.5 (more uncertain). Conflicting evidence should lower
   confidence, not average into false certainty.

3. Asymmetric thresholds. Calling a human's work "AI" is the costly error on
   a writing platform, so we require strong evidence (ai_likelihood >= 0.75)
   to say "likely AI," clear evidence (<= 0.35) to say "likely human," and
   leave a wide "uncertain" band in between that defaults to the benefit of
   the doubt.

4. confidence = max(ai_likelihood, 1 - ai_likelihood): how far the evidence
   sits from a coin flip. Range [0.5, 1.0]. A 0.51 result is barely better
   than a guess and lands in "uncertain"; a 0.95 is decisive. This is the
   field that makes the label vary by certainty rather than flipping at 0.5.

5. Fallback. If the LLM signal is unavailable, we score on stylometry alone
   and shrink toward 0.5 by a fixed factor, because one structural signal is
   weak evidence on its own.
"""

W_LLM = 0.65
W_STY = 0.35

AI_THRESHOLD = 0.75
HUMAN_THRESHOLD = 0.35

SOLO_SIGNAL_SHRINK = 0.6  # applied when only stylometry is available


def _shrink_toward_half(p: float, factor: float) -> float:
    return 0.5 + (p - 0.5) * factor


def combine(llm: dict, sty: dict) -> dict:
    """Return the combined assessment dict."""
    llm_p = llm.get("p_ai")
    sty_p = sty.get("p_ai")
    signals_used = []
    notes = []

    if llm.get("available") and sty.get("available"):
        signals_used = ["llm", "stylometry"]
        raw = W_LLM * llm_p + W_STY * sty_p
        agreement = 1.0 - abs(llm_p - sty_p)  # 1 = identical, 0 = opposite
        shrink = 0.6 + 0.4 * agreement  # disagreement pulls toward 0.5
        ai_likelihood = _shrink_toward_half(raw, shrink)
        if agreement < 0.5:
            notes.append("signals disagree; score pulled toward uncertain")
    elif sty.get("available"):
        signals_used = ["stylometry"]
        ai_likelihood = _shrink_toward_half(sty_p, SOLO_SIGNAL_SHRINK)
        notes.append("LLM signal unavailable; stylometry only, low confidence")
    elif llm.get("available"):
        signals_used = ["llm"]
        ai_likelihood = _shrink_toward_half(llm_p, SOLO_SIGNAL_SHRINK)
        notes.append("stylometry unavailable; LLM only")
    else:
        signals_used = []
        ai_likelihood = 0.5
        notes.append("no signals available")

    ai_likelihood = max(0.0, min(1.0, ai_likelihood))

    if ai_likelihood >= AI_THRESHOLD:
        attribution = "likely_ai"
    elif ai_likelihood <= HUMAN_THRESHOLD:
        attribution = "likely_human"
    else:
        attribution = "uncertain"

    confidence = max(ai_likelihood, 1.0 - ai_likelihood)

    return {
        "attribution": attribution,
        "ai_likelihood": round(ai_likelihood, 3),
        "confidence": round(confidence, 3),
        "llm_score": round(llm_p, 3) if llm_p is not None else None,
        "stylometry_score": round(sty_p, 3) if sty_p is not None else None,
        "signals_used": signals_used,
        "notes": notes + sty.get("notes", []),
        "llm_reasoning": llm.get("reasoning"),
    }
