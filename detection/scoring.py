"""Ensemble confidence scoring: combine N signals into one calibrated number.

The ensemble (see README "Ensemble detection"):

  signal       weight   property measured
  llm          0.50     semantic / holistic (Groq)
  stylometry   0.25     structural rhythm (sentence variance, contractions)
  lexical      0.25     vocabulary and phraseology (cliches, connectives)

Weighting and conflict resolution:

1. Weighted vote. ai_likelihood starts as the weighted mean of every available
   signal's p_ai, weights renormalized over whichever signals returned a value.
   The LLM carries the most weight because it reasons about meaning; the two
   heuristics split the rest.

2. Conflict resolution by spread. `spread` is the gap between the highest and
   lowest signal. When signals conflict, agreement (1 - spread) is low and the
   combined score is pulled toward 0.5, so a 0.9/0.1 split does not average into
   a confident-looking 0.5 but instead reports honest uncertainty.

3. Evidence volume. Fewer available signals means a smaller availability factor,
   which shrinks the score further toward 0.5. One signal alone can never reach
   high confidence.

4. Asymmetric thresholds. ai_likelihood >= 0.75 -> likely_ai (strong evidence
   required to accuse), <= 0.35 -> likely_human, else uncertain. Falsely calling
   a human "AI" is the costly error, so the bar to accuse is high and the
   uncertain band is wide.

5. confidence = max(ai_likelihood, 1 - ai_likelihood): distance from a coin
   flip, range 0.5 to 1.0. This is what makes the label vary by certainty.
"""

DEFAULT_WEIGHTS = {"llm": 0.50, "stylometry": 0.25, "lexical": 0.25}

AI_THRESHOLD = 0.75
HUMAN_THRESHOLD = 0.35

AVAILABILITY_FACTOR = {0: 0.0, 1: 0.6, 2: 0.92, 3: 1.0}


def _availability_factor(n: int) -> float:
    return AVAILABILITY_FACTOR.get(n, 1.0)


def combine(signals: dict, weights: dict = None) -> dict:
    """Combine a dict of signal results into one assessment.

    `signals` maps a signal name to its result dict ({p_ai, available, ...}).
    `weights` overrides DEFAULT_WEIGHTS (used by the multi-modal path).
    """
    weights = weights or DEFAULT_WEIGHTS
    available = {
        name: res
        for name, res in signals.items()
        if res.get("available") and res.get("p_ai") is not None
    }
    notes = []
    signals_used = list(available.keys())

    if not available:
        ai_likelihood = 0.5
        notes.append("no signals available")
    else:
        total_w = sum(weights.get(n, 0.25) for n in available)
        weighted_mean = sum(
            weights.get(n, 0.25) * res["p_ai"] for n, res in available.items()
        ) / total_w

        ps = [res["p_ai"] for res in available.values()]
        spread = max(ps) - min(ps)
        agreement = 1.0 - spread  # 1 = signals identical, 0 = fully opposed
        af = _availability_factor(len(available))
        shrink = af * (0.6 + 0.4 * agreement)
        ai_likelihood = 0.5 + (weighted_mean - 0.5) * shrink

        if spread >= 0.5:
            notes.append("signals conflict sharply; confidence reduced")
        if len(available) < 3:
            notes.append(f"{len(available)} of 3 signals available")

    ai_likelihood = max(0.0, min(1.0, ai_likelihood))

    if ai_likelihood >= AI_THRESHOLD:
        attribution = "likely_ai"
    elif ai_likelihood <= HUMAN_THRESHOLD:
        attribution = "likely_human"
    else:
        attribution = "uncertain"

    confidence = max(ai_likelihood, 1.0 - ai_likelihood)

    # Per-signal scores for the response and audit log.
    per_signal = {n: res.get("p_ai") for n, res in signals.items()}

    collected_notes = list(notes)
    for res in available.values():
        collected_notes.extend(res.get("notes", []))

    return {
        "attribution": attribution,
        "ai_likelihood": round(ai_likelihood, 3),
        "confidence": round(confidence, 3),
        "signal_scores": {k: (round(v, 3) if v is not None else None)
                          for k, v in per_signal.items()},
        "signals_used": signals_used,
        "notes": collected_notes,
    }
