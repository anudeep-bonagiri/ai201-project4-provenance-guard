"""Exercise the detection pipeline on labelled sample inputs.

Run from the repo root:  python tests/run_examples.py

With GROQ_API_KEY set, this uses the full two-signal pipeline. Without it,
the LLM signal reports unavailable and you see the stylometry-only fallback
(scores shrink toward 0.5 and confidence is lower, by design). Use the
printed numbers to populate the confidence-scoring examples in the README.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import detection

SAMPLES = [
    ("clearly AI-generated", "ai",
     "Artificial intelligence represents a transformative paradigm shift in "
     "modern society. It is important to note that while the benefits of AI "
     "are numerous, it is equally essential to consider the ethical "
     "implications. Furthermore, stakeholders across various sectors must "
     "collaborate to ensure responsible deployment."),
    ("clearly human-written", "human",
     "ok so i finally tried that new ramen place downtown and honestly? "
     "underwhelming. the broth was fine but they put WAY too much sodium in "
     "it and i was thirsty for like three hours after. my friend got the "
     "spicy version and said it was better. probably won't go back unless "
     "someone drags me there"),
    ("borderline: formal human", "human",
     "The relationship between monetary policy and asset price inflation has "
     "been extensively studied in the literature. Central banks face a "
     "fundamental tension between their mandate for price stability and the "
     "unintended consequences of prolonged low interest rates on equity and "
     "real estate valuations."),
    ("borderline: lightly edited AI", "ai",
     "I've been thinking a lot about remote work lately. There are genuine "
     "tradeoffs, flexibility and no commute on one side, isolation and "
     "blurred work-life boundaries on the other. Studies show productivity "
     "varies widely by individual and role type."),
]


def main():
    key_state = "set" if os.environ.get("GROQ_API_KEY") else "NOT set (fallback mode)"
    print(f"GROQ_API_KEY: {key_state}\n")
    print(f"{'label':<30} {'truth':<6} {'attribution':<14} {'ai_like':<8} "
          f"{'conf':<6} {'llm':<6} {'sty':<6}")
    print("-" * 84)
    for name, truth, text in SAMPLES:
        r = detection.classify(text)
        llm = "n/a" if r["llm_score"] is None else f"{r['llm_score']:.2f}"
        print(f"{name:<30} {truth:<6} {r['attribution']:<14} "
              f"{r['ai_likelihood']:<8.3f} {r['confidence']:<6.2f} "
              f"{llm:<6} {r['stylometry_score']:<6.2f}")
    print()
    # Show one full label so you can eyeball the reader-facing text.
    sample = detection.classify(SAMPLES[0][2])
    print("Example label for the clearly-AI sample:")
    print(" ", sample["label"]["text"])


if __name__ == "__main__":
    main()
