"""Exercise the ensemble on labelled sample inputs.

Run from the repo root:  python tests/run_examples.py

With GROQ_API_KEY set, this uses all three signals. Without it, the LLM signal
reports unavailable and you see the two pure-Python signals (stylometry +
lexical). Use the printed numbers to populate the confidence-scoring examples in
the README.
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


def fmt(v):
    return "n/a" if v is None else f"{v:.2f}"


def main():
    key_state = "set" if os.environ.get("GROQ_API_KEY") else "NOT set (2-signal mode)"
    print(f"GROQ_API_KEY: {key_state}\n")
    print(f"{'label':<30} {'truth':<6} {'attribution':<14} {'ai_like':<8} "
          f"{'conf':<6} {'llm':<5} {'sty':<5} {'lex':<5}")
    print("-" * 90)
    for name, truth, text in SAMPLES:
        r = detection.classify(text)
        s = r["signal_scores"]
        print(f"{name:<30} {truth:<6} {r['attribution']:<14} "
              f"{r['ai_likelihood']:<8.3f} {r['confidence']:<6.2f} "
              f"{fmt(s.get('llm')):<5} {fmt(s.get('stylometry')):<5} "
              f"{fmt(s.get('lexical')):<5}")
    print()
    print("Example label (clearly-AI sample):")
    print(" ", detection.classify(SAMPLES[0][2])["label"]["text"])

    print("\nMulti-modal example (image metadata, generator field):")
    img = detection.classify(
        content_type="image",
        caption="A serene mountain lake at sunrise.",
        metadata={"generator": "Midjourney v6", "prompt": "serene mountain lake"},
    )
    print(f"  attribution={img['attribution']} ai_like={img['ai_likelihood']} "
          f"conf={img['confidence']} scores={img['signal_scores']}")


if __name__ == "__main__":
    main()
