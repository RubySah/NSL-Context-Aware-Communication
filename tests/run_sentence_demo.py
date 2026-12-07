# tests/run_sentence_demo.py
"""Runs intent reasoning + sentence generation on every case in tests/intent_cases.json.
No camera needed.

Usage (from the project root):
    python tests\\run_sentence_demo.py
"""

import json
import logging
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from run_intent_tests import CASES_PATH, run_case      # noqa: E402
from src.intent.config import load_intent_config      # noqa: E402
from src.response.generator import SentenceGenerator  # noqa: E402


def main():
    logging.getLogger("src.intent.reasoner").setLevel(logging.ERROR)
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    config = load_intent_config()
    generator = SentenceGenerator()

    sources, fallbacks, different = Counter(), [], []

    for case in cases:
        result = run_case(config, case)
        out = generator.generate(result)
        sources[out["source"]] += 1

        print(f"{case['id']:<30}{result['intent']:<22}{out['source']:<10}{out['text']}")
        if out["source"] == "template" and out["problems"]:
            fallbacks.append((case["id"], out))
        if out["source"] == "t5" and out["text"] != out["template"]:
            different.append((case["id"], out))

    print("\n" + "=" * 70)
    print("Sentence source:", dict(sources))

    print(f"\nT5 wrote something different from the template ({len(different)}):")
    for name, out in different:
        print(f"  {name}\n    template: {out['template']}\n    t5:       {out['text']}")

    print(f"\nFell back to the template because a check failed ({len(fallbacks)}):")
    for name, out in fallbacks:
        print(f"  {name}: {out['problems']}\n    input: {out['input']}\n    t5:    {out['t5']}\n"
              f"    used:  {out['text']}")


if __name__ == "__main__":
    main()