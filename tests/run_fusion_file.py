# tests/run_fusion_file.py
"""Runs the intent reasoner on one fusion_output.json file (no camera needed).

Usage (from the project root):
    python tests\\run_fusion_file.py                       uses data\\context\\fusion_output.json
    python tests\\run_fusion_file.py path\\to\\other.json
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.intent.config import load_intent_config   # noqa: E402
from src.intent.reasoner import IntentReasoner     # noqa: E402

DEFAULT_PATH = ROOT / "data" / "context" / "fusion_output.json"


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PATH
    if not path.exists():
        print(f"File not found: {path}")
        sys.exit(2)

    try:
        fused = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        print(f"Not valid JSON: {error}")
        sys.exit(2)

    gesture = fused.get("gesture") if isinstance(fused, dict) else None
    context = fused.get("context") if isinstance(fused, dict) else None
    entries = gesture.get("words", []) if isinstance(gesture, dict) else []
    words = ", ".join(f"{e.get('word')} ({e.get('confidence')})"
                      for e in entries if isinstance(e, dict))

    print(f"File:   {path}")
    print(f"Words:  {words or '(none)'}")
    if isinstance(context, dict):
        print(f"Scene:  {context.get('environment')} -> domain {context.get('domain')}, "
              f"reliable {context.get('reliable')}")

    result = IntentReasoner(load_intent_config()).reason(fused, strict=True)

    print("\nResult")
    print(f"  intent:       {result['intent']}  (urgency {result['urgency']})")
    print(f"  confidence:   {result['confidence']:.2f}")
    print(f"  confirm:      {result['needs_confirmation']}")
    print(f"  sentence:     {result['sentence']}")
    print(f"  asks:         {result['confirmation_question']}")
    print("  reasons:")
    for line in result["reason"]:
        print(f"     . {line}")


if __name__ == "__main__":
    main()