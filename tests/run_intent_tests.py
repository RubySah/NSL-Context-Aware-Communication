# tests/run_intent_tests.py
"""Runs every case in tests/intent_cases.json through the intent reasoner.

Usage (from the project root):
    python tests\\run_intent_tests.py          show failures and a summary
    python tests\\run_intent_tests.py --all    also list every passing case
"""

import json
import logging
import sys
from collections import OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.intent.config import load_intent_config   # noqa: E402
from src.intent.knowledge import INTENTS           # noqa: E402
from src.intent.reasoner import IntentReasoner     # noqa: E402

CASES_PATH = ROOT / "tests" / "intent_cases.json"

# Short scene codes in the cases file -> (domain, reliable), as in the friend's fusion output.
SCENES = {
    "none": (None, False),
    "medical": ("medical", True),
    "education": ("education", True),
    "home": ("general", True),
    "street": ("emergency", True),
    "office": ("information", True),
    "education_unreliable": ("education", False),
}


def level_for(lowest):
    return "high" if lowest >= 0.80 else "medium" if lowest >= 0.60 else "low"


# Builds the fused dict the friend's TaskFusion would produce (only the fields we read).
def build_fused(turn):
    if "raw_fused" in turn:
        return turn["raw_fused"]

    words = turn.get("words", [])
    domain, reliable = SCENES[turn.get("scene", "none")]
    lowest = min((conf for _, conf in words), default=0.0)
    return {
        "gesture": {"words": [{"word": w, "confidence": c, "alternatives": []} for w, c in words],
                    "level": level_for(lowest)},
        "context": {"domain": domain, "reliable": reliable},
    }


# Problems in the cases file itself (typos in intent names, scene codes, duplicate ids).
def check_cases(cases):
    problems, seen = [], set()
    for case in cases:
        name = case.get("id", "(no id)")
        if name in seen:
            problems.append(f"{name}: duplicate id")
        seen.add(name)

        expect = case.get("expect", {})
        if expect.get("intent") not in INTENTS:
            problems.append(f"{name}: unknown intent {expect.get('intent')!r}")
        if not isinstance(expect.get("confirm"), bool):
            problems.append(f"{name}: expect.confirm must be true or false")
        if "group" not in case:
            problems.append(f"{name}: missing group")

        for turn in list(case.get("history", [])) + [case]:
            if turn.get("scene", "none") not in SCENES:
                problems.append(f"{name}: unknown scene {turn.get('scene')!r}")
    return problems


# Fresh reasoner per case; earlier turns fill the memory, then the case itself is judged.
def run_case(config, case):
    reasoner = IntentReasoner(config)
    for turn in case.get("history", []):
        reasoner.reason(build_fused(turn), now=float(turn.get("t", 0)), strict=True)
    return reasoner.reason(build_fused(case), now=float(case.get("t", 0)), strict=True)


def compare(result, expect):
    checks = [("intent", result["intent"], expect["intent"]),
              ("needs_confirmation", result["needs_confirmation"], expect["confirm"])]
    if "sentence" in expect:
        checks.append(("sentence", result["sentence"], expect["sentence"]))
    if "answer" in expect:
        checks.append(("answer", result["answer"], expect["answer"]))
    if "reply_to" in expect:
        linked = result["in_reply_to"]["intent"] if result["in_reply_to"] else None
        checks.append(("in_reply_to", linked, expect["reply_to"]))
    if "words" in expect:
        checks.append(("words", result["words"], expect["words"]))

    return [f"{name}: expected {wanted!r}, got {got!r}"
            for name, got, wanted in checks if got != wanted]


def main():
    show_all = "--all" in sys.argv
    logging.getLogger("src.intent.reasoner").setLevel(logging.ERROR)   # hide unknown-word warnings

    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    problems = check_cases(cases)
    if problems:
        print("The cases file has errors:")
        for problem in problems:
            print(f"  - {problem}")
        sys.exit(2)

    config = load_intent_config()
    groups = OrderedDict()
    total_failed = 0

    for case in cases:
        try:
            result = run_case(config, case)
            problems = compare(result, case["expect"])
        except Exception as error:
            result, problems = None, [f"crashed: {error!r}"]

        stats = groups.setdefault(case["group"], [0, 0])
        stats[1] += 1

        if not problems:
            stats[0] += 1
            if show_all:
                print(f"PASS  {case['id']}")
            continue

        total_failed += 1
        print(f"\nFAIL  {case['id']}  ({case.get('note', '')})")
        for problem in problems:
            print(f"        {problem}")
        if result:
            print(f"        scores: {result['scores']}")
            for line in result["reason"]:
                print(f"          . {line}")

    print(f"\n{'Group':<24}{'passed':>10}")
    print("-" * 34)
    for name, (passed, count) in groups.items():
        print(f"{name:<24}{passed:>5} / {count:<3}")
    print("-" * 34)
    passed_total = sum(p for p, _ in groups.values())
    count_total = sum(c for _, c in groups.values())
    print(f"{'TOTAL':<24}{passed_total:>5} / {count_total:<3}")

    sys.exit(1 if total_failed else 0)


if __name__ == "__main__":
    main()