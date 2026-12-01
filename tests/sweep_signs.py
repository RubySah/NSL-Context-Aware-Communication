# tests/sweep_signs.py
"""Runs every one of the 52 signs alone (confidence 0.90) in each scene setting.

Usage (from the project root):
    python tests\\sweep_signs.py
Also writes tests\\sweep_results.csv for the report.
"""

import csv
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from run_intent_tests import build_fused           # noqa: E402  (same folder)
from src.intent.config import load_intent_config   # noqa: E402
from src.intent.knowledge import SIGNS             # noqa: E402
from src.intent.reasoner import IntentReasoner     # noqa: E402

SCENES = ["none", "medical", "education", "home", "street", "office"]
SHORT = {
    "EMERGENCY_HELP": "EMERG", "MEDICAL_COMPLAINT": "COMPL", "MEDICAL_CARE_REQUEST": "CARE",
    "GENERAL_HELP": "GHELP", "ASK_INFORMATION": "ASK", "MOVEMENT_DIRECTION": "MOVE",
    "BASIC_NEED": "NEED", "ACTIVITY": "ACT", "EXPRESS_STATE": "STATE", "GREETING": "GREET",
    "ANSWER_YES_NO": "YESNO", "UNCLEAR": "--",
}


def cell(config, sign, scene):
    turn = {"words": [[sign, 0.90]], "scene": scene}
    result = IntentReasoner(config).reason(build_fused(turn), now=0.0, strict=True)
    label = SHORT[result["intent"]]
    return label + ("?" if result["needs_confirmation"] and result["intent"] != "UNCLEAR" else "")


def main():
    logging.getLogger("src.intent.reasoner").setLevel(logging.ERROR)
    config = load_intent_config()
    rows = []

    print(f"{'Sign':<15}{'str':<5}" + "".join(f"{s:<11}" for s in SCENES))
    print("-" * (20 + 11 * len(SCENES)))
    for sign, info in SIGNS.items():
        cells = [cell(config, sign, scene) for scene in SCENES]
        rows.append([sign, info["strength"]] + cells)
        print(f"{sign:<15}{info['strength']:<5}" + "".join(f"{c:<11}" for c in cells))

    out = ROOT / "tests" / "sweep_results.csv"
    with out.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["sign", "strength"] + SCENES)
        writer.writerows(rows)

    print("\n'?' = asks for confirmation.  '--' = UNCLEAR.")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()