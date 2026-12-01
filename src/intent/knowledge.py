# src/intent/knowledge.py
"""Static knowledge for intent reasoning: intents, the 52 signs, and combination patterns.

Nothing here makes decisions. The reasoner reads these tables. Weights and thresholds
live in configs/intent.yaml, so tuning never needs a code change.
"""

import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]   # project root: src/intent/knowledge.py -> up 2
EXPECTED_SIGN_COUNT = 52

# ── Intents ──────────────────────────────────────────────────
UNCLEAR = "UNCLEAR"

# "domains": which scene/object domains support this intent (used by the context nudge).
# Empty set = no scene supports it, because "general" scenes tell us nothing.
INTENTS = {
    "EMERGENCY_HELP":       {"urgency": "critical", "domains": {"emergency", "medical"}},
    "MEDICAL_COMPLAINT":    {"urgency": "high",     "domains": {"medical"}},
    "MEDICAL_CARE_REQUEST": {"urgency": "high",     "domains": {"medical"}},
    "GENERAL_HELP":         {"urgency": "normal",   "domains": {"education"}},
    "ASK_INFORMATION":      {"urgency": "normal",   "domains": {"information"}},
    "MOVEMENT_DIRECTION":   {"urgency": "normal",   "domains": set()},
    "BASIC_NEED":           {"urgency": "normal",   "domains": set()},
    "ACTIVITY":             {"urgency": "low",      "domains": {"education"}},
    "EXPRESS_STATE":        {"urgency": "low",      "domains": set()},
    "GREETING":             {"urgency": "low",      "domains": set()},
    "ANSWER_YES_NO":        {"urgency": "low",      "domains": set()},
    UNCLEAR:                {"urgency": "none",     "domains": set()},
}

# GENERAL_HELP is never voted for by a sign. It is reached only through the Help rule H3.
SPECIAL_INTENTS = {"GENERAL_HELP"}

# ── Slots (the details a sentence can carry) ─────────────────
SLOTS = ("who", "symptom", "care", "action", "when", "place",
         "question_type", "quality", "thing")

HELP_SIGN = "Help"

# Role groups used by the patterns and by the Help rules.
WHO_ROLES = {"pronoun", "family"}
MEDICAL_ROLES = {"symptom", "medical_person", "treatment", "medical_place", "emergency_vehicle"}


# ── The 52 signs ─────────────────────────────────────────────
# strength: "S" = can decide an intent alone, "W" = needs a partner word, "-" = detail only.
# votes:    which intents this sign adds evidence to.
# domain:   must agree with the friend's SIGN_DOMAINS (checked in validate()).
def sign(role, slot, domain, strength, votes=()):
    return {"role": role, "slot": slot, "domain": domain,
            "strength": strength, "votes": list(votes)}


SIGNS = {
    # emergency / request
    "Ambulance": sign("emergency_vehicle", "care", "emergency", "S", ["EMERGENCY_HELP"]),
    "Help":      sign("request", None, "emergency", "S", ["EMERGENCY_HELP"]),

    # symptoms
    "Fever":     sign("symptom", "symptom", "medical", "S", ["MEDICAL_COMPLAINT"]),
    "Cough":     sign("symptom", "symptom", "medical", "S", ["MEDICAL_COMPLAINT"]),
    "Headache":  sign("symptom", "symptom", "medical", "S", ["MEDICAL_COMPLAINT"]),
    "Sick":      sign("symptom", "symptom", "medical", "S", ["MEDICAL_COMPLAINT"]),

    # medical people, treatments, place
    "Doctor":    sign("medical_person", "care", "medical", "W", ["MEDICAL_CARE_REQUEST"]),
    "Nurse":     sign("medical_person", "care", "medical", "W", ["MEDICAL_CARE_REQUEST"]),
    "Medicine":  sign("treatment", "care", "medical", "W", ["MEDICAL_CARE_REQUEST"]),
    "Injection": sign("treatment", "care", "medical", "W", ["MEDICAL_CARE_REQUEST"]),
    "Bandage":   sign("treatment", "care", "medical", "W", ["MEDICAL_CARE_REQUEST"]),
    "Hospital":  sign("medical_place", "care", "medical", "W", ["MEDICAL_CARE_REQUEST"]),

    # questions
    "What":      sign("question", "question_type", "information", "S", ["ASK_INFORMATION"]),
    "When":      sign("question", "question_type", "information", "S", ["ASK_INFORMATION"]),
    "Where":     sign("question", "question_type", "information", "S", ["ASK_INFORMATION"]),
    "Who":       sign("question", "question_type", "information", "S", ["ASK_INFORMATION"]),
    "Time":      sign("question_helper", "question_type", "information", "W", ["ASK_INFORMATION"]),

    # movement, position, place
    "Come":      sign("movement", "action", "general", "W", ["MOVEMENT_DIRECTION"]),
    "Go":        sign("movement", "action", "general", "W", ["MOVEMENT_DIRECTION"]),
    "Here":      sign("position", "place", "information", "W", ["MOVEMENT_DIRECTION"]),
    "Left":      sign("position", "place", "information", "W", ["MOVEMENT_DIRECTION"]),
    "Right":     sign("position", "place", "information", "W", ["MOVEMENT_DIRECTION"]),
    "Home":      sign("place", "place", "general", "W", ["MOVEMENT_DIRECTION"]),

    # basic needs, activities
    "Eat":       sign("basic_need", "action", "general", "S", ["BASIC_NEED"]),
    "Water":     sign("basic_need", "thing", "general", "S", ["BASIC_NEED"]),
    "Play":      sign("activity", "action", "general", "W", ["ACTIVITY"]),
    "Read":      sign("study", "action", "education", "W", ["ACTIVITY"]),
    "Book":      sign("study", "thing", "education", "W", ["ACTIVITY"]),

    # quality, social, answers
    "Good":      sign("quality", "quality", "general", "W", ["EXPRESS_STATE"]),
    "Bad":       sign("quality", "quality", "general", "W", ["EXPRESS_STATE"]),
    "Strong":    sign("quality", "quality", "general", "W", ["EXPRESS_STATE"]),
    "Namaste":   sign("greeting", None, "general", "S", ["GREETING"]),
    "Yes":       sign("answer", None, "general", "S", ["ANSWER_YES_NO"]),
    "No":        sign("answer", None, "general", "S", ["ANSWER_YES_NO"]),

    # who (detail only)
    "I or Me":        sign("pronoun", "who", "general", "-"),
    "You":            sign("pronoun", "who", "general", "-"),
    "We":             sign("pronoun", "who", "general", "-"),
    "She":            sign("pronoun", "who", "general", "-"),
    "Mother":         sign("family", "who", "general", "-"),
    "Father":         sign("family", "who", "general", "-"),
    "Elder Brother":  sign("family", "who", "general", "-"),
    "Elder Sister":   sign("family", "who", "general", "-"),

    # when (detail only)
    "Today":     sign("day_reference", "when", "general", "-"),
    "Tomorrow":  sign("day_reference", "when", "general", "-"),
    "Yesterday": sign("day_reference", "when", "general", "-"),
    "Monday":    sign("weekday", "when", "general", "-"),
    "Tuesday":   sign("weekday", "when", "general", "-"),
    "Wednesday": sign("weekday", "when", "general", "-"),
    "Thursday":  sign("weekday", "when", "general", "-"),
    "Friday":    sign("weekday", "when", "general", "-"),
    "Saturday":  sign("weekday", "when", "general", "-"),
    "Sunday":    sign("weekday", "when", "general", "-"),
}


# ── Combination patterns ─────────────────────────────────────
# Each word has "tags" = {its role, its own name}. A pattern matches when every entry in
# "needs" is satisfied by a DIFFERENT word whose tags overlap that entry. Order is ignored.
# The bonus for each pattern is in configs/intent.yaml under intent.pattern_bonus.
PATTERNS = [
    {"name": "P1_who_symptom", "intent": "MEDICAL_COMPLAINT",
     "needs": [WHO_ROLES, {"symptom"}]},
    {"name": "P2_doctor_come", "intent": "MEDICAL_CARE_REQUEST",
     "needs": [{"medical_person"}, {"Come", "Help"}]},
    {"name": "P3_symptom_treatment", "intent": "MEDICAL_CARE_REQUEST",
     "needs": [{"symptom"}, {"treatment"}]},
    {"name": "P4_question_target", "intent": "ASK_INFORMATION",
     "needs": [{"question"},
               {"position", "place", "medical_place", "medical_person",
                "family", "pronoun", "question_helper"}]},
    {"name": "P5_who_move_place", "intent": "MOVEMENT_DIRECTION",
     "needs": [WHO_ROLES, {"movement"}, {"place", "position"}]},
    {"name": "P6_who_need", "intent": "BASIC_NEED",
     "needs": [WHO_ROLES, {"basic_need"}]},
    {"name": "P7_who_quality", "intent": "EXPRESS_STATE",
     "needs": [WHO_ROLES, {"quality"}]},
    {"name": "P8_help_medical", "intent": "EMERGENCY_HELP",
     "needs": [{"Help"}, MEDICAL_ROLES]},
    {"name": "P9_ambulance_action", "intent": "EMERGENCY_HELP",
     "needs": [{"Ambulance"}, {"Come", "Help", "Hospital"}]},
    {"name": "P10_who_activity", "intent": "ACTIVITY",
     "needs": [WHO_ROLES, {"activity", "study"}]},
]


# ── Self-check ───────────────────────────────────────────────
def validate():
    """Returns (problems, notes). Problems are real errors; notes are skipped checks."""
    problems, notes = [], []

    if len(SIGNS) != EXPECTED_SIGN_COUNT:
        problems.append(f"expected {EXPECTED_SIGN_COUNT} signs, found {len(SIGNS)}")

    for name, info in SIGNS.items():
        if info["strength"] not in {"S", "W", "-"}:
            problems.append(f"{name}: bad strength {info['strength']!r}")
        if info["slot"] is not None and info["slot"] not in SLOTS:
            problems.append(f"{name}: unknown slot {info['slot']!r}")
        for intent in info["votes"]:
            if intent not in INTENTS or intent == UNCLEAR:
                problems.append(f"{name}: votes for invalid intent {intent!r}")
        if info["strength"] == "-" and info["votes"]:
            problems.append(f"{name}: strength '-' must not vote")
        if info["strength"] != "-" and not info["votes"]:
            problems.append(f"{name}: strength {info['strength']} needs at least one vote")

    for pattern in PATTERNS:
        if pattern["intent"] not in INTENTS or pattern["intent"] == UNCLEAR:
            problems.append(f"{pattern['name']}: invalid intent {pattern['intent']!r}")
        if not pattern["needs"] or any(not need for need in pattern["needs"]):
            problems.append(f"{pattern['name']}: empty 'needs'")

    # Every intent (except UNCLEAR and the special ones) must be reachable by some sign vote.
    reachable = {intent for info in SIGNS.values() for intent in info["votes"]}
    for intent in INTENTS:
        if intent != UNCLEAR and intent not in SPECIAL_INTENTS and intent not in reachable:
            problems.append(f"intent {intent} can never be voted for")

    # Compare against the real class list.
    mapping_path = ROOT_DIR / "data" / "metadata" / "class_mapping.json"
    if mapping_path.exists():
        with mapping_path.open("r", encoding="utf-8") as file:
            classes = set(json.load(file))
        for name in sorted(classes - set(SIGNS)):
            problems.append(f"class_mapping has '{name}' but SIGNS does not")
        for name in sorted(set(SIGNS) - classes):
            problems.append(f"SIGNS has '{name}' but class_mapping does not")
    else:
        notes.append(f"class_mapping.json not found at {mapping_path} - class check skipped")

    # Compare domains against the friend's table.
    try:
        from src.fusion.task_domains import SIGN_DOMAINS
    except ImportError:
        notes.append("src.fusion.task_domains not found - domain check skipped")
    else:
        for name, info in SIGNS.items():
            expected = SIGN_DOMAINS.get(name, "general")
            if info["domain"] != expected:
                problems.append(f"{name}: domain '{info['domain']}' but friend's table says '{expected}'")

    return problems, notes


if __name__ == "__main__":
    problems, notes = validate()
    counts = {k: sum(1 for s in SIGNS.values() if s["strength"] == k) for k in ("S", "W", "-")}

    print(f"Signs: {len(SIGNS)}  (S: {counts['S']}, W: {counts['W']}, -: {counts['-']})")
    print(f"Intents: {len(INTENTS)}   Patterns: {len(PATTERNS)}")

    for note in notes:
        print(f"note: {note}")

    if problems:
        print(f"\n{len(problems)} problem(s):")
        for problem in problems:
            print(f"  - {problem}")
    else:
        print("\nOK: all checks passed.")