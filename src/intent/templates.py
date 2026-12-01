# src/intent/templates.py
"""English sentences and confirmation questions for decided intents.

Two rules keep this safe:
  1. If the signs are not enough to build a grammatical sentence, echo the signs
     instead of inventing a meaning.
  2. These functions never raise. A template bug must not turn a real emergency
     into UNCLEAR (the reasoner turns any exception into UNCLEAR).
"""

UNCLEAR_QUESTION = "Could you please sign that again?"

# Subject text and grammatical person: "1" = I, "pl" = you/we/several people, "3" = she/family.
PEOPLE = {
    "I or Me": ("I", "1"),
    "You": ("You", "pl"),
    "We": ("We", "pl"),
    "She": ("She", "3"),
    "Mother": ("My mother", "3"),
    "Father": ("My father", "3"),
    "Elder Brother": ("My elder brother", "3"),
    "Elder Sister": ("My elder sister", "3"),
}

HAVE = {"1": "have", "pl": "have", "3": "has"}
BE = {"1": "am", "pl": "are", "3": "is"}
BE_PAST = {"1": "was", "pl": "were", "3": "was"}
NEED = {"1": "need", "pl": "need", "3": "needs"}
WANT = {"1": "want", "pl": "want", "3": "wants"}
FEEL = {"1": "feel", "pl": "feel", "3": "feels"}

WHEN_TEXT = {"Today": "today", "Tomorrow": "tomorrow", "Yesterday": "yesterday"}
SYMPTOM_NOUN = {"Fever": "a fever", "Cough": "a cough", "Headache": "a headache"}
CARE_NOUN = {"Doctor": "a doctor", "Nurse": "a nurse", "Medicine": "medicine",
             "Injection": "an injection", "Bandage": "a bandage", "Ambulance": "an ambulance"}
TARGET_NOUN = {"Doctor": "the doctor", "Nurse": "the nurse", "Medicine": "the medicine",
               "Injection": "the injection", "Bandage": "the bandage", "Hospital": "the hospital",
               "Ambulance": "the ambulance", "Book": "the book", "Water": "the water",
               "Home": "home"}
PLACE_PHRASE = {"Here": "here", "Home": "home", "Left": "to the left", "Right": "to the right"}
QUALITY_WORD = {"Good": "good", "Bad": "bad", "Strong": "strong"}


# ── Small helpers ────────────────────────────────────────────
# (text, person) for the 'who' slot. No 'who' means the signer, so "I".
def _subject(slots):
    who = [w for w in slots.get("who", []) if w in PEOPLE]
    if not who:
        return "I", "1"
    if len(who) == 1:
        return PEOPLE[who[0]]

    # Several people: "my mother and I" ("I" goes last).
    parts = [PEOPLE[w][0] for w in who if w != "I or Me"]
    if "I or Me" in who:
        parts.append("I")
    parts = [parts[0]] + [p if p == "I" else p[:1].lower() + p[1:] for p in parts[1:]]
    return " and ".join(parts), "pl"


# Subject text in the middle of a sentence: "My mother" -> "my mother", but "I" stays.
def _mid(text):
    return text if text == "I" else text[:1].lower() + text[1:]


# First time word as text, e.g. "yesterday" or "on Monday"; "" if none.
def _when(slots):
    days = slots.get("when", [])
    if not days:
        return ""
    return WHEN_TEXT.get(days[0], f"on {days[0]}")


# Adds the time phrase and the final full stop.
def _sent(clause, slots):
    when = _when(slots)
    return f"{clause} {when}." if when else f"{clause}."


# Fallback: repeat the signs, capitalised, when no grammatical sentence can be built.
def _echo(words):
    text = " ".join(str(w).replace("I or Me", "I") for w in words)
    return text[:1].upper() + text[1:] + "." if text else None


# ── Sentence parts ───────────────────────────────────────────
# Symptom predicates, e.g. ["have a fever", "am sick"].
def _symptom_predicates(slots, person, past):
    symptoms = slots.get("symptom", [])
    nouns = [SYMPTOM_NOUN[s] for s in symptoms if s in SYMPTOM_NOUN]
    parts = []
    if nouns:
        parts.append(("had" if past else HAVE[person]) + " " + " and ".join(nouns))
    if "Sick" in symptoms:
        parts.append(("was" if past and person != "pl" else BE_PAST[person] if past else BE[person]) + " sick")
    return parts


# Care predicates, e.g. ["need a doctor and medicine", "need to go to the hospital"].
def _care_predicates(slots, person, past, skip=()):
    care = slots.get("care", [])
    need = "needed" if past else NEED[person]
    nouns = [CARE_NOUN[c] for c in care if c in CARE_NOUN and c not in skip]
    parts = []
    if nouns:
        parts.append(f"{need} " + " and ".join(nouns))
    if "Hospital" in care:
        parts.append(f"{need} to go to the hospital")
    return parts


# Symptoms and/or care needs as one sentence, or None if there are none.
def _medical(slots, subject, person, past, skip=()):
    predicates = _symptom_predicates(slots, person, past) + _care_predicates(slots, person, past, skip)
    if not predicates:
        return None
    return _sent(f"{subject} {' and '.join(predicates)}", slots)


# ── One builder per intent ───────────────────────────────────
def _emergency(slots, words, subject, person, past):
    if "Ambulance" in words:
        text = "Please call an ambulance."
    else:
        text = f"{subject} {NEED[person]} urgent help."
    extra = _medical(slots, subject, person, past, skip={"Ambulance"})
    return f"{text} {extra}" if extra else text


def _care_request(slots, subject, person, past):
    people = [c for c in slots.get("care", []) if c in ("Doctor", "Nurse")]
    if people and "Come" in slots.get("action", []):
        who = " and ".join(CARE_NOUN[p] for p in people)
        here = " here" if "Here" in slots.get("place", []) else ""
        return _sent(f"Please ask {who} to come{here}", slots)
    return _medical(slots, subject, person, past)


def _general_help(slots, words, subject, person):
    text = f"{subject} {NEED[person]} help"
    if "Book" in words:
        text += " with the book"
    elif "Read" in words:
        text += " with reading"
    return _sent(text, slots)


def _ask(slots):
    questions = slots.get("question_type", [])
    asked = [q for q in questions if q != "Time"]

    if "Time" in questions and (not asked or asked[0] in ("What", "When")):
        return "What time is it?"
    if not asked:
        return None

    word = asked[0]
    target = None
    for key in ("care", "thing", "place"):
        for item in slots.get(key, []):
            if item in TARGET_NOUN:
                target = (TARGET_NOUN[item], "is")
                break
        if target:
            break
    if target is None and slots.get("who"):
        text, person = _subject(slots)
        target = (_mid(text), BE[person])

    return f"{word} {target[1]} {target[0]}?" if target else f"{word}?"


def _movement(slots, subject, person, explicit_who):
    actions = [a for a in slots.get("action", []) if a in ("Come", "Go")]
    if not actions:
        return None
    places = [p for p in slots.get("place", []) if p in PLACE_PHRASE]

    clause = actions[0].lower()
    if places:
        clause += " " + PLACE_PHRASE[places[0]]

    if explicit_who:
        return _sent(f"{subject} {WANT[person]} to {clause}", slots)
    return _sent(clause[:1].upper() + clause[1:], slots)      # no subject: "Come here."


def _need(words, slots, subject, person):
    parts = []
    if "Eat" in words:
        parts.append(f"{WANT[person]} to eat")
    if "Water" in words:
        parts.append(f"{WANT[person]} water")
    if not parts:
        return None
    return _sent(f"{subject} {' and '.join(parts)}", slots)


def _activity(words, slots, subject, person):
    if "Book" in words and "Read" not in words:
        return None                                           # "Book" alone is too vague to guess
    parts = []
    if "Play" in words:
        parts.append(f"{WANT[person]} to play")
    if "Read" in words:
        parts.append(f"{WANT[person]} to read" + (" the book" if "Book" in words else ""))
    if not parts:
        return None
    return _sent(f"{subject} {' and '.join(parts)}", slots)


def _state(slots, subject, person):
    qualities = [QUALITY_WORD[q] for q in slots.get("quality", []) if q in QUALITY_WORD]
    if not qualities:
        return None
    return _sent(f"{subject} {FEEL[person]} {' and '.join(qualities)}", slots)


def _sentence(intent, slots, words):
    subject, person = _subject(slots)
    past = "Yesterday" in slots.get("when", [])
    explicit_who = bool(slots.get("who"))

    if intent == "EMERGENCY_HELP":
        return _emergency(slots, words, subject, person, past)
    if intent == "MEDICAL_COMPLAINT":
        return _medical(slots, subject, person, past)
    if intent == "MEDICAL_CARE_REQUEST":
        return _care_request(slots, subject, person, past)
    if intent == "GENERAL_HELP":
        return _general_help(slots, words, subject, person)
    if intent == "ASK_INFORMATION":
        return _ask(slots)
    if intent == "MOVEMENT_DIRECTION":
        return _movement(slots, subject, person, explicit_who)
    if intent == "BASIC_NEED":
        return _need(words, slots, subject, person)
    if intent == "ACTIVITY":
        return _activity(words, slots, subject, person)
    if intent == "EXPRESS_STATE":
        return _state(slots, subject, person)
    if intent == "GREETING":
        return "Namaste."
    if intent == "ANSWER_YES_NO":
        if "Yes" in words and "No" not in words:
            return "Yes."
        if "No" in words and "Yes" not in words:
            return "No."
    return None


# ── Public functions (called by reasoner.py) ─────────────────
# Returns the English sentence for a decided intent, or None if there are no words.
def build_sentence(intent, slots, words):
    slots = slots if isinstance(slots, dict) else {}
    words = list(words) if isinstance(words, (list, tuple)) else []
    try:
        text = _sentence(intent, slots, words)
        return text if text else _echo(words)
    except Exception:
        return _echo(words)


# Returns the short question to ask when needs_confirmation is true.
def build_question(intent, slots, words):
    slots = slots if isinstance(slots, dict) else {}
    words = list(words) if isinstance(words, (list, tuple)) else []
    try:
        if intent == "EMERGENCY_HELP":
            return "Do you need an ambulance?" if "Ambulance" in words else "Do you need urgent help?"

        sentence = build_sentence(intent, slots, words)
        if intent == "UNCLEAR" or not sentence:
            return UNCLEAR_QUESTION
        return f'Did you mean "{sentence.rstrip(".?!")}"?'
    except Exception:
        return UNCLEAR_QUESTION


# ── Self-check ───────────────────────────────────────────────
def _slots_for(words):
    from src.intent.knowledge import SIGNS
    slots = {}
    for word in words:
        slot = SIGNS[word]["slot"]
        if slot:
            slots.setdefault(slot, []).append(word)
    return slots


def _self_test():
    sentence_cases = [
        ("MEDICAL_COMPLAINT", ["I or Me", "Fever"], "I have a fever."),
        ("MEDICAL_COMPLAINT", ["Mother", "Fever", "Yesterday"], "My mother had a fever yesterday."),
        ("MEDICAL_COMPLAINT", ["She", "Cough", "Sick"], "She has a cough and is sick."),
        ("MEDICAL_COMPLAINT", ["Headache"], "I have a headache."),
        ("MEDICAL_COMPLAINT", ["I or Me", "Mother", "Fever"], "My mother and I have a fever."),
        ("MEDICAL_CARE_REQUEST", ["Fever", "Medicine"], "I have a fever and need medicine."),
        ("MEDICAL_CARE_REQUEST", ["Doctor", "Come", "Here"], "Please ask a doctor to come here."),
        ("MEDICAL_CARE_REQUEST", ["Doctor"], "I need a doctor."),
        ("MEDICAL_CARE_REQUEST", ["Hospital"], "I need to go to the hospital."),
        ("EMERGENCY_HELP", ["Help"], "I need urgent help."),
        ("EMERGENCY_HELP", ["Ambulance"], "Please call an ambulance."),
        ("EMERGENCY_HELP", ["Mother", "Sick", "Ambulance"], "Please call an ambulance. My mother is sick."),
        ("EMERGENCY_HELP", ["Help", "Fever"], "I need urgent help. I have a fever."),
        ("GENERAL_HELP", ["Help", "Book"], "I need help with the book."),
        ("ASK_INFORMATION", ["Where", "Hospital"], "Where is the hospital?"),
        ("ASK_INFORMATION", ["Who", "She"], "Who is she?"),
        ("ASK_INFORMATION", ["What", "Time"], "What time is it?"),
        ("ASK_INFORMATION", ["Where", "I or Me"], "Where am I?"),
        ("ASK_INFORMATION", ["When"], "When?"),
        ("MOVEMENT_DIRECTION", ["I or Me", "Go", "Home"], "I want to go home."),
        ("MOVEMENT_DIRECTION", ["Come", "Here"], "Come here."),
        ("MOVEMENT_DIRECTION", ["Go", "Left", "Tomorrow"], "Go to the left tomorrow."),
        ("MOVEMENT_DIRECTION", ["Left", "Right"], "Left Right."),
        ("BASIC_NEED", ["I or Me", "Water"], "I want water."),
        ("BASIC_NEED", ["She", "Eat"], "She wants to eat."),
        ("BASIC_NEED", ["Eat", "Water"], "I want to eat and want water."),
        ("ACTIVITY", ["We", "Play"], "We want to play."),
        ("ACTIVITY", ["Read", "Book"], "I want to read the book."),
        ("ACTIVITY", ["Book"], "Book."),
        ("EXPRESS_STATE", ["I or Me", "Good"], "I feel good."),
        ("GREETING", ["Namaste"], "Namaste."),
        ("ANSWER_YES_NO", ["Yes"], "Yes."),
        ("ANSWER_YES_NO", ["No"], "No."),
        ("ANSWER_YES_NO", ["Yes", "No"], "Yes No."),
    ]
    question_cases = [
        ("EMERGENCY_HELP", ["Help"], "Do you need urgent help?"),
        ("EMERGENCY_HELP", ["Ambulance"], "Do you need an ambulance?"),
        ("MEDICAL_CARE_REQUEST", ["Doctor"], 'Did you mean "I need a doctor"?'),
        ("MEDICAL_COMPLAINT", ["Fever"], 'Did you mean "I have a fever"?'),
        ("ASK_INFORMATION", ["Where", "Hospital"], 'Did you mean "Where is the hospital"?'),
        ("UNCLEAR", [], "Could you please sign that again?"),
    ]
    failures = []

    def check(name, got, expected):
        ok = got == expected
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
        if not ok:
            print(f"        expected: {expected!r}\n        got:      {got!r}")
            failures.append(name)

    for intent, words, expected in sentence_cases:
        check(f"{intent}: {' + '.join(words)}", build_sentence(intent, _slots_for(words), words), expected)

    for intent, words, expected in question_cases:
        check(f"question {intent}: {' + '.join(words) or '(none)'}",
              build_question(intent, _slots_for(words), words), expected)

    # Garbage input must never raise.
    check("garbage: everything None", build_sentence(None, None, None), None)
    check("garbage: bad slot value falls back to echo",
          build_sentence("EMERGENCY_HELP", {"who": [["x"]]}, ["Help"]), "Help.")
    check("garbage: question from None", build_question(None, None, None), UNCLEAR_QUESTION)

    print()
    if failures:
        print(f"{len(failures)} check(s) failed.")
    else:
        print("All template checks passed.")


if __name__ == "__main__":
    _self_test()