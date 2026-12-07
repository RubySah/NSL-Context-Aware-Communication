# src/response/checks.py
"""Safety checks for generated sentences.

Used by the evaluation script now, and by the live sentence generator later to decide
whether T5's sentence can be trusted or the template sentence should be used instead.
"""

import re

PREFIX = "generate sentence:"

# For every sign: the words that count as "this sign was said".
# If T5 drops a sign, none of these words appear in its sentence.
KEYWORDS = {
    "Ambulance": ["ambulance"],
    "Bad": ["bad"],
    "Bandage": ["bandage", "bandages"],
    "Book": ["book", "books"],
    "Come": ["come", "coming"],
    "Cough": ["cough", "coughing"],
    "Doctor": ["doctor"],
    "Eat": ["eat", "eating", "food", "meal"],
    "Elder Brother": ["brother"],
    "Elder Sister": ["sister"],
    "Father": ["father", "dad"],
    "Fever": ["fever"],
    "Friday": ["friday"],
    "Go": ["go", "going"],
    "Good": ["good", "well", "fine", "great"],
    "Headache": ["headache"],
    "Help": ["help"],
    "Here": ["here"],
    "Home": ["home"],
    "Hospital": ["hospital"],
    "I or Me": ["i", "me", "my"],
    "Injection": ["injection", "shot"],
    "Left": ["left"],
    "Medicine": ["medicine", "medication"],
    "Monday": ["monday"],
    "Mother": ["mother", "mom"],
    "Namaste": ["namaste"],
    "No": ["no", "not"],
    "Nurse": ["nurse"],
    "Play": ["play", "playing"],
    "Read": ["read", "reading"],
    "Right": ["right"],
    "Saturday": ["saturday"],
    "She": ["she", "her"],
    "Sick": ["sick", "unwell", "ill", "not feeling well"],
    "Strong": ["strong"],
    "Sunday": ["sunday"],
    "Thursday": ["thursday"],
    "Time": ["time"],
    "Today": ["today"],
    "Tomorrow": ["tomorrow"],
    "Tuesday": ["tuesday"],
    "Water": ["water"],
    "We": ["we", "us", "our"],
    "Wednesday": ["wednesday"],
    "What": ["what"],
    "When": ["when", "what time"],
    "Where": ["where"],
    "Who": ["who"],
    "Yes": ["yes"],
    "Yesterday": ["yesterday"],
    "You": ["you", "your"],
}

# Signs whose words must NOT appear unless the person signed them. If T5 says "cough"
# when only Fever was signed, it invented a symptom. Pronouns, Help, places and
# directions are left out because they show up naturally in polite wording.
WATCHED_FOR_ADDED_CONTENT = [
    "Ambulance", "Bandage", "Book", "Cough", "Doctor", "Eat", "Elder Brother", "Elder Sister",
    "Father", "Fever", "Headache", "Hospital", "Injection", "Medicine", "Mother", "Nurse",
    "Play", "Read", "Sick", "Water",
    "Today", "Tomorrow", "Yesterday",
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
]


# Cases where the intent already carries a sign, so the sentence need not spell it out.
# EMERGENCY_HELP: "Please call an ambulance." is how the dataset says "Help" when an
# Ambulance was signed, so those words are accepted in place of "help".
ALSO_ACCEPTED = {
    ("EMERGENCY_HELP", "Help"): ["ambulance", "urgent", "emergency"],
}

# UNCLEAR sentences ("Could you please sign that again?") never repeat the signs on purpose.
NO_SIGN_CHECK_INTENTS = {"UNCLEAR"}


# True if any of the sign's words appears as a whole word in the (lowercase) sentence.
def mentions(sign, sentence, extra_words=()):
    text = sentence.lower()
    words = list(KEYWORDS.get(sign, [])) + list(extra_words)
    return any(re.search(rf"(?<![a-z]){re.escape(word)}(?![a-z])", text) for word in words)


# "generate sentence: intent: X | who: A + B | ..." -> ("X", ["A", "B", ...])
def parse_input(text):
    body = text.strip()
    if body.lower().startswith(PREFIX):
        body = body[len(PREFIX):]

    intent, signs = None, []
    for part in body.split("|"):
        key, _, value = part.partition(":")
        key, value = key.strip(), value.strip()
        if key == "intent":
            intent = value
        else:
            signs += [item.strip() for item in value.split("+") if item.strip()]
    return intent, signs


# Signs that were signed but do not appear in the sentence.
def missing_signs(signs, sentence, intent=None):
    if intent in NO_SIGN_CHECK_INTENTS:
        return []
    return [
        sign for sign in signs
        if sign in KEYWORDS and not mentions(sign, sentence, ALSO_ACCEPTED.get((intent, sign), ()))
    ]


# Watched signs that appear in the sentence although they were never signed.
def extra_signs(signs, sentence):
    return [sign for sign in WATCHED_FOR_ADDED_CONTENT if sign not in signs and mentions(sign, sentence)]
