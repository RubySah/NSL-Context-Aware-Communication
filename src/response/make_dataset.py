"""Builds training data for the T5 sentence-generation module, for all 12 intents.

Each row is: input (slots as text) -> target (a natural English sentence).
Per intent we first build every (input, candidate targets) pair, then pick rows
breadth-first up to a per-intent target (see allocate()).
The first candidate for an input is the safe template sentence from
src/intent/templates.py, except for 'Yesterday' inputs of the non-medical intents,
where the template has no past tense (see RULES).
"""
import json
import random
import re
from collections import Counter, defaultdict
from datetime import datetime
from itertools import combinations
from pathlib import Path

from src.intent.knowledge import SIGNS
from src.intent.templates import (
    PEOPLE, HAVE, BE, BE_PAST, NEED, WANT, FEEL, SYMPTOM_NOUN, CARE_NOUN,
    TARGET_NOUN, PLACE_PHRASE, QUALITY_WORD, UNCLEAR_QUESTION,
    _subject, _mid, _when, _slots_for, build_sentence,
)

SEED = 42            # same seed -> same random choices every run
MIN_ROWS = 500       # every intent gets at least this many rows (repeats if needed)
MAX_ROWS = 1300      # no intent gets more than this

# Rows wanted per intent (at most MAX_ROWS). Their sum is the dataset size.
TARGET_ROWS = {
    "MEDICAL_COMPLAINT": 1300,
    "MEDICAL_CARE_REQUEST": 1300,
    "EMERGENCY_HELP": 1300,
    "GENERAL_HELP": 1300,
    "ASK_INFORMATION": 1300,
    "MOVEMENT_DIRECTION": 1300,
    "BASIC_NEED": 1300,
    "ACTIVITY": 1300,
    "EXPRESS_STATE": 1300,
    "GREETING": 500,
    "ANSWER_YES_NO": 500,
    "UNCLEAR": 600,
}
MEDICAL = {"MEDICAL_COMPLAINT", "MEDICAL_CARE_REQUEST", "EMERGENCY_HELP"}

# Slots are always written in this order in the T5 input.
SLOT_ORDER = ["who", "symptom", "care", "action", "place",
              "when", "question_type", "quality", "thing"]

# Each sign -> word forms (lowercase). At least one must stay in the sentence.
KEYWORDS = {
    "Fever": ("fever",), "Cough": ("cough",), "Headache": ("headache",), "Sick": ("sick",),
    "Doctor": ("doctor",), "Nurse": ("nurse",), "Medicine": ("medicine",),
    "Injection": ("injection",), "Bandage": ("bandage",), "Hospital": ("hospital",),
    "Ambulance": ("ambulance",),
    "Mother": ("mother",), "Father": ("father",), "Elder Brother": ("brother",),
    "Elder Sister": ("sister",), "You": ("you",), "We": ("we",), "She": ("she",),
    "Today": ("today",), "Tomorrow": ("tomorrow",), "Yesterday": ("yesterday",),
    "Here": ("here",), "Home": ("home",), "Left": ("left",), "Right": ("right",),
    "Come": ("come", "coming"), "Go": ("go", "going"),
    "Eat": ("eat", "eating"), "Play": ("play", "playing"), "Read": ("read", "reading"),
    "Book": ("book",), "Water": ("water",), "Help": ("help",),
    "Good": ("good",), "Bad": ("bad",), "Strong": ("strong",),
    "Where": ("where",), "What": ("what",), "Who": ("who",), "When": ("when",), "Time": ("time",),
    "Namaste": ("namaste", "hello", "hi"), "Yes": ("yes",), "No": ("no",),
}

# Only the signer ("I") gets contractions.
CONTRACTIONS = [("I am ", "I'm "), ("I have got ", "I've got "), ("I would ", "I'd ")]

PAIRS = [["I or Me", "Mother"], ["I or Me", "Father"], ["I or Me", "Elder Brother"],
         ["I or Me", "Elder Sister"], ["Mother", "Father"], ["Elder Brother", "Elder Sister"]]
WHO_ONE = [[]] + [[w] for w in PEOPLE]      # none (= the signer) or one person
WHO_ALL = WHO_ONE + PAIRS                    # plus two people at once
WHEN_ALL = [[], ["Today"], ["Tomorrow"], ["Yesterday"]]

# Output folder: <project root>/data/sentence_generation
OUT_DIR = Path(__file__).resolve().parents[2] / "data" / "sentence_generation"

RULES = [
    {"intent": "MEDICAL_COMPLAINT",
     "shapes": ["Symptoms (1-2 of Fever, Cough, Headache, Sick), who = none / one person / two people, when = none / today / yesterday."],
     "phrasings": ["have / have got / am suffering from + symptom; am running a fever; am / feel / am feeling sick",
                   "Yesterday gives past tense; the time word is also put first ('Yesterday, my mother had a fever.')",
                   "Contractions (I'm, I've got) only for the signer"],
     "notes": ["Two people at once are included (the template joins them: 'My mother and I')."]},
    {"intent": "MEDICAL_CARE_REQUEST",
     "shapes": ["A: Doctor/Nurse + Come (+ Here, + today/tomorrow), no 'who'.",
                "B: optional symptom + a care need (Doctor, Nurse, Medicine, Injection, Bandage, Hospital, Doctor+Medicine), who = none / one person, when = none / today / yesterday."],
     "phrasings": ["A: Could you (please) ask.. / Can you ask.. / I need .. to come, please / Please have .. come",
                   "B: symptom predicate + 'and' + need / am in need of / need to go|get to the hospital"],
     "notes": ["Shape A has far fewer inputs than Shape B: check it separately when evaluating."]},
    {"intent": "EMERGENCY_HELP",
     "shapes": ["Help, Ambulance, or both; optional symptom (none, Fever, Cough, Headache, Sick, Fever+Sick) and care (none, Doctor, Hospital, Medicine); who = none / one person; never a time word."],
     "phrasings": ["Ambulance: Please call an ambulance. / Call an ambulance, please. / Can you call an ambulance, please?",
                   "No ambulance: <subject> need(s) urgent help. / need(s) help urgently / is in need of urgent help; signer: Please help me!",
                   "Optionally followed by the symptom / care sentence about the subject (like the template)"],
     "notes": ["Safety: a wrong word here is costly. The run-time rule check and the template fallback must stay.",
               "Inputs with Ambulance + a person but no symptom/care are skipped: the template drops that person."]},
    {"intent": "GENERAL_HELP",
     "shapes": ["Help + who (none / one / two people) + optional Book or Read + when (none / today / tomorrow / yesterday)."],
     "phrasings": ["need (some / your / a bit of) help, am in need of help, + 'with the book' / 'with reading'",
                   "Signer, not past: Can you help me.. / Could you (please) help me.. / Please help me.. / Would you help me.. / I'd like some help.."],
     "notes": ["Template has no past tense here: Yesterday inputs skip the template target."]},
    {"intent": "ASK_INFORMATION",
     "shapes": ["Where + a thing/place, person or two people; Who + a person; What + a thing; a question word alone; What time / Time."],
     "phrasings": ["Where is X? / Could you tell me where X is? / Do you know.. / Please tell me.. / Excuse me, .. / Where can I find X?",
                   "Question word alone: 'Where is it?'; Time: What time is it? / Could you tell me the time?"],
     "notes": ["Template ignores 'when' for questions, so no time words are used.",
               "Few distinct inputs (about 45): variety comes from the question frames."]},
    {"intent": "MOVEMENT_DIRECTION",
     "shapes": ["Without 'who': an instruction (Come: none/Here/Home, Go: none/Here/Home/Left/Right), when none/today/tomorrow.",
                "With 'who' (one or two people): the person wants to come/go, when none/today/tomorrow/yesterday."],
     "phrasings": ["Instruction: Please go.. / Go.., please. / Could you (please) go..?",
                   "Wish: want to / would like to (past: wanted to / had wanted to); time word also put first"],
     "notes": ["Template has no past tense here: Yesterday inputs skip the template target."]},
    {"intent": "BASIC_NEED",
     "shapes": ["Eat, Water, or Eat+Water, who = none / one / two people, when = none / today / tomorrow / yesterday."],
     "phrasings": ["want / would like to eat, something to eat, (some) water; Eat+Water joined with 'and'",
                   "Signer, no time word: Can I have some water? / Could I have something to eat, please?",
                   "Not used on purpose: hungry, drink (they add meaning the signer did not sign)"],
     "notes": ["Template has no past tense here: Yesterday inputs skip the template target."]},
    {"intent": "ACTIVITY",
     "shapes": ["Play; Read; Read+Book; Play+Read; Play+Read+Book (Book alone is not used), who = none / one / two people, when = none / today / tomorrow / yesterday."],
     "phrasings": ["want / would like to play, to read (the book), to play and read (the book); time word also put first"],
     "notes": ["Template has no past tense here: Yesterday inputs skip the template target."]},
    {"intent": "EXPRESS_STATE",
     "shapes": ["Good, Bad, Strong, or Good+Strong, who = none / one / two people, when = none / today / yesterday."],
     "phrasings": ["feel good / am feeling good; time word also put first",
                   "'am bad' is never used: it can mean a bad person"],
     "notes": ["Template has no past tense here: Yesterday inputs skip the template target."]},
    {"intent": "GREETING",
     "shapes": ["Namaste only."],
     "phrasings": ["Namaste. / Hello. / Hello, namaste. / Hi. / Hello there."],
     "notes": ["Only 1 distinct input: rows are repeats, up to MIN_ROWS."]},
    {"intent": "ANSWER_YES_NO",
     "shapes": ["Yes alone; No alone."],
     "phrasings": ["Yes. / Yes, that is right. / Yes, that is correct. / Yes, it is. (same for No)"],
     "notes": ["Only 2 distinct inputs: rows are repeats, up to MIN_ROWS."]},
    {"intent": "UNCLEAR",
     "shapes": ["Random sets of 2-3 signs taken from all of knowledge.py."],
     "phrasings": ["Always the template question: 'Could you please sign that again?'"],
     "notes": ["The target is a question to the signer, not the signer's meaning.",
               "The output never depends on the signs, so T5 learns one fixed reply here."]},
]


# ── Input side ───────────────────────────────────────────────
def encode_input(intent, slots, signs=None):
    """Turn an intent + slots dict into the text T5 will read.
    Slots we did not plan for are still written, and signs without a slot go in 'signs:'."""
    parts = [f"intent: {intent}"]
    for key in SLOT_ORDER:
        values = slots.get(key)
        if values:
            parts.append(f"{key}: {' + '.join(values)}")
    for key in sorted(k for k in slots if k not in SLOT_ORDER):
        if slots[key]:
            parts.append(f"{key}: {' + '.join(slots[key])}")
    if signs:
        parts.append(f"signs: {' + '.join(signs)}")
    return "generate sentence: " + " | ".join(parts)


# ── Small helpers ────────────────────────────────────────────
def _contract(sentence):
    for long_form, short_form in CONTRACTIONS:
        if sentence.startswith(long_form):
            return short_form + sentence[len(long_form):]
    return sentence


def sentences(subject, predicate, when):
    """The sentence, plus the same sentence with the time word first (if there is one)."""
    if not when:
        return [_contract(f"{subject} {predicate}.")]
    return [_contract(f"{subject} {predicate} {when}."),
            f"{when[:1].upper() + when[1:]}, {_mid(subject)} {predicate}."]


def has_keywords(sentence, words, ignore=()):
    """True if every sign still appears (as a whole word) in the sentence."""
    tokens = set(re.findall(r"[a-z]+", sentence.lower()))
    for sign in set(words) - set(ignore):
        options = KEYWORDS.get(sign)
        if options and not tokens & set(options):
            return False
    return True


def context(words):
    """Slots, subject text, verb forms and time word for a list of signs."""
    slots = _slots_for(words)
    subject, person = _subject(slots)
    past = "Yesterday" in words
    forms = {
        "have": "had" if past else HAVE[person],
        "need": "needed" if past else NEED[person],
        "want": "wanted" if past else WANT[person],
        "feel": "felt" if past else FEEL[person],
        "be": BE_PAST[person] if past else BE[person],
        "like": "had wanted" if past else "would like",
    }
    return slots, subject, forms, _when(slots)


def fill(subject, predicates, forms, when):
    out = []
    for p in predicates:
        out += sentences(subject, p.format(**forms), when)
    return out


# ── Shared pieces for the medical intents ────────────────────
def symptom_predicates(slots):
    """Predicate texts for the symptoms (no subject), e.g. ['have a fever', 'am running a fever']."""
    _, person = _subject(slots)
    past = "Yesterday" in slots.get("when", [])
    symptoms = slots.get("symptom", [])
    nouns = " and ".join(SYMPTOM_NOUN[s] for s in symptoms if s in SYMPTOM_NOUN)
    sick = "Sick" in symptoms
    f = {"have": HAVE[person],
         "be": BE_PAST[person] if past else BE[person],
         "feel": "felt" if past else FEEL[person],
         "n": nouns}
    if past:
        noun_forms = ["had {n}", "{be} suffering from {n}"]
    else:
        noun_forms = ["{have} {n}", "{have} got {n}", "{be} suffering from {n}"]
    if nouns == "a fever":
        noun_forms.append("{be} running a fever")
    sick_forms = ["{be} sick", "{feel} sick", "{be} feeling sick"]
    if nouns and sick:
        return [noun_forms[i % 2].format(**f) + " and " + form.format(**f)
                for i, form in enumerate(sick_forms)]
    if nouns:
        return [form.format(**f) for form in noun_forms]
    if sick:
        return [form.format(**f) for form in sick_forms]
    return []


def care_predicates(slots, skip=()):
    """Predicate texts for care needs, e.g. ['need medicine', 'am in need of medicine']."""
    _, person = _subject(slots)
    past = "Yesterday" in slots.get("when", [])
    need = "needed" if past else NEED[person]
    be = BE_PAST[person] if past else BE[person]
    care = slots.get("care", [])
    nouns = " and ".join(CARE_NOUN[c] for c in care if c in CARE_NOUN and c not in skip)
    if nouns:
        return [f"{need} {nouns}", f"{be} in need of {nouns}"]
    if "Hospital" in care:
        return [f"{need} to go to the hospital", f"{need} to get to the hospital"]
    return []


def medical_sentences(slots, skip_care=()):
    """Sentences about symptoms and/or care needs of the subject (empty if there are none)."""
    subject, _ = _subject(slots)
    when = _when(slots)
    sym, care = symptom_predicates(slots), care_predicates(slots, skip_care)
    predicates = [s + " and " + c for s in sym for c in care] if sym and care else (sym or care)
    out = []
    for p in predicates:
        out += sentences(subject, p, when)
    return out


# ── Intent: MEDICAL_COMPLAINT ────────────────────────────────
def add_complaint_inputs(cands, dropped, rng):
    symptom_options = [list(c) for size in (1, 2)
                       for c in combinations(["Fever", "Cough", "Headache", "Sick"], size)]
    for who in WHO_ALL:
        for symptom in symptom_options:
            for when in ([], ["Today"], ["Yesterday"]):
                words = who + symptom + when
                add_candidate(cands, dropped, "MEDICAL_COMPLAINT", words,
                              medical_sentences(_slots_for(words)), rng)


# ── Intent: MEDICAL_CARE_REQUEST ─────────────────────────────
def come_variants(slots):
    people = [c for c in slots["care"] if c in ("Doctor", "Nurse")]
    who = " and ".join(CARE_NOUN[p] for p in people)
    here = " here" if "Here" in slots.get("place", []) else ""
    when = _when(slots)
    t = f" {when}" if when else ""
    return [f"Could you please ask {who} to come{here}{t}?",
            f"Can you ask {who} to come{here}{t}?",
            f"Could you ask {who} to come{here}{t}?",
            f"Would you please ask {who} to come{here}{t}?",
            f"I need {who} to come{here}{t}, please.",
            f"Please have {who} come{here}{t}."]


def add_care_request_inputs(cands, dropped, rng):
    for care in (["Doctor"], ["Nurse"], ["Doctor", "Nurse"]):          # Shape A
        for place in ([], ["Here"]):
            for when in ([], ["Today"], ["Tomorrow"]):
                words = care + ["Come"] + place + when
                add_candidate(cands, dropped, "MEDICAL_CARE_REQUEST", words,
                              come_variants(_slots_for(words)), rng)
    care_options = [["Doctor"], ["Nurse"], ["Medicine"], ["Injection"],
                    ["Bandage"], ["Hospital"], ["Doctor", "Medicine"]]
    symptom_options = [[], ["Fever"], ["Cough"], ["Headache"], ["Sick"]]
    for who in WHO_ONE:                                                  # Shape B
        for symptom in symptom_options:
            for care in care_options:
                for when in ([], ["Today"], ["Yesterday"]):
                    words = who + symptom + care + when
                    add_candidate(cands, dropped, "MEDICAL_CARE_REQUEST", words,
                                  medical_sentences(_slots_for(words)), rng)


# ── Intent: EMERGENCY_HELP ───────────────────────────────────
def emergency_variants(words):
    slots, subject, f, _ = context(words)
    signer = subject == "I"
    if "Ambulance" in words:
        firsts = ["Please call an ambulance.", "Please call an ambulance!",
                  "Call an ambulance, please.", "Can you call an ambulance, please?"]
        if signer and not slots.get("who"):
            firsts.append("I need an ambulance.")
    else:
        firsts = [f"{subject} {f['need']} urgent help.", f"{subject} {f['need']} help urgently.",
                  f"{subject} {f['be']} in need of urgent help."]
        if signer:
            firsts += ["Please help me!", "Help me, please!", "Please help me urgently."]
    rest = dict(slots)
    care = [c for c in slots.get("care", []) if c != "Ambulance"]
    if care:
        rest["care"] = care
    else:
        rest.pop("care", None)
    extras = medical_sentences(rest)
    if not extras:
        return firsts
    return [f"{a} {b}" for a in firsts for b in extras]


def add_emergency_inputs(cands, dropped, rng):
    bases = [["Help"], ["Ambulance"], ["Help", "Ambulance"]]
    symptom_options = [[], ["Fever"], ["Cough"], ["Headache"], ["Sick"], ["Fever", "Sick"]]
    care_options = [[], ["Doctor"], ["Hospital"], ["Medicine"]]
    for base in bases:
        for who in WHO_ONE:
            for symptom in symptom_options:
                for care in care_options:
                    if "Ambulance" in base and who and not symptom and not care:
                        continue                  # the template would drop this person
                    words = who + base + symptom + care
                    add_candidate(cands, dropped, "EMERGENCY_HELP", words,
                                  emergency_variants(words), rng,
                                  guard_ignore=("Help",) if "Ambulance" in base else ())


# ── Intent: GENERAL_HELP ─────────────────────────────────────
def help_variants(words):
    slots, subject, f, when = context(words)
    ext = " with the book" if "Book" in words else " with reading" if "Read" in words else ""
    out = fill(subject, ["{need} help" + ext, "{need} some help" + ext, "{need} your help" + ext,
                         "{be} in need of help" + ext, "{need} a bit of help" + ext], f, when)
    if subject == "I" and "Yesterday" not in words:           # requests only for the signer
        w = f" {when}" if when else ""
        out += [f"Can you help me{ext}{w}?", f"Could you help me{ext}{w}?",
                f"Could you please help me{ext}{w}?", f"Would you help me{ext}{w}?",
                f"Please help me{ext}{w}.", _contract(f"I would like some help{ext}{w}.")]
    return out


def add_help_inputs(cands, dropped, rng):
    for who in WHO_ALL:
        for extra in ([], ["Book"], ["Read"]):
            for when in WHEN_ALL:
                words = ["Help"] + who + extra + when
                add_candidate(cands, dropped, "GENERAL_HELP", words, help_variants(words), rng)


# ── Intent: ASK_INFORMATION ──────────────────────────────────
def ask_frames(q, x, be, can_find):
    ql = q.lower()
    frames = [f"{q} {be} {x}?", f"Could you tell me {ql} {x} {be}?",
              f"Can you tell me {ql} {x} {be}?", f"Do you know {ql} {x} {be}?",
              f"Please tell me {ql} {x} {be}.", f"I would like to know {ql} {x} {be}.",
              f"Excuse me, {ql} {be} {x}?", f"Excuse me, could you tell me {ql} {x} {be}?",
              f"Excuse me, do you know {ql} {x} {be}?", f"Sorry, {ql} {be} {x}?",
              f"Please could you tell me {ql} {x} {be}?", f"Can I ask {ql} {x} {be}?",
              f"Would you mind telling me {ql} {x} {be}?",
              f"I want to know {ql} {x} {be}.", f"Tell me {ql} {x} {be}, please."]
    frames[0] = f"{q} {be} {x}?"
    if q == "Where" and can_find:
        frames.append(f"Where can I find {x}?")
    return [_contract(fr) for fr in frames]


def ask_variants(words):
    slots = _slots_for(words)
    if "Time" in words:
        out = ["What time is it?", "Do you know what time it is?",
               "Could you tell me what time it is?", "Excuse me, what time is it?",
               "Sorry, what time is it?", "Please tell me what time it is."]
        return out if "What" in words else out + ["Could you tell me the time?", "Please tell me the time."]
    q = words[0]
    if len(words) == 1:
        return ask_frames(q, "it", "is", False)
    if all(w in PEOPLE for w in words[1:]):
        text, person = _subject(slots)
        x, be = _mid(text), BE[person]
    else:
        x, be = TARGET_NOUN[words[1]], "is"
    return ask_frames(q, x, be, x.startswith(("the ", "my ", "you")))


def add_ask_inputs(cands, dropped, rng):
    things = ["Doctor", "Nurse", "Medicine", "Injection", "Bandage", "Hospital",
              "Ambulance", "Book", "Water", "Home"]
    lists = ([["Where", t] for t in things]
             + [["Where", p] for p in PEOPLE]
             + [["Where", "Mother", "Father"], ["Where", "Elder Brother", "Elder Sister"],
                ["Where", "Mother", "Elder Sister"], ["Where", "Father", "Elder Brother"]]
             + [["Who", p] for p in PEOPLE] + [["Who", "Doctor"], ["Who", "Nurse"]]
             + [["What", t] for t in ("Medicine", "Injection", "Bandage", "Book", "Water")]
             + [[q] for q in ("Where", "What", "Who", "When")]
             + [["What", "Time"], ["Time"]])
    for words in lists:
        add_candidate(cands, dropped, "ASK_INFORMATION", words, ask_variants(words), rng)


# ── Intent: MOVEMENT_DIRECTION ───────────────────────────────
MOVE_PLACES = {"Come": [None, "Here", "Home"],
               "Go": [None, "Here", "Home", "Left", "Right"]}


def movement_variants(words):
    slots, subject, f, when = context(words)
    action = "come" if "Come" in words else "go"
    place = next((PLACE_PHRASE[w] for w in words if w in PLACE_PHRASE), "")
    clause = f"{action} {place}".strip()
    if not slots.get("who"):                                  # an instruction
        t = f" {when}" if when else ""
        return [f"Please {clause}{t}.", f"{clause.capitalize()}{t}, please.",
                f"Could you {clause}{t}?", f"Could you please {clause}{t}?"]
    return fill(subject, ["{want} to " + clause, "{like} to " + clause], f, when)


def add_movement_inputs(cands, dropped, rng):
    for who in WHO_ALL:
        whens = WHEN_ALL if who else WHEN_ALL[:3]             # instructions have no past tense
        for action, places in MOVE_PLACES.items():
            for place in places:
                for when in whens:
                    words = who + [action] + ([place] if place else []) + when
                    add_candidate(cands, dropped, "MOVEMENT_DIRECTION", words,
                                  movement_variants(words), rng)


# ── Intent: BASIC_NEED ───────────────────────────────────────
def basic_need_variants(words):
    slots, subject, f, when = context(words)
    past = "Yesterday" in words
    eat, water = "Eat" in words, "Water" in words
    if eat and water:
        if past:
            t = ["{want} to eat and {want} some water", "{want} to eat and {want} water"]
        else:
            t = ["{like} to eat and have some water", "{want} to eat and {want} some water",
                 "{want} to eat and {like} some water", "{want} something to eat and some water"]
    elif eat:
        t = ["{want} to eat", "{like} to eat", "{want} something to eat", "{like} something to eat",
             "{want} to have something to eat"]
    else:
        t = ["{want} water", "{like} water", "{want} some water", "{like} some water",
             "{want} to have some water"]
    out = fill(subject, t, f, when)
    if subject == "I" and not when:                           # requests, signer only
        if eat and water:
            out += ["Can I have something to eat and some water?"]
        elif eat:
            out += ["Can I have something to eat?", "Could I have something to eat, please?"]
        else:
            out += ["Can I have some water?", "Could I have some water, please?",
                    "May I have some water?"]
    return out


def add_need_inputs(cands, dropped, rng):
    for need in (["Eat"], ["Water"], ["Eat", "Water"]):
        for who in WHO_ALL:
            for when in WHEN_ALL:
                words = who + need + when
                add_candidate(cands, dropped, "BASIC_NEED", words, basic_need_variants(words), rng)


# ── Intent: ACTIVITY ─────────────────────────────────────────
def activity_variants(words):
    slots, subject, f, when = context(words)
    play, read, book = "Play" in words, "Read" in words, "Book" in words
    bk = " the book" if (read and book) else ""
    if play and read:
        t = ["{want} to play and {want} to read" + bk, "{want} to play and read" + bk,
             "{like} to play and read" + bk]
    elif play:
        t = ["{want} to play", "{like} to play"]
    else:
        t = ["{want} to read" + bk, "{like} to read" + bk]
        if not bk:
            t.append("{want} to do some reading")
    return fill(subject, t, f, when)


def add_activity_inputs(cands, dropped, rng):
    sets = [["Play"], ["Read"], ["Read", "Book"], ["Play", "Read"], ["Play", "Read", "Book"]]
    for activity in sets:
        for who in WHO_ALL:
            for when in WHEN_ALL:
                words = who + activity + when
                add_candidate(cands, dropped, "ACTIVITY", words, activity_variants(words), rng)


# ── Intent: EXPRESS_STATE ────────────────────────────────────
def state_variants(words):
    slots, subject, f, when = context(words)
    qs = " and ".join(QUALITY_WORD[w] for w in words if w in QUALITY_WORD)
    preds = ["{feel} " + qs, "{be} feeling " + qs]
    if qs == "good":
        preds.append("{be} doing good")
    return fill(subject, preds, f, when)


def add_state_inputs(cands, dropped, rng):
    for qualities in (["Good"], ["Bad"], ["Strong"], ["Good", "Strong"]):
        for who in WHO_ALL:
            for when in ([], ["Today"], ["Yesterday"]):
                words = who + qualities + when
                add_candidate(cands, dropped, "EXPRESS_STATE", words, state_variants(words), rng)


# ── Intents: GREETING, ANSWER_YES_NO, UNCLEAR ────────────────
def add_greeting_inputs(cands, dropped, rng):
    add_candidate(cands, dropped, "GREETING", ["Namaste"],
                  ["Hello.", "Hello, namaste.", "Namaste, hello.", "Hi.", "Hello there.",
                   "Hi, namaste."], rng)


def add_yes_no_inputs(cands, dropped, rng):
    add_candidate(cands, dropped, "ANSWER_YES_NO", ["Yes"],
                  ["Yes, that is right.", "Yes, that is correct.", "Yes, it is."], rng)
    add_candidate(cands, dropped, "ANSWER_YES_NO", ["No"],
                  ["No, that is not right.", "No, that is not correct.", "No, it is not."], rng)


def add_unclear_inputs(cands, dropped, rng, how_many=600):
    pool, seen = list(SIGNS), set()
    attempts = 0
    while len(seen) < how_many and attempts < how_many * 50:
        attempts += 1
        words = tuple(rng.sample(pool, rng.choice((2, 3))))
        if tuple(sorted(words)) in seen:           # same signs in another order = same input text
            continue
        seen.add(tuple(sorted(words)))
        add_candidate(cands, dropped, "UNCLEAR", list(words), [UNCLEAR_QUESTION], rng,
                      use_base=False, guard=False)


# ── Building rows ────────────────────────────────────────────
def add_candidate(cands, dropped, intent, words, variants, rng,
                  use_base=True, guard=True, guard_ignore=()):
    """Store one input with all its valid target sentences (safe template sentence first)."""
    missing = [w for w in words if w not in SIGNS]
    if missing:
        raise SystemExit(f"Sign(s) {missing} are not in SIGNS (src/intent/knowledge.py). "
                         f"Paste this message back so we can fix the word list.")
    slots = _slots_for(words)
    slotted = {v for values in slots.values() for v in values}
    signs = [w for w in words if w not in slotted]

    template_has_past = intent in {"MEDICAL_COMPLAINT", "MEDICAL_CARE_REQUEST"}
    base = None
    if use_base and (template_has_past or "Yesterday" not in words):
        base = build_sentence(intent, slots, words)

    extras = []
    for v in variants:
        if v and v != base and v not in extras:
            extras.append(v)
    rng.shuffle(extras)

    targets = []
    for t in ([base] if base else []) + extras:
        if guard and not has_keywords(t, words, guard_ignore):
            dropped[intent] += 1
            continue
        if t not in targets:
            targets.append(t)
    if targets:
        cands[intent].append((encode_input(intent, slots, signs), targets))


def allocate(cands, target, rng):
    """Pick rows breadth-first: every input gets its 1st target before any gets a 2nd, and so on."""
    order = list(range(len(cands)))
    rng.shuffle(order)
    picked, level = [], 0
    while len(picked) < target:
        added = False
        for i in order:
            text, targets = cands[i]
            if level < len(targets):
                picked.append((text, targets[level]))
                added = True
                if len(picked) == target:
                    break
        if not added:
            break
        level += 1
    return picked


def build_rows(intent, cands, rng):
    picked = allocate(cands, min(TARGET_ROWS[intent], MAX_ROWS), rng)
    rows = [{"intent": intent, "input": i, "target": t} for i, t in picked]
    unique = len(rows)
    repeated = 0
    while rows and len(rows) < MIN_ROWS:                      # tiny intents: repeat rows
        row = dict(rows[repeated % unique], is_repeat=True)
        rows.append(row)
        repeated += 1
    stats = {"inputs": len(cands),
             "possible_rows": sum(len(t) for _, t in cands),
             "target_rows": TARGET_ROWS[intent],
             "rows": len(rows), "unique_rows": unique, "repeated_rows": repeated}
    return rows, stats


# ── Reports and saving ───────────────────────────────────────
def unused_signs(rows):
    """Signs from knowledge.py that appear in no training input."""
    used = set()
    for text in {r["input"] for r in rows}:
        for part in text.replace("generate sentence: ", "").split(" | ")[1:]:
            _, _, values = part.partition(": ")
            used.update(values.split(" + "))
    return [w for w in SIGNS if w not in used]


def save_outputs(rows, stats, unused):
    """Write the dataset, the build settings and the readable rules to OUT_DIR."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    built_at = datetime.now().isoformat(timespec="seconds")

    with open(OUT_DIR / "dataset_all.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    info = {"built_at": built_at, "seed": SEED, "min_rows": MIN_ROWS, "max_rows": MAX_ROWS,
            "slot_order": SLOT_ORDER, "total_rows": len(rows), "per_intent": stats,
            "signs_not_used": unused}
    with open(OUT_DIR / "build_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)

    lines = ["# Sentence generation: dataset rules", "",
             f"Built: {built_at} | seed {SEED} | {len(rows)} rows | per intent {MIN_ROWS}-{MAX_ROWS}", "",
             "Every input's first target is the safe template sentence from src/intent/templates.py,",
             "except 'Yesterday' inputs of non-medical intents (the template has no past tense there).",
             "Rows are picked breadth-first: every input gets 1 target before any gets 2, and so on.",
             "A target is dropped if it loses a sign's word. Intents with too few distinct inputs",
             "are filled up to the minimum by repeating rows (marked is_repeat).", ""]
    for rule in RULES:
        lines += [f"## {rule['intent']}"]
        lines += [f"- Shape: {s}" for s in rule["shapes"]]
        lines += [f"- Phrasing: {p}" for p in rule["phrasings"]]
        lines += [f"- Note: {n}" for n in rule["notes"]]
        s = stats[rule["intent"]]
        lines.append(f"- Result: {s['inputs']} inputs, {s['unique_rows']} unique rows, "
                     f"{s['repeated_rows']} repeated, {s['rows']} total "
                     f"({s['dropped_by_keyword_check']} dropped by the keyword check)")
        lines.append("")
    lines += ["## Coverage", f"Signs in knowledge.py that are in no training input: {', '.join(unused) or 'none'}", ""]
    with open(OUT_DIR / "rules.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


BUILDERS = [
    ("MEDICAL_COMPLAINT", add_complaint_inputs),
    ("MEDICAL_CARE_REQUEST", add_care_request_inputs),
    ("EMERGENCY_HELP", add_emergency_inputs),
    ("GENERAL_HELP", add_help_inputs),
    ("ASK_INFORMATION", add_ask_inputs),
    ("MOVEMENT_DIRECTION", add_movement_inputs),
    ("BASIC_NEED", add_need_inputs),
    ("ACTIVITY", add_activity_inputs),
    ("EXPRESS_STATE", add_state_inputs),
    ("GREETING", add_greeting_inputs),
    ("ANSWER_YES_NO", add_yes_no_inputs),
    ("UNCLEAR", add_unclear_inputs),
]


def main():
    assert all(MIN_ROWS <= TARGET_ROWS[i] <= MAX_ROWS for i, _ in BUILDERS), \
        "TARGET_ROWS must stay within MIN_ROWS..MAX_ROWS"
    rng = random.Random(SEED)
    rows, stats, dropped = [], {}, Counter()
    for intent, builder in BUILDERS:
        cands = defaultdict(list)
        builder(cands, dropped, rng)
        new_rows, stat = build_rows(intent, cands[intent], rng)
        stat["dropped_by_keyword_check"] = dropped[intent]
        rows += new_rows
        stats[intent] = stat

    unused = unused_signs(rows)
    save_outputs(rows, stats, unused)

    print(f"{'intent':<22}{'inputs':>7}{'possible':>9}{'rows':>7}{'unique':>8}{'repeat':>8}{'dropped':>9}")
    for intent, s in stats.items():
        print(f"{intent:<22}{s['inputs']:>7}{s['possible_rows']:>9}{s['rows']:>7}"
              f"{s['unique_rows']:>8}{s['repeated_rows']:>8}{s['dropped_by_keyword_check']:>9}")
    unique_total = sum(s["unique_rows"] for s in stats.values())
    print(f"\nTOTAL: {len(rows)} rows ({unique_total} unique, {len(rows) - unique_total} repeated)")
    print(f"Saved to: {OUT_DIR}")
    print(f"Signs in no training input: {unused}")

    for intent, _ in BUILDERS:
        group = [r for r in rows if r["intent"] == intent]
        print(f"\n--- {intent} ---")
        for row in rng.sample(group, min(3, len(group))):
            print(row["input"])
            print("   ->", row["target"])

    past = [r for r in rows if r["intent"] not in MEDICAL and "when: Yesterday" in r["input"]]
    print("\n--- Yesterday inputs (non-medical) ---")
    for row in rng.sample(past, min(6, len(past))):
        print(row["input"])
        print("   ->", row["target"])


if __name__ == "__main__":
    main()