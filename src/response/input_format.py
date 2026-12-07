# src/response/input_format.py
"""Turn the intent module's result into the exact text T5 was trained on.

The dataset looks like:
    generate sentence: intent: BASIC_NEED | who: I or Me + Mother | when: Yesterday | thing: Water

T5 only understands this exact layout, so the live system must build it the same way.
"""

from src.intent.knowledge import SIGNS

PREFIX = "generate sentence:"

# Same order as "slot_order" in data/sentence_generation/build_info.json.
# Signs that have no slot in knowledge.py (Help, Namaste, Yes, No) go last, under "signs".
SLOT_ORDER = ["who", "symptom", "care", "action", "place", "when", "question_type", "quality", "thing"]
NO_SLOT = "signs"

# Words inside one slot are written in the order of knowledge.py's SIGNS table,
# whatever order the person signed them in. This keeps one input per meaning.
SIGN_RANK = {name: rank for rank, name in enumerate(SIGNS)}


# intent: e.g. "MEDICAL_COMPLAINT"; words: sign names, e.g. ["Fever", "I or Me"] (any order).
def build_input(intent, words):
    slots = {}
    for word in sorted(set(words), key=SIGN_RANK.__getitem__):    # KeyError for an unknown sign
        slots.setdefault(SIGNS[word]["slot"] or NO_SLOT, []).append(word)

    parts = [f"intent: {intent}"]
    parts += [f"{slot}: {' + '.join(slots[slot])}" for slot in SLOT_ORDER + [NO_SLOT] if slot in slots]
    return f"{PREFIX} " + " | ".join(parts)
