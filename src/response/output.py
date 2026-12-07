# src/response/output.py
"""Decides what to show and speak for each result, in English or Nepali mode.

    English mode: show the English sentence, speak it in English. No translation at all.
    Nepali mode:  show the English sentence and its Nepali (Devanagari) translation,
                  speak the Nepali.

A sentence is only spoken once it is confident. If the intent module is unsure, the sentence
is kept as "pending" (shown, not spoken) until the signer answers the question with Yes.
"""

from src.response.speech import ENGLISH, NEPALI, Speaker

__all__ = ["ENGLISH", "NEPALI", "OutputManager"]

NO_SPEECH_INTENTS = {"UNCLEAR"}      # "please sign again" is a message to the signer: screen only


def _load_translator():
    from src.response.translator import NepaliTranslator      # loaded only if Nepali is chosen
    return NepaliTranslator()


class OutputManager:
    # speaker and translator_factory can be replaced, which is how this class is tested.
    def __init__(self, mode=ENGLISH, speaker=None, translator_factory=None):
        self.speaker = speaker or Speaker()
        self._translator_factory = translator_factory or _load_translator
        self._translator = None
        self.mode = ENGLISH
        self.english = None          # sentence on screen
        self.nepali = None           # its translation (Nepali mode only)
        self.confirmed = False       # True = confident (green), False = a guess (orange)
        self.pending = None          # an unconfirmed sentence waiting for the signer's Yes/No
        self.set_mode(mode)

    # ── Mode ─────────────────────────────────────────────────
    # Returns True if the mode is now the requested one. Loading Nepali the first time is slow.
    def set_mode(self, mode):
        if mode == NEPALI and self._translator is None:
            print("Loading the English-to-Nepali translator (the first time takes a while)...")
            try:
                self._translator = self._translator_factory()
            except Exception as error:
                print(f"Could not load the Nepali translator, staying in English: {error}")
                return False
        self.mode = mode
        self.nepali = self._translate(self.english) if mode == NEPALI and self.english else None
        return True

    def toggle_mode(self):
        self.set_mode(NEPALI if self.mode == ENGLISH else ENGLISH)
        return self.mode

    def _translate(self, text):
        try:
            return self._translator.translate(text) or None
        except Exception as error:
            print(f"Translation failed: {error}")
            return None

    # ── Results ──────────────────────────────────────────────
    # result: the intent reasoner's dict. sentence_out: the SentenceGenerator's dict.
    def handle(self, result, sentence_out):
        text = (sentence_out or {}).get("text")
        if not text:
            return
        intent = result["intent"]

        # A Yes/No that answers the question we just asked about a pending sentence.
        reply = result.get("in_reply_to") or {}
        answer = result.get("answer")
        if intent == "ANSWER_YES_NO" and self.pending and reply.get("kind") == "confirmation" \
                and answer in ("yes", "no"):
            if answer == "yes":
                self._show(self.pending, confirmed=True, speak=True)
            else:
                self._clear_display()
            self.pending = None
            return

        if intent in NO_SPEECH_INTENTS:
            self.pending = None
            self._show(text, confirmed=False, speak=False)
        elif result["needs_confirmation"]:
            self.pending = text
            self._show(text, confirmed=False, speak=False)
        else:
            self.pending = None
            self._show(text, confirmed=True, speak=True)

    def _show(self, text, confirmed, speak):
        self.english, self.confirmed = text, confirmed
        self.nepali = self._translate(text) if self.mode == NEPALI else None
        if speak:
            if self.nepali:
                self.speaker.say(self.nepali, NEPALI)
            else:
                self.speaker.say(text, ENGLISH)         # English mode, or the translation failed

    def _clear_display(self):
        self.english = self.nepali = None
        self.confirmed = False

    def reset(self):
        self._clear_display()
        self.pending = None

    def close(self, wait=False):
        self.speaker.close(wait=wait)