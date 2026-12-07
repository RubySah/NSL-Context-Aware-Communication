# src/response/generator.py
"""Turn one intent result into the English sentence to show and speak.

Flow for each result from IntentReasoner.reason():
    1. UNCLEAR, greetings and Yes/No: use the rule-based text (T5 adds nothing there).
    2. Everything else: build the T5 input, let T5 write a sentence, then run the safety checks.
    3. If a check fails (a sign was dropped, or something was invented), use the template
       sentence from the intent module instead.
"""

from pathlib import Path

import torch
from transformers import AutoTokenizer, T5ForConditionalGeneration

from src.intent.templates import UNCLEAR_QUESTION
from src.response.checks import extra_signs, missing_signs
from src.response.input_format import build_input

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models" / "sentence_generator" / "t5_small"

MAX_INPUT_LEN = 128
MAX_NEW_TOKENS = 64

# These never go to T5: the answer is fixed, or the template is already perfect.
RULE_BASED = {"UNCLEAR", "GREETING", "ANSWER_YES_NO"}


class SentenceGenerator:
    def __init__(self, model_dir=MODEL_DIR, device=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = T5ForConditionalGeneration.from_pretrained(model_dir).to(self.device).eval()
        self._cache = {}            # same input text -> same sentence, so no need to run T5 twice

    # Run T5 on one input text with greedy decoding (always the most likely next token).
    @torch.inference_mode()
    def _t5(self, text):
        if text not in self._cache:
            batch = self.tokenizer(text, truncation=True, max_length=MAX_INPUT_LEN,
                                   return_tensors="pt").to(self.device)
            ids = self.model.generate(**batch, max_new_tokens=MAX_NEW_TOKENS, num_beams=1, do_sample=False)
            self._cache[text] = self.tokenizer.decode(ids[0], skip_special_tokens=True).strip()
        return self._cache[text]

    # result: the dict returned by IntentReasoner.reason().
    def generate(self, result):
        intent = result["intent"]
        template = result.get("sentence")
        words = result.get("words") or []

        def answer(text, source, problems=(), t5_text=None, input_text=None):
            return {"text": text, "source": source, "problems": list(problems), "template": template,
                    "t5": t5_text, "input": input_text}

        if intent == "UNCLEAR":
            return answer(result.get("confirmation_question") or UNCLEAR_QUESTION, "rule")
        if intent in RULE_BASED:
            return answer(template, "rule") if template else answer(UNCLEAR_QUESTION, "rule")
        if not template or not words:
            return answer(template or UNCLEAR_QUESTION, "template", ["nothing to give T5"])

        try:
            input_text = build_input(intent, words)
        except KeyError as error:
            return answer(template, "template", [f"unknown sign {error}"])

        t5_text = self._t5(input_text)
        problems = []
        if not t5_text:
            problems.append("T5 wrote nothing")
        problems += [f"dropped {sign}" for sign in missing_signs(words, t5_text, intent)]
        problems += [f"invented {sign}" for sign in extra_signs(words, t5_text)]

        if problems:
            return answer(template, "template", problems, t5_text, input_text)
        return answer(t5_text, "t5", [], t5_text, input_text)