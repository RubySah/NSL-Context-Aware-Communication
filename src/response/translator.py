# src/response/translator.py
"""Translate the English sentence into Nepali (Devanagari script) with NLLB-200.

Demo (translates sample sentences, prints them, saves logs/nepali_translation_test.png):
    python -m src.response.translator
"""

from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from src.utils.devanagari import draw_text_block, load_font

MODEL_NAME = "facebook/nllb-200-distilled-600M"
SOURCE_LANG = "eng_Latn"      # NLLB language codes: language + script
TARGET_LANG = "npi_Deva"      # Nepali, Devanagari script

ROOT = Path(__file__).resolve().parents[2]


class NepaliTranslator:
    def __init__(self, device=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, src_lang=SOURCE_LANG)

        model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
        if self.device.type == "cuda":
            model = model.half()            # 16-bit numbers: half the GPU memory, faster
        self.model = model.to(self.device).eval()

        # NLLB is told which language to write by forcing the first output token.
        self.target_id = self.tokenizer.convert_tokens_to_ids(TARGET_LANG)
        if self.target_id == self.tokenizer.unk_token_id:
            raise ValueError(f"The tokenizer does not know the language code {TARGET_LANG!r}.")

        self._cache = {}                    # same English sentence -> same Nepali sentence

    @torch.inference_mode()
    def translate(self, text):
        text = (text or "").strip()
        if not text:
            return ""
        if text not in self._cache:
            inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
            ids = self.model.generate(**inputs, forced_bos_token_id=self.target_id,
                                      num_beams=4, max_new_tokens=128)
            self._cache[text] = self.tokenizer.batch_decode(ids, skip_special_tokens=True)[0].strip()
        return self._cache[text]


SAMPLES = [
    "I have a fever.",
    "Please call an ambulance.",
    "I need urgent help.",
    "Where is the hospital?",
    "My mother needs a doctor.",
    "I want to go home.",
    "Could you please sign that again?",
    "Namaste.",
]


def _demo():
    translator = NepaliTranslator()
    font = load_font(26)
    canvas = np.full((len(SAMPLES) * 90 + 20, 900, 3), 110, dtype=np.uint8)

    for index, english in enumerate(SAMPLES):
        nepali = translator.translate(english)
        print(f"{english:<38} -> {nepali}")
        top = 10 + index * 90
        draw_text_block(canvas, english, (10, top), font, (255, 255, 255), max_lines=1)
        draw_text_block(canvas, nepali, (10, top + 40), font, (0, 255, 0), max_lines=1)

    out = ROOT / "logs" / "nepali_translation_test.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), canvas)
    print(f"\nSaved {out}. Open it to read the Nepali the way it will look on screen.")


if __name__ == "__main__":
    _demo()