# src/utils/devanagari.py
"""Draw Nepali (Devanagari) text onto OpenCV frames.

cv2.putText only knows basic Latin letters, so Nepali is drawn with Pillow instead.
Devanagari needs two things: a font that contains the letters, and Pillow's Raqm layout
engine, which joins consonants into conjuncts and places vowel signs correctly.

Render test (writes logs/nepali_render_test.png):
    python -m src.utils.devanagari
"""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, features

ROOT = Path(__file__).resolve().parents[2]

# The first font that exists is used. To prefer Noto Sans Devanagari, put
# NotoSansDevanagari-Regular.ttf into assets/fonts/ in the project.
FONT_CANDIDATES = [
    ROOT / "assets" / "fonts" / "NotoSansDevanagari-Regular.ttf",
    Path(r"C:\Windows\Fonts\Nirmala.ttf"),
    Path(r"C:\Windows\Fonts\Nirmala.ttc"),
    Path(r"C:\Windows\Fonts\mangal.ttf"),
]

_warned = False


def raqm_available():
    return features.check("raqm")


def load_font(size=26):
    global _warned
    if not raqm_available() and not _warned:
        print("WARNING: Pillow's Raqm layout is not available, so Devanagari letters may be joined "
              "wrongly (broken vowel signs and conjuncts). See the notes about Raqm.")
        _warned = True

    for path in FONT_CANDIDATES:
        if path.exists():
            return ImageFont.truetype(str(path), size)

    tried = "\n  ".join(str(path) for path in FONT_CANDIDATES)
    raise FileNotFoundError(
        f"No Devanagari font found. Tried:\n  {tried}\n"
        "Copy a font such as NotoSansDevanagari-Regular.ttf into assets\\fonts\\ and try again."
    )


# Split text into lines that fit max_width pixels, breaking only between words.
def wrap_text(text, font, max_width):
    lines, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if line and font.getlength(trial) > max_width:
            lines.append(line)
            line = word
        else:
            line = trial
    if line:
        lines.append(line)
    return lines


# Draw wrapped Unicode text on a BGR frame, in place, over a darkened background box.
# Only the small box is converted to Pillow and back, so this stays fast in a video loop.
def draw_text_block(frame, text, origin, font, color=(255, 255, 255),
                    max_width=None, max_lines=2, padding=6):
    height, width = frame.shape[:2]
    x, y = origin
    if not text or x >= width or y >= height:
        return frame

    max_width = max_width or (width - x)
    lines = wrap_text(text, font, max_width - 2 * padding)[:max_lines]
    if not lines:
        return frame

    ascent, descent = font.getmetrics()
    line_height = ascent + descent + 4
    box_width = int(max(font.getlength(line) for line in lines)) + 2 * padding
    box_height = line_height * len(lines) + 2 * padding

    roi = frame[y:min(height, y + box_height), x:min(width, x + box_width)]   # a view of the frame
    roi //= 4                                                                  # darken for readability

    image = Image.fromarray(np.ascontiguousarray(roi[:, :, ::-1]))             # BGR -> RGB
    draw = ImageDraw.Draw(image)
    rgb = (color[2], color[1], color[0])
    for index, line in enumerate(lines):
        draw.text((padding, padding + index * line_height), line, font=font, fill=rgb)

    roi[:] = np.asarray(image)[:, :, ::-1]                                     # RGB -> BGR, back in place
    return frame


def _render_test():
    samples = ["नमस्ते", "मलाई ज्वरो आएको छ।", "कृपया एम्बुलेन्स बोलाउनुहोस्।", "अस्पताल कहाँ छ?"]
    canvas = np.full((70 * len(samples) + 20, 700, 3), 110, dtype=np.uint8)
    font = load_font(30)
    for index, text in enumerate(samples):
        draw_text_block(canvas, text, (10, 10 + index * 70), font, (0, 255, 0))

    out = ROOT / "logs" / "nepali_render_test.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), canvas)
    print(f"Raqm layout available: {raqm_available()}")
    print(f"Saved {out}. Open it and check that the letters, vowel signs and joined letters look right.")


if __name__ == "__main__":
    _render_test()