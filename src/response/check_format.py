# src/response/check_format.py
"""Check that build_input() recreates every dataset input exactly.

For each input in train/val/test: read out its intent and signs, shuffle the signs (the live
system receives them in whatever order they were signed), rebuild the text, compare.

Run from the project root:
    python -m src.response.check_format
"""

import json
import random
from collections import defaultdict

from src.response.checks import parse_input
from src.response.input_format import SLOT_ORDER, build_input
from src.response.train_t5 import DATA_DIR, load_pairs

SHOW_PER_INTENT = 3


def main():
    info = json.loads((DATA_DIR / "build_info.json").read_text(encoding="utf-8"))
    if info["slot_order"] != SLOT_ORDER:
        print(f"WARNING: SLOT_ORDER differs from build_info.json: {info['slot_order']}")

    rng = random.Random(0)
    stats = defaultdict(lambda: [0, 0])          # intent -> [matches, total]
    mismatches = defaultdict(list)
    skipped = 0

    for split in ("train", "val", "test"):
        for source in sorted({source for source, _ in load_pairs(DATA_DIR / f"{split}.jsonl")}):
            intent, signs = parse_input(source)
            if intent == "UNCLEAR":              # random sign order, fixed answer, T5 is never used
                skipped += 1
                continue
            shuffled = signs[:]
            rng.shuffle(shuffled)

            try:
                rebuilt = build_input(intent, shuffled)
            except KeyError as error:
                rebuilt = f"<unknown sign {error}>"

            ok = rebuilt == source
            stats[intent][0] += ok
            stats[intent][1] += 1
            if not ok and len(mismatches[intent]) < SHOW_PER_INTENT:
                mismatches[intent].append((source, rebuilt))

    print(f"{'Intent':<24}{'matching':>10}{'total':>8}")
    print("-" * 42)
    for intent in sorted(stats, key=str):
        matched, total = stats[intent]
        print(f"{str(intent):<24}{matched:>10}{total:>8}")
    matched = sum(m for m, _ in stats.values())
    total = sum(t for _, t in stats.values())
    print("-" * 42)
    print(f"{'ALL':<24}{matched:>10}{total:>8}")
    print(f"(UNCLEAR skipped: {skipped} inputs. The dataset wrote their signs in random order and the "
          f"answer is always the same question, so the live system never sends them to T5.)")

    for intent, pairs in mismatches.items():
        print(f"\nMismatches for {intent}:")
        for original, rebuilt in pairs:
            print(f"  dataset: {original}\n  rebuilt: {rebuilt}\n")


if __name__ == "__main__":
    main()