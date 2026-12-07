"""Splits dataset_all.jsonl into train / val / test, by input (not by row).

All rows that share one input text stay together in the same file, so the model is
never validated or tested on an input it saw during training. The split is done
separately inside every intent, so each intent appears in val and test.
Repeated rows (is_repeat) and intents with too few distinct inputs stay in train.
"""
import json
import random
from collections import defaultdict
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "sentence_generation"
SEED = 42
VAL_FRACTION = 0.10             # share of each intent's INPUTS used for validation
TEST_FRACTION = 0.10            # share of each intent's INPUTS used for the final test
MIN_INPUTS_TO_SPLIT = 20        # fewer distinct inputs than this -> everything stays in train


def read_rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_rows(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    rows = read_rows(DATA_DIR / "dataset_all.jsonl")
    rng = random.Random(SEED)

    groups = defaultdict(lambda: defaultdict(list))     # intent -> input text -> its rows
    repeats = defaultdict(list)                         # intent -> repeated rows
    for row in rows:
        if row.get("is_repeat"):
            repeats[row["intent"]].append(row)
        else:
            groups[row["intent"]][row["input"]].append(row)

    train, val, test, info = [], [], [], {}
    for intent in sorted(groups):
        inputs = sorted(groups[intent])                 # sorted first: same split whatever the file order
        rng.shuffle(inputs)
        n = len(inputs)
        if n < MIN_INPUTS_TO_SPLIT:
            n_val = n_test = 0
        else:
            n_val = max(1, round(n * VAL_FRACTION))
            n_test = max(1, round(n * TEST_FRACTION))
        parts = {"val": inputs[:n_val],
                 "test": inputs[n_val:n_val + n_test],
                 "train": inputs[n_val + n_test:]}
        target = {"train": train, "val": val, "test": test}
        for name, chosen in parts.items():
            for text in chosen:
                target[name] += groups[intent][text]
        train += repeats[intent]                        # repeats only ever go to train
        info[intent] = {
            "inputs": {k: len(v) for k, v in parts.items()},
            "rows": {"train": sum(len(groups[intent][t]) for t in parts["train"]) + len(repeats[intent]),
                     "val": sum(len(groups[intent][t]) for t in parts["val"]),
                     "test": sum(len(groups[intent][t]) for t in parts["test"])},
            "split": n >= MIN_INPUTS_TO_SPLIT,
        }

    # Safety check: no input text may appear in two files.
    seen = {name: {r["input"] for r in part} for name, part in (("train", train), ("val", val), ("test", test))}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = seen[a] & seen[b]
        assert not overlap, f"{len(overlap)} inputs appear in both {a} and {b}, e.g. {next(iter(overlap))}"

    rng.shuffle(train)
    write_rows(DATA_DIR / "train.jsonl", train)
    write_rows(DATA_DIR / "val.jsonl", val)
    write_rows(DATA_DIR / "test.jsonl", test)
    with open(DATA_DIR / "split_info.json", "w", encoding="utf-8") as f:
        json.dump({"seed": SEED, "val_fraction": VAL_FRACTION, "test_fraction": TEST_FRACTION,
                   "min_inputs_to_split": MIN_INPUTS_TO_SPLIT,
                   "totals": {"train": len(train), "val": len(val), "test": len(test)},
                   "per_intent": info}, f, indent=2, ensure_ascii=False)

    print(f"{'intent':<22}{'inputs tr/val/test':>20}{'rows tr/val/test':>22}")
    for intent, s in info.items():
        i, r = s["inputs"], s["rows"]
        print(f"{intent:<22}{i['train']:>8}/{i['val']}/{i['test']:<6}{r['train']:>10}/{r['val']}/{r['test']}")
    print(f"\nTRAIN: {len(train)} rows | VAL: {len(val)} rows | TEST: {len(test)} rows")
    unsplit = [k for k, s in info.items() if not s["split"]]
    if unsplit:
        print(f"All in train (too few distinct inputs): {', '.join(unsplit)}")
    print("Check passed: no input text appears in two files.")
    print(f"Saved to: {DATA_DIR}")


if __name__ == "__main__":
    main()