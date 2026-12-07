# src/response/train_t5.py
"""Fine-tune t5-small on the sentence-generation dataset (CPU friendly).

Run from the project root:
    python -m src.response.train_t5
"""

import json
import random
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, T5ForConditionalGeneration, get_linear_schedule_with_warmup

# ── Settings ─────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "sentence_generation"
OUT_DIR = ROOT / "models" / "sentence_generator" / "t5_small"

MODEL_NAME = "t5-small"
BATCH_SIZE = 32            # on a GPU; lower to 16 if you get an out-of-memory error
EPOCHS = 8
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.01
WARMUP_FRACTION = 0.05      # first 5% of steps ramp the learning rate up from 0
PATIENCE = 2                # stop if validation loss fails to improve this many epochs in a row
MAX_INPUT_LEN = 128         # safety limits; check_tokens() tells you if anything is longer
MAX_TARGET_LEN = 64
DEDUPLICATE_TRAIN = True    # drop exact repeated (input, target) rows; set False to keep them
SEED = 42

# Column names are detected from the first row of train.jsonl. If yours differ, add them here.
INPUT_KEYS = ("input", "source", "src", "prompt", "text", "input_text")
TARGET_KEYS = ("target", "output", "sentence", "tgt", "label", "target_text", "response")


# ── Loading the data ─────────────────────────────────────────
def load_rows(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def find_key(row, candidates, what):
    for key in candidates:
        if key in row and isinstance(row[key], str):
            return key
    raise KeyError(
        f"Could not find the {what} column. The first row has these keys: {list(row)}. "
        f"Add the right one to {'INPUT_KEYS' if what == 'input' else 'TARGET_KEYS'} at the top of this file."
    )


# Returns a list of (input text, target text) pairs.
def load_pairs(path, deduplicate=False):
    rows = load_rows(path)
    if not rows:
        raise ValueError(f"{path} is empty")

    in_key = find_key(rows[0], INPUT_KEYS, "input")
    out_key = find_key(rows[0], TARGET_KEYS, "target")
    pairs = [(row[in_key], row[out_key]) for row in rows]

    if deduplicate:
        pairs = list(dict.fromkeys(pairs))      # keeps the order, removes exact repeats
    return pairs


# ── Turning text into tensors ────────────────────────────────
# Called by the DataLoader for every batch: tokenize, pad to the longest in the batch,
# and hide the padding from the loss by setting those label positions to -100.
def make_collate(tokenizer):
    def collate(pairs):
        sources, targets = zip(*pairs)
        batch = tokenizer(list(sources), padding=True, truncation=True,
                          max_length=MAX_INPUT_LEN, return_tensors="pt")
        labels = tokenizer(text_target=list(targets), padding=True, truncation=True,
                           max_length=MAX_TARGET_LEN, return_tensors="pt").input_ids
        labels[labels == tokenizer.pad_token_id] = -100
        batch["labels"] = labels
        return batch
    return collate


# Prints token lengths and warns about texts that are too long or contain characters
# the T5 vocabulary does not know (those become <unk>).
def check_tokens(tokenizer, pairs, name):
    inputs = tokenizer([source for source, _ in pairs])["input_ids"]
    targets = tokenizer(text_target=[target for _, target in pairs])["input_ids"]

    for label, ids, limit in (("input", inputs, MAX_INPUT_LEN), ("target", targets, MAX_TARGET_LEN)):
        lengths = sorted(len(item) for item in ids)
        p95 = lengths[int(0.95 * (len(lengths) - 1))]
        unknown = sum(item.count(tokenizer.unk_token_id) for item in ids)
        print(f"  {name} {label}: longest {lengths[-1]} tokens, 95% are {p95} or shorter, "
              f"unknown tokens: {unknown}")
        if lengths[-1] > limit:
            print(f"  WARNING: some {label}s are longer than {limit} tokens and will be cut off.")
        if unknown:
            print(f"  WARNING: {unknown} unknown tokens in the {label}s (characters T5 does not know).")


# ── Evaluation helpers ───────────────────────────────────────
@torch.no_grad()
def validation_loss(model, loader):
    model.eval()
    total, count = 0.0, 0
    for batch in loader:
        batch = batch.to(model.device)
        size = batch["labels"].size(0)
        total += model(**batch).loss.item() * size
        count += size
    return total / count


# Generate sentences for a few fixed validation examples so you can watch the model improve.
@torch.no_grad()
def show_samples(model, tokenizer, pairs):
    model.eval()
    batch = tokenizer([source for source, _ in pairs], padding=True, return_tensors="pt").to(model.device)
    generated = model.generate(**batch, max_new_tokens=MAX_TARGET_LEN, num_beams=1, do_sample=False)
    for (source, expected), ids in zip(pairs, generated):
        got = tokenizer.decode(ids, skip_special_tokens=True)
        print(f"    in:  {source}\n    ref: {expected}\n    got: {got}\n")


# ── Training ─────────────────────────────────────────────────
def main():
    random.seed(SEED)
    torch.manual_seed(SEED)

    # Use the GPU when PyTorch can see one; otherwise fall back to the (slow) CPU.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"Training on the GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("WARNING: PyTorch cannot see a GPU (is this the CPU-only build?). Training on the CPU will be slow.")

    train_pairs = load_pairs(DATA_DIR / "train.jsonl", DEDUPLICATE_TRAIN)
    val_pairs = load_pairs(DATA_DIR / "val.jsonl")
    print(f"train: {len(train_pairs)} rows   val: {len(val_pairs)} rows")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = T5ForConditionalGeneration.from_pretrained(MODEL_NAME).to(device)

    print("Token check:")
    check_tokens(tokenizer, train_pairs, "train")
    check_tokens(tokenizer, val_pairs, "val")

    collate = make_collate(tokenizer)
    train_loader = DataLoader(train_pairs, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_pairs, batch_size=BATCH_SIZE * 2, shuffle=False, collate_fn=collate)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    total_steps = EPOCHS * len(train_loader)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(WARMUP_FRACTION * total_steps), num_training_steps=total_steps
    )

    watch = random.Random(SEED).sample(val_pairs, 3)     # the same 3 examples after every epoch
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    best_loss, bad_epochs = float("inf"), 0
    history = {"train_loss": [], "val_loss": []}
    start = time.time()

    print("\nStarting training...\n" + "=" * 70)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running, steps = 0.0, 0

        for step, batch in enumerate(train_loader, 1):
            batch = batch.to(device)                 # move this batch's tensors onto the GPU
            loss = model(**batch).loss               # T5 computes the loss itself when given labels
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            running += loss.item()
            steps += 1
            if step % 50 == 0 or step == len(train_loader):
                print(f"epoch {epoch}/{EPOCHS}  step {step}/{len(train_loader)}  "
                      f"loss {running / steps:.4f}  elapsed {(time.time() - start) / 60:.1f} min")

        train_loss = running / steps
        val_loss = validation_loss(model, val_loader)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        print(f"\nEpoch {epoch}: train loss {train_loss:.4f} | val loss {val_loss:.4f}")
        show_samples(model, tokenizer, watch)

        if val_loss < best_loss:
            best_loss, bad_epochs = val_loss, 0
            model.save_pretrained(OUT_DIR)
            tokenizer.save_pretrained(OUT_DIR)
            print(f"  Saved the best model so far to {OUT_DIR}")
        else:
            bad_epochs += 1

        (OUT_DIR / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

        if bad_epochs >= PATIENCE:
            print(f"\nEarly stopping: no improvement for {PATIENCE} epochs.")
            break

    print(f"\nDone. Best validation loss {best_loss:.4f}. Model saved in {OUT_DIR}")


if __name__ == "__main__":
    main()