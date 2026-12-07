# src/response/evaluate_t5.py
"""Test the fine-tuned t5-small on inputs it never trained on.

Run from the project root:
    python -m src.response.evaluate_t5                  # test split, greedy decoding
    python -m src.response.evaluate_t5 --split val
    python -m src.response.evaluate_t5 --beams 4        # beam search instead of greedy
"""

import argparse
import json
from collections import defaultdict

import torch
from transformers import AutoTokenizer, T5ForConditionalGeneration

from src.response.checks import extra_signs, missing_signs, parse_input
from src.response.train_t5 import DATA_DIR, MAX_INPUT_LEN, MAX_TARGET_LEN, OUT_DIR, load_pairs

SHOW_PROBLEMS = 15      # how many bad sentences to print
SHOW_PARAPHRASES = 5    # how many correct-but-different sentences to print


def normalize(text):
    return " ".join(text.lower().split())


# Judge one generated sentence. refs = the normalized reference sentences for this input.
def score_one(source, got, refs):
    intent, signs = parse_input(source)
    missing = missing_signs(signs, got, intent)
    added = extra_signs(signs, got)
    return {
        "intent": intent,
        "exact": normalize(got) in refs,        # equals ANY of the references for this input
        "missing": missing,                     # signed words that T5 dropped
        "added": added,                         # watched words T5 invented
        "usable": bool(got.strip()) and not missing and not added,
    }


@torch.no_grad()
def generate_all(model, tokenizer, sources, batch_size, beams):
    model.eval()
    outputs = []
    for start in range(0, len(sources), batch_size):
        chunk = sources[start:start + batch_size]
        batch = tokenizer(chunk, padding=True, truncation=True, max_length=MAX_INPUT_LEN,
                          return_tensors="pt").to(model.device)
        ids = model.generate(**batch, max_new_tokens=MAX_TARGET_LEN, num_beams=beams, do_sample=False)
        outputs += tokenizer.batch_decode(ids, skip_special_tokens=True)
        print(f"  generated {min(start + batch_size, len(sources))}/{len(sources)}", end="\r")
    print()
    return outputs


def percent(part, whole):
    return f"{100 * part / whole:5.1f}%" if whole else "   -  "


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--beams", type=int, default=1, help="1 = greedy decoding")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    # Several rows can share one input (different valid phrasings), so collect all references.
    references, shown_refs = defaultdict(set), defaultdict(list)
    for source, target in load_pairs(DATA_DIR / f"{args.split}.jsonl"):
        references[source].add(normalize(target))
        shown_refs[source].append(target)
    sources = list(references)
    print(f"{args.split}: {len(sources)} different inputs")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}   decoding: {'greedy' if args.beams == 1 else f'beam search ({args.beams})'}")
    tokenizer = AutoTokenizer.from_pretrained(OUT_DIR)
    model = T5ForConditionalGeneration.from_pretrained(OUT_DIR).to(device)

    predictions = generate_all(model, tokenizer, sources, args.batch_size, args.beams)

    totals = defaultdict(lambda: defaultdict(int))
    problems, paraphrases, records = [], [], []

    for source, got in zip(sources, predictions):
        result = score_one(source, got, references[source])
        for group in (result["intent"], "ALL"):
            stats = totals[group]
            stats["n"] += 1
            stats["exact"] += result["exact"]
            stats["covered"] += not result["missing"]
            stats["clean"] += not result["added"]
            stats["usable"] += result["usable"]

        record = {"input": source, "got": got, "references": shown_refs[source][:3], **result}
        records.append(record)
        if not result["usable"]:
            problems.append(record)
        elif not result["exact"]:
            paraphrases.append(record)

    print(f"\n{'Intent':<24}{'inputs':>7}{'exact':>9}{'all signs':>11}{'nothing added':>15}{'usable':>9}")
    print("-" * 75)
    names = sorted(name for name in totals if name != "ALL") + ["ALL"]
    for name in names:
        s = totals[name]
        print(f"{str(name):<24}{s['n']:>7}{percent(s['exact'], s['n']):>9}"
              f"{percent(s['covered'], s['n']):>11}{percent(s['clean'], s['n']):>15}"
              f"{percent(s['usable'], s['n']):>9}")
    print("\nexact = matches one of the references | all signs = no signed word dropped |")
    print("nothing added = no invented symptom/person/day | usable = all signs and nothing added")

    print(f"\nProblems ({len(problems)} total, showing up to {SHOW_PROBLEMS}):")
    for record in problems[:SHOW_PROBLEMS]:
        print(f"  in:      {record['input']}\n  got:     {record['got']}\n  ref:     {record['references'][0]}\n"
              f"  missing: {record['missing']}  added: {record['added']}\n")

    print(f"Correct but worded differently from the references ({len(paraphrases)} total, "
          f"showing up to {SHOW_PARAPHRASES}):")
    for record in paraphrases[:SHOW_PARAPHRASES]:
        print(f"  in:  {record['input']}\n  got: {record['got']}\n  ref: {record['references'][0]}\n")

    out_path = OUT_DIR / f"eval_{args.split}.jsonl"
    with out_path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"All generated sentences saved to {out_path}")


if __name__ == "__main__":
    main()