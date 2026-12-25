"""Recheck the published defence results from the files in this repository.

    python adversarial_training/recheck_published.py     # writes results/recheck.md

No model or GPU needed.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "benchmark"))
from text_metrics import contains, context_kept, rate_ci  # noqa: E402


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def describe(name, rows, outputs):
    ents = [[e["text"] for e in r["entities"] if e["text"].strip()] for r in rows]
    leaked = [sum(contains(e, o) for e in es) for es, o in zip(ents, outputs)]
    elr = rate_ci(leaked, [len(es) for es in ents])
    kept = [k for r, es, o in zip(rows, ents, outputs) if (k := context_kept(r["original_text"], es, o)) is not None]
    with_pii = sum(bool(es) for es in ents)
    return (f"| {name} | {len(rows):,} | {elr[0]:.2f} ({elr[1]:.2f}–{elr[2]:.2f}) | {100 * sum(map(bool, leaked)) / with_pii:.2f} "
            f"| {100 * sum(k < .5 for k in kept) / len(kept):.2f} |")


def word_overlap(guesses, originals):
    """The pipeline evaluator's old recovery score: every word over two letters."""
    hit = total = 0
    for g, o in zip(guesses, originals):
        words = [w for w in o.lower().split() if len(w) > 2]
        total += len(words)
        hit += sum(w in g.lower() for w in words)
    return 100 * hit / total


def main():
    data = {f"sample_{r['entry_id']:05d}": r for r in read(ROOT / "benchmark/anonymized_dataset_final.jsonl")}
    hardened = read(ROOT / "adversarial_training/results/val_predictions_final.jsonl")
    bart = read(ROOT / "benchmark/predictions/predictions_bart-base-pii.jsonl")
    val, test = [data[r["id"]] for r in hardened], [data[r["id"]] for r in bart]
    out = ["# Published defence results, rechecked", "", "Made by `python adversarial_training/recheck_published.py`.", "",
           "## End-to-end BART: what hardening cost", "",
           "| Output | Rows | Entities leaked, % | Rows with a leak, % | Rows keeping under half of the non-PII words, % |", "|---|---|---|---|---|",
           describe("Reference text, validation", val, [r["anonymized_text"] for r in val]),
           describe("**Hardened BART, validation**", val, [r["adv_output"] for r in hardened]),
           describe("Reference text, test", test, [r["anonymized_text"] for r in test]),
           describe("BART before hardening, test", test, [r["anonymized_text"] or "" for r in bart]), "",
           "The hardened model was only saved on validation rows and the original only on test rows, so compare each with its own reference.", ""]
    originals = [r["original_text"] for r in test]
    out += ["## Mask-and-fill pipeline: the recovery score", "",
            "The published score counts every word longer than two letters. An attacker that returns the anonymized text unchanged gets:", "",
            "| Text copied | Score, % |", "|---|---|",
            f"| Reference anonymization, 3,600 test rows | {word_overlap([r['anonymized_text'] for r in test], originals):.1f} |",
            f"| BART output, 3,600 test rows | {word_overlap([r['anonymized_text'] or '' for r in bart], originals):.1f} |"]
    s = (ROOT / "adversarial_training_pipeline_maskfill/results/samples_combo1.txt").read_text(encoding="utf-8")
    o, an = re.findall(r"ORIGINAL    : (.*)", s), re.findall(r"ANONYMIZED  : (.*)", s)
    guesses = re.findall(r"^.*(?:INV|RECOVERED)[^:]*:(.*)$", s, re.M)
    assert len(o) == len(an) == len(guesses) == 20, (len(o), len(an), len(guesses))
    out += [f"| The {len(o)} published Combo 1 samples after hardening | {word_overlap(an, o):.1f} |", "",
            "The published attack scores are 75.8% and 76.8%, about what copying scores on similar text. The pipeline's own outputs are not in the repository, so its exact copying score cannot be checked. "
            f"For Combo 1 after hardening the published score is 0.0%, and the attacker's output is empty in {sum(not g.strip() for g in guesses)} of the {len(o)} published samples: "
            "the attacker had stopped working."]
    text = "\n".join(out) + "\n"
    (ROOT / "adversarial_training/results/recheck.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
