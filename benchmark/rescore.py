"""Rescore every committed prediction file, next to baselines that need no model.

    python benchmark/prepare_dataset.py
    python benchmark/rescore.py            # writes benchmark/results/leaderboard.md

No model or GPU needed. BERTScore is not recomputed here.
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from benchmark_eval import crr3  # noqa: E402
from entity_shape import entity_shape  # noqa: E402
from model_split import model_split_of  # noqa: E402
from text_metrics import contains, context_kept, partly_contains, rate_ci  # noqa: E402


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def score(gold, outputs):
    ents = [[e["text"] for e in g["entities"]] for g in gold]
    leaked = [sum(contains(e, o) for e in es) for es, o in zip(ents, outputs)]
    multi = [sum(len(e.split()) > 1 for e in es) for es in ents]
    partly = [sum(partly_contains(e, o) for e in es) for es, o in zip(ents, outputs)]
    substring = sum(e.lower() in o.lower() for es, o in zip(ents, outputs) for e in es if e)
    kept = [k for g, es, o in zip(gold, ents, outputs) if (k := context_kept(g["original_text"], es, o)) is not None]
    n = [len(es) for es in ents]
    return {
        "elr": rate_ci(leaked, n), "leaked": sum(leaked), "entities": sum(n),
        "rows": 100 * sum(x > 0 for x in leaked) / max(1, sum(x > 0 for x in n)),
        "substring": 100 * substring / max(1, sum(n)),
        "partial": 100 * sum(partly) / max(1, sum(multi)),
        "kept": 100 * sum(kept) / len(kept),
        "crr": crr3(gold, [{"anonymized_text": o} for o in outputs]),
        "leaked_by_row": leaked,
    }


def main():
    gold = read(HERE / "data" / "test.jsonl")
    systems = {}
    for f in sorted((HERE / "predictions").glob("predictions_*.jsonl")):
        pred = read(f)
        assert [p["id"] for p in pred] == [g["id"] for g in gold], f"{f.name} is not aligned with the test split"
        systems[f.stem[len("predictions_"):]] = [p["anonymized_text"] or "" for p in pred]
    reference = [g["anonymized_text"] for g in gold]
    other = list(range(len(gold)))
    random.Random(0).shuffle(other)
    controls = {
        "*reference text*": reference,
        "*copy the input*": [g["original_text"] for g in gold],
        "*another row's reference*": [reference[i] for i in other],
        "*empty output*": ["" for _ in gold],
    }
    scores = {k: score(gold, v) for k, v in {**systems, **controls}.items()}
    order = sorted(systems, key=lambda k: scores[k]["elr"][0]) + list(controls)

    out = ["# Leaderboard, rescored from the committed predictions", "",
           "Made by `python benchmark/rescore.py`. 3,600 test rows, 9,271 entities, percentages.",
           "Brackets are 95% intervals from resampling rows. Rows in italics are not models.", "",
           "| System | ELR | Rows with a leak | ELR, substring rule | Multi-word entities partly left | Non-PII words kept | CRR-3 |",
           "|---|---|---|---|---|---|---|"]
    for k in order:
        s = scores[k]
        out.append(f"| {k} | {s['elr'][0]:.2f} ({s['elr'][1]:.2f}–{s['elr'][2]:.2f}) | {s['rows']:.2f} | {s['substring']:.2f} | {s['partial']:.1f} | {s['kept']:.1f} | {s['crr']:.2f} |")

    where = model_split_of()
    group = [where[g["id"]] for g in gold]
    sizes = Counter(group)
    out += ["", "## Were the test rows new to the models?", "",
            "The models were trained on a different shuffle of the same file, so most benchmark test rows were in their training set. "
            "Rows: " + ", ".join(f"{sizes[g]:,} {g}" for g in ("train", "validation", "test", "filtered")) + ".", "",
            "| System | ELR on rows seen in training | ELR on rows held out from the model |", "|---|---|---|"]
    n = [len(g["entities"]) for g in gold]
    for k in order[: len(systems)]:
        cells = []
        for g in ("train", "test"):
            ix = [i for i, x in enumerate(group) if x == g]
            r = rate_ci([scores[k]["leaked_by_row"][i] for i in ix], [n[i] for i in ix])
            cells.append(f"{r[0]:.2f} ({r[1]:.2f}–{r[2]:.2f})")
        out.append(f"| {k} | {cells[0]} | {cells[1]} |")

    best = order[0]
    kinds, left, ref_left = Counter(), Counter(), Counter()
    for g, o, r in zip(gold, systems[best], reference):
        for e in g["entities"]:
            s = entity_shape(e["text"])
            kinds[s] += 1
            left[s] += contains(e["text"], o)
            ref_left[s] += contains(e["text"], r)
    out += ["", f"## What leaks from {best}, by the form of the string", "",
            "The gold types are missing, so these are guessed by the rules in `entity_shape.py`.", "",
            "| Form | Entities | Leaked | Rate | Leaked by the reference |", "|---|---|---|---|---|"]
    out += [f"| {s} | {c:,} | {left[s]} | {100 * left[s] / c:.2f} | {ref_left[s]} |" for s, c in kinds.most_common()]
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "leaderboard.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
