"""The adaptive attack on the real BART checkpoints. Needs a GPU. NOT YET RUN.

run_experiment.py asks the question at laptop scale. This asks it of the
published models: anonymize the probes with the hardened BART, train a fresh
BART inverter on that output, and compare it with copying the text.

    python adaptive_attack/bart_gpu.py --probes model_inversion/output/adversarial_dataset_raw.jsonl \
        --victim adversarial_training/checkpoints/bart-base-adv/final_model.pt --out adaptive_attack/output_bart

Run it once per victim (original and hardened) with the same --probes. The
probes and checkpoints are not in this repository. Names are held out: no
probe name in the evaluation rows is in the inverter's training rows.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / d) for d in ("adaptive_attack", "adversarial_training", "model_inversion")]
from attack_metrics import copy_attack, recovery  # noqa: E402
from checkpoints_io import load_weights  # noqa: E402
from probe_split import probe_split  # noqa: E402


def read_probes(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            text, name = r.get("sentence") or r.get("original"), r.get("probe_entity")
            if text and name and name in text:
                rows.append((text, name))
    return rows


def batches(n, size, rng):
    ix = list(range(n))
    rng.shuffle(ix)
    return [ix[i:i + size] for i in range(0, n, size)]


@torch.no_grad()
def rewrite(model, tok, texts, a):
    model.eval()
    out = []
    for i in range(0, len(texts), a.gen_batch):
        enc = tok(texts[i:i + a.gen_batch], return_tensors="pt", padding=True, truncation=True, max_length=a.max_len).to(a.device)
        out += tok.batch_decode(model.generate(**enc, max_length=a.max_len, num_beams=a.beams), skip_special_tokens=True)
    return out


def train_inverter(pairs, tok, a):
    torch.manual_seed(a.seed)
    model = AutoModelForSeq2SeqLM.from_pretrained(a.base).to(a.device).train()
    rng = random.Random(a.seed)
    plan = [b for _ in range(a.epochs) for b in batches(len(pairs), a.batch, rng)]
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, min(500, len(plan) // 10), len(plan))
    for step, b in enumerate(plan):
        enc = tok([pairs[i][0] for i in b], text_target=[pairs[i][1] for i in b], return_tensors="pt",
                  padding=True, truncation=True, max_length=a.max_len).to(a.device)
        enc["labels"][enc["labels"] == tok.pad_token_id] = -100
        with torch.autocast(a.device, dtype=torch.bfloat16, enabled=a.device == "cuda"):
            loss = model(**enc).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
        if step % 200 == 0:
            print(f"{step}/{len(plan)} loss {loss.item():.3f}", flush=True)
    return model


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--probes", required=True)
    p.add_argument("--victim", required=True, help="checkpoint of the anonymizer under attack")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--base", default="facebook/bart-base")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--gen-batch", type=int, default=64)
    p.add_argument("--beams", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--eval-fraction", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(a.base)
    probes = read_probes(a.probes)
    victim = AutoModelForSeq2SeqLM.from_pretrained(a.base)
    load_weights(victim, a.victim, torch)
    anonymized = rewrite(victim.to(a.device), tok, [t for t, _ in probes], a)
    del victim

    side = [probe_split(name, eval_fraction=a.eval_fraction) for _, name in probes]
    train = [(an, t) for an, (t, _), s in zip(anonymized, probes, side) if s == "train"]
    test = [(an, t, name) for an, (t, name), s in zip(anonymized, probes, side) if s == "eval"]
    print(f"{len(train)} training rows, {len(test)} evaluation rows on unseen names")
    guesses = rewrite(train_inverter(train, tok, a), tok, [an for an, _, _ in test], a)

    records = [([name], an) for an, _, name in test]
    result = {"victim": a.victim, "retrained_inverter": recovery(records, guesses), "copy_attack": copy_attack(records)}
    (a.out / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with open(a.out / "samples.jsonl", "w", encoding="utf-8") as f:
        for (an, t, name), g in list(zip(test, guesses))[:200]:
            f.write(json.dumps({"original": t, "anonymized": an, "guess": g, "probe": name}, ensure_ascii=False) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
