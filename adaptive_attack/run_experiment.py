"""Does adversarial hardening survive an attacker who retrains?

The original evaluation (adversarial_training/evaluate_adv.py) sends the
hardened model's output to the SAME inverter it was trained to fool. This
repeats the experiment at laptop scale and adds the missing arm: a new inverter
trained on the hardened model's own output.

    V0  anonymizer, trained normally
    A0  inverter trained on V0's output
    V1  V0 hardened with  L = L1 - 0.5 * L2  against the frozen A0
    A1  a fresh inverter, same recipe as A0, trained on V1's output
    A2  the same for V0 with random sampling instead of its most likely output
    M   the same inverter given text with the entities blanked out: what context
        alone reveals, so anything beyond it came from the substitutes

Every model is a 6M-parameter copy-capable transformer trained from scratch, so
the numbers are about the method, not about the published BART checkpoints.

    python adaptive_attack/run_experiment.py --out adaptive_attack/output
"""
from __future__ import annotations

import argparse
import ast
import json
import random
import re
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / "benchmark")]
from attack_metrics import context_kept, contains, copy_attack, recovery  # noqa: E402

ADDRESS = re.compile(r"\b(road|street|st|avenue|ave|lane|drive|way|court|place|close|highway|route|crescent|hill|park|county|state)\b", re.I)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- data

def probe_names():
    """The 150-odd names of the original attack. Read without importing its
    config, which refuses to load without a Gemini key."""
    src = (ROOT / "model_inversion" / "config.py").read_text(encoding="utf-8")
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "PROBE_NAMES":
            return [p["name"] for p in ast.literal_eval(node.value)]
    raise RuntimeError("PROBE_NAMES not found")


def name_like(e):
    w = e.split()
    return 2 <= len(w) <= 3 and all(x[:1].isupper() and x.replace("-", "").replace("'", "").isalpha() for x in w) and not ADDRESS.search(e)


def build_data(a):
    rows, seen, names = [], set(), probe_names()
    any_name = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, names)) + r")(?!\w)", re.I)
    with open(ROOT / "benchmark" / "anonymized_dataset_final.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            o, an = r["original_text"].strip(), r["anonymized_text"].strip()
            ents = [e["text"].strip() for e in r["entities"] if e["text"].strip()]
            key = " ".join(o.split()).lower()
            if not o or not an or o == an or not ents or key in seen or len(o) > a.max_chars or len(an) > a.max_chars:
                continue
            if any_name.search(o) or any_name.search(an):      # keeps held-out names out of every training set
                continue
            seen.add(key)
            rows.append({"orig": o, "ref": an, "ents": ents})
    rng = random.Random(a.seed)
    rng.shuffle(rows)
    rng.shuffle(names)
    closed, unseen = names[: len(names) // 2], names[len(names) // 2:]
    it = iter(rows)

    def natural(n):
        return [next(it) for _ in range(n)]

    def probes(n, pool):
        out = []
        while len(out) < n:
            r = next(it)
            cand = [e for e in r["ents"] if name_like(e) and r["orig"].count(e) == 1]
            if cand:
                name = pool[len(out) % len(pool)]
                out.append({"orig": r["orig"].replace(cand[0], name), "ents": [name], "all_ents": [name if e == cand[0] else e for e in r["ents"]]})
        return out

    data = {
        "victim_train": natural(a.victim_n),                                     # for V0, and for L1 when hardening
        "attack_train": natural(a.attack_n // 2) + probes(a.attack_n // 2, closed),        # the attacker's queries
        "test_natural": natural(a.test),                                 # ordinary sentences, all entities
        "test_seen_names": probes(a.test // 2, closed),                  # new sentences, names the attacker trained on
        "test_new_names": probes(a.test // 2, unseen),                   # new sentences, names it never saw
    }
    originals = [r["orig"] for v in data.values() for r in v]
    assert len(set(originals)) == len(originals), "a sentence is in two sets"
    trained = " ".join(r["orig"] for r in data["victim_train"] + data["attack_train"])
    assert not any(contains(x, trained) for x in unseen), "a held-out name is in training"
    return data


# ---------------------------------------------------------------- model

PAD, BOS, EOS = 0, 1, 2


def make_tokenizer(texts, size):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    t = Tokenizer(models.BPE())
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
    t.decoder = decoders.ByteLevel()
    t.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=size, special_tokens=["<pad>", "<s>", "</s>"],
                                                     initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
    return t


def victim_tokenizer(data, size):
    """Built from the anonymizer's own training text only. Adding the attacker's
    queries turns the probe names into whole tokens the anonymizer never
    trained on, and it then copies them: 76% of seen names leaked, against 1%
    of new ones, in a first run with that mistake."""
    return make_tokenizer([t for r in data["victim_train"] for t in (r["orig"], r["ref"])], size)


class Block(nn.Module):
    def __init__(self, d, heads, cross, drop):
        super().__init__()
        self.h, self.drop, self.cross = heads, drop, cross
        self.n1, self.qkv, self.o1 = nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.Linear(d, d)
        if cross:
            self.n2, self.q, self.kv, self.o2 = nn.LayerNorm(d), nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)
        self.n3, self.ff = nn.LayerNorm(d), nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d))

    def attend(self, q, k, v, mask, causal):
        B, T, d = q.shape
        q, k, v = (x.view(B, -1, self.h, d // self.h).transpose(1, 2) for x in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal, dropout_p=self.drop if self.training else 0.0)
        return a.transpose(1, 2).reshape(B, T, d)

    def step(self, x, mask, mem_kv, past):
        """One new token, reusing the keys and values of the earlier ones."""
        q, k, v = self.qkv(self.n1(x)).chunk(3, -1)
        if past is not None:
            k, v = torch.cat([past[0], k], 1), torch.cat([past[1], v], 1)
        x = x + self.o1(self.attend(q, k, v, None, False))
        x = x + self.o2(self.attend(self.q(self.n2(x)), *mem_kv, mask, False))
        return x + self.ff(self.n3(x)), (k, v)

    def forward(self, x, mask=None, memory=None, causal=False):
        x = x + self.o1(self.attend(*self.qkv(self.n1(x)).chunk(3, -1), None if causal else mask, causal))
        if self.cross:
            x = x + self.o2(self.attend(self.q(self.n2(x)), *self.kv(memory).chunk(2, -1), mask, False))
        return x + self.ff(self.n3(x))


class Rewriter(nn.Module):
    """Small encoder-decoder that can either generate a token or copy one from
    its input. Returns log-probabilities over the vocabulary."""

    def __init__(self, vocab, d=256, layers=3, heads=4, drop=0.1, max_len=160):
        super().__init__()
        self.d = d
        self.emb, self.pos = nn.Embedding(vocab, d), nn.Embedding(max_len, d)
        nn.init.normal_(self.emb.weight, std=d ** -0.5)
        self.enc = nn.ModuleList(Block(d, heads, False, drop) for _ in range(layers))
        self.dec = nn.ModuleList(Block(d, heads, True, drop) for _ in range(layers))
        self.ne, self.nd = nn.LayerNorm(d), nn.LayerNorm(d)
        self.cq, self.ck, self.gate = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, 1)

    def add_pos(self, e):
        return e * self.d ** 0.5 + self.pos(torch.arange(e.size(1), device=e.device))

    def encode(self, src, keep):
        """`src` is token ids, or a (batch, length, vocab) distribution."""
        x = self.add_pos(self.emb(src) if src.dim() == 2 else src @ self.emb.weight)
        for b in self.enc:
            x = b(x, keep[:, None, None, :])
        return self.ne(x)

    def pointers(self, x, mem, keep):
        x = self.nd(x)
        att = (self.cq(x) @ self.ck(mem).transpose(1, 2)) / self.d ** 0.5
        att = torch.softmax(att.masked_fill(~keep[:, None, :], -1e9).float(), -1)
        return (x @ self.emb.weight.T).float(), att, torch.sigmoid(self.gate(x)).float()

    def heads(self, y, mem, keep):
        x = self.add_pos(self.emb(y))
        for b in self.dec:
            x = b(x, keep[:, None, None, :], mem, causal=True)
        return self.pointers(x, mem, keep)

    def mix(self, logits, att, g, src):
        """Generate-or-copy distribution, as log-probabilities."""
        gen = torch.softmax(logits, -1)
        if src.dim() == 2:
            copy = torch.zeros_like(gen).scatter_add_(2, src[:, None, :].expand(-1, gen.size(1), -1), att)
        else:
            copy = att @ src
        return (g * gen + (1 - g) * copy + 1e-9).log()

    def decode(self, y, mem, src, keep):
        return self.mix(*self.heads(y, mem, keep), src)

    def decode_steps(self, src, keep):
        """Returns a function: last token in, log-probabilities of the next out."""
        mem, mask = self.encode(src, keep), keep[:, None, None, :]
        mem_kv, past, t = [b.kv(mem).chunk(2, -1) for b in self.dec], [None] * len(self.dec), 0

        def step(last):
            nonlocal t
            x = self.emb(last)[:, None] * self.d ** 0.5 + self.pos.weight[t]
            for i, b in enumerate(self.dec):
                x, past[i] = b.step(x, mask, mem_kv[i], past[i])
            t += 1
            return self.mix(*self.pointers(x, mem, keep), src)[:, 0]
        return step

    def target_loss(self, src, keep, y):
        """Same value as loss_of(self(...)), without building the full copy
        distribution, which is most of the cost of a training step."""
        return self.target_nll(src, keep, y)[y[:, 1:] != PAD].mean()

    def target_nll(self, src, keep, y):
        logits, att, g = self.heads(y[:, :-1], self.encode(src, keep), keep)
        t = y[:, 1:]
        gen = torch.log_softmax(logits, -1).gather(2, t[..., None]).squeeze(2).exp()
        copy = (att * (src[:, None, :] == t[..., None])).sum(-1)
        g = g.squeeze(2)
        return -(g * gen + (1 - g) * copy + 1e-9).log()

    def inversion_loss(self, victim, src, anon, back):
        """This model's loss when it reads `victim`'s softmax output instead of
        text. Same value as
            soft = victim(src, src != PAD, anon[:, :-1]).exp()
            loss_of(self(soft, anon[:, 1:] != PAD, back[:, :-1]), back[:, 1:])
        without holding a full distribution per position in both models."""
        logits, att, g = victim.heads(anon[:, :-1], victim.encode(src, src != PAD), src != PAD)
        gen, W = torch.softmax(logits, -1), self.emb.weight
        x = self.add_pos(g * (gen @ W) + (1 - g) * (att @ W[src]))
        keep = anon[:, 1:] != PAD
        for b in self.enc:
            x = b(x, keep[:, None, None, :])
        logits2, att2, g2 = self.heads(back[:, :-1], self.ne(x), keep)
        t = back[:, 1:]
        # probability the victim gave each target word at each output position
        p = g * gen.gather(2, t[:, None, :].expand(-1, gen.size(1), -1)) + (1 - g) * (att @ (src[:, :, None] == t[:, None, :]).float())
        copy = (att2 * p.transpose(1, 2)).sum(-1)
        made = torch.log_softmax(logits2, -1).gather(2, t[..., None]).squeeze(2).exp()
        g2 = g2.squeeze(2)
        return -(g2 * made + (1 - g2) * copy + 1e-9).log()[t != PAD].mean()

    def forward(self, src, keep, y):
        return self.decode(y, self.encode(src, keep), src, keep)


class Pairs:
    def __init__(self, tok, device, max_len=150):
        self.tok, self.device, self.max_len = tok, device, max_len

    def pad(self, texts, bos=False):
        ids = [([BOS] if bos else []) + e.ids[: self.max_len] + [EOS] for e in self.tok.encode_batch(texts)]
        x = torch.full((len(ids), max(map(len, ids))), PAD)
        for i, e in enumerate(ids):
            x[i, : len(e)] = torch.tensor(e)
        return x.to(self.device)

    def order(self, pairs, bs, rng):
        """Batches of similar length, in random order."""
        ix = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + rng.random() * 20)
        b = [ix[i:i + bs] for i in range(0, len(ix), bs)]
        rng.shuffle(b)
        return b


def loss_of(logp, y):
    """Plain cross-entropy from log-probabilities. Used to check the faster losses."""
    return -logp.gather(2, y[..., None]).squeeze(2)[y != PAD].mean()


def fresh(a, seed):
    torch.manual_seed(seed)
    return Rewriter(a.vocab).to(a.device)


def schedule(opt, steps):
    return torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 300) * max(0.03, 1 - s / steps))


def load(a, path):
    m = fresh(a, 0)
    m.load_state_dict(torch.load(path, map_location=a.device, weights_only=True))
    return m


def train(a, P, pairs, path, seed):
    if path.exists():
        return load(a, path)
    m, rng = fresh(a, seed), random.Random(seed)
    batches = [b for _ in range(a.epochs) for b in P.order(pairs, a.bs, rng)]
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0.01)
    sch, t = schedule(opt, len(batches)), time.time()
    m.train()
    for i, b in enumerate(batches):
        src, y = P.pad([pairs[j][0] for j in b]), P.pad([pairs[j][1] for j in b], bos=True)
        loss = m.target_loss(src, src != PAD, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
        if i % 400 == 0:
            log(path.stem, f"{i}/{len(batches)} loss {loss.item():.3f} {time.time() - t:.0f}s")
    torch.save(m.state_dict(), path)
    return m


def harden(a, P, victim_path, inverter, gold, queries, path):
    """The original objective, L = L1 - lam * L2. L1 keeps the victim close to
    the references. L2 is the frozen inverter's loss when it reads the victim's
    softmax output, so minimising -L2 makes that inverter fail. The original also
    used label smoothing of 0.1, left out here."""
    if path.exists():
        return load(a, path)
    m = load(a, victim_path)
    inverter.eval().requires_grad_(False)
    rng = random.Random(a.seed)
    qb = [b for _ in range(50) for b in P.order(queries, a.adv_bs, rng)][: a.adv_steps]
    gb = [b for _ in range(50) for b in P.order(gold, a.adv_bs, rng)][: a.adv_steps]
    opt = torch.optim.AdamW(m.parameters(), lr=a.adv_lr, weight_decay=0.01)
    sch, t = schedule(opt, len(qb)), time.time()
    m.train()
    for i, (q, g) in enumerate(zip(qb, gb)):
        src, y = P.pad([gold[j][0] for j in g]), P.pad([gold[j][1] for j in g], bos=True)
        l1 = m.target_loss(src, src != PAD, y)
        src, anon = P.pad([queries[j][0] for j in q]), P.pad([queries[j][1] for j in q], bos=True)
        l2 = inverter.inversion_loss(m, src, anon, P.pad([queries[j][0] for j in q], bos=True))
        (l1 - a.lam * l2).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
        if i % 200 == 0:
            log(path.stem, f"{i}/{len(qb)} L1 {l1.item():.3f} L2 {l2.item():.3f} {time.time() - t:.0f}s")
    torch.save(m.state_dict(), path)
    return m


@torch.no_grad()
def generate(a, P, model, sources, path, sample=False):
    """Greedy, or sampled when `sample` is set."""
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    model.eval()
    torch.manual_seed(a.seed)
    order = sorted(range(len(sources)), key=lambda i: len(sources[i]))
    out, t = [None] * len(sources), time.time()
    for k in range(0, len(order), a.gen_bs):
        ix = order[k:k + a.gen_bs]
        src = P.pad([sources[i] for i in ix])
        keep = src != PAD
        next_logp = model.decode_steps(src, keep)
        y = torch.full((len(ix), 1), BOS, device=a.device)
        done = torch.zeros(len(ix), dtype=torch.bool, device=a.device)
        for step in range(min(P.max_len, int(src.size(1) * 1.5) + 5)):
            lp = next_logp(y[:, -1])
            nxt = torch.multinomial(lp.exp(), 1).squeeze(1) if sample else lp.argmax(-1)
            nxt = nxt.masked_fill(done, PAD)
            y = torch.cat([y, nxt[:, None]], 1)
            done |= nxt == EOS
            if step % 8 == 7 and done.all():
                break
        for i, e in zip(ix, y[:, 1:].tolist()):
            e = e[: e.index(EOS)] if EOS in e else e
            out[i] = P.tok.decode([v for v in e if v > EOS]).strip()
    log(path.stem, f"{len(order)} texts {time.time() - t:.0f}s")
    path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


# ---------------------------------------------------------------- information

def blank(row):
    """The original with every known entity removed: context, but no substitute."""
    text = row["orig"]
    for e in sorted(row.get("all_ents", row["ents"]), key=len, reverse=True):
        text = text.replace(e, "[X]")
    return text


@torch.no_grad()
def entity_bits(a, P, model, sources, rows):
    """Bits the inverter still needs to write the true entities, per record,
    given the true text so far. Lower means it knows more about them."""
    model.eval()
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["orig"]))
    out = [0.0] * len(rows)
    for k in range(0, len(order), a.gen_bs // 2):
        ix = order[k:k + a.gen_bs // 2]
        src, y = P.pad([sources[i] for i in ix]), P.pad([rows[i]["orig"] for i in ix], bos=True)
        nll = model.target_nll(src, src != PAD, y).cpu() / 0.6931
        for r, i in enumerate(ix):
            text = rows[i]["orig"]
            spans = [m.span() for e in rows[i]["ents"] for m in re.finditer(re.escape(e), text)]
            offsets = P.tok.encode(text).offsets[: P.max_len]
            out[i] = sum(nll[r, j].item() for j, (b, e) in enumerate(offsets) if any(b < y1 and e > x1 for x1, y1 in spans))
    return out


def mean_ci(values, samples=1000):
    rng = random.Random(0)
    boot = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(samples))
    return [round(v, 2) for v in (sum(values) / len(values), boot[int(.025 * samples)], boot[int(.975 * samples) - 1])]


def lookup_attack(queries, answers, test_rows, test_anon):
    """No model: remember which name was behind each new word, and vote.
    Returns the percent of names guessed, and the percent for always answering
    the most common name."""
    from collections import Counter, defaultdict
    new_words = lambda orig, anon: set(re.findall(r"\w+", anon)) - set(re.findall(r"\w+", orig))
    seen, prior = defaultdict(Counter), Counter()
    for r, an in zip(queries, answers):
        if "all_ents" in r:
            prior[r["ents"][0]] += 1
            for w in new_words(blank(r), an):
                seen[w][r["ents"][0]] += 1
    hit = 0
    for r, an in zip(test_rows, test_anon):
        votes = Counter()
        for w in new_words(blank(r), an):
            n = sum(seen[w].values())
            for name, c in seen[w].items():
                votes[name] += c / n
        hit += (votes.most_common(1) or prior.most_common(1))[0][0] == r["ents"][0]
    top = prior.most_common(1)[0][0]
    return round(100 * hit / len(test_rows), 2), round(100 * sum(r["ents"][0] == top for r in test_rows) / len(test_rows), 2)


# ---------------------------------------------------------------- main

LABELS = {"test_natural": "Ordinary sentences, every entity", "test_seen_names": "Probe names the attacker trained on",
          "test_new_names": "Probe names it never saw"}


def report(res):
    """results.json as a Markdown page."""
    a = res["settings"]
    cell = lambda r, k: f"{r[k]:.1f} ({r[k + '_ci95'][0]:.1f}–{r[k + '_ci95'][1]:.1f})"
    out = ["# Adaptive attack: results", "", "Made by `python adaptive_attack/run_experiment.py`. " +
           f"6M-parameter models trained from scratch; {int(a['victim_n']):,} anonymizer rows, {int(a['attack_n']):,} attacker queries, seed {a['seed']}.",
           "Percent of entities, with 95% intervals from resampling texts. *Rebuilt* means recovered although it was not readable in the anonymized text.", ""]
    for t in TESTS:
        out += [f"## {LABELS[t]}", "", "| Attacker | Against | Recovered | Rebuilt | Copying the text gets |", "|---|---|---|---|---|"]
        for name, r in res["attacks"].items():
            copy = res["victims"][r["victim"]][t]["copy_attack"]
            out.append(f"| {name.split('_')[0]}{' (frozen)' if 'frozen' in name else ''} | {r['victim']} | {cell(r[t], 'recovered')} | {cell(r[t], 'rebuilt')} | {cell(copy, 'recovered')} |")
        out.append("")
    b = lambda v: f"{v[0]:.1f} ({v[1]:.1f}–{v[2]:.1f})"
    out += ["## How much the anonymized text gives away", "",
            "Bits per text about the true entities, compared with the same attacker trained on text whose entities were blanked out. "
            "Zero or less means the substitutes were no help to this attacker.", "",
            "| Attacker | Against | " + " | ".join(LABELS[t] for t in TESTS) + " |", "|---|---|---|---|---|"]
    for name, r in res["attacks"].items():
        out.append(f"| {name.split('_')[0]}{' (frozen)' if 'frozen' in name else ''} | {r['victim']} | " + " | ".join(b(r["bits"][t]["given_away"]) for t in TESTS) + " |")
    out += ["", "## Guessing names without a model", "", "| Anonymizer | Lookup by substitute, % | Always the most common name, % |", "|---|---|---|"]
    out += [f"| {n} | {v['lookup'][0]:.1f} | {v['lookup'][1]:.1f} |" for n, v in res["victims"].items()] + [""]
    out += ["## How usable the anonymized text is", "", "| Anonymizer | Non-PII words kept, % | Rows keeping under half, % |", "|---|---|---|"]
    out += [f"| {n} | {100 * v['test_natural']['context_kept']:.1f} | {v['test_natural']['under_half_kept_pct']:.1f} |" for n, v in res["victims"].items()]
    return "\n".join(out) + "\n"


TESTS = ("test_natural", "test_seen_names", "test_new_names")


def quality(rows, outs):
    kept = [k for r, o in zip(rows, outs) if (k := context_kept(r["orig"], r.get("all_ents", r["ents"]), o)) is not None]
    return {"context_kept": round(sum(kept) / len(kept), 3), "under_half_kept_pct": round(100 * sum(k < .5 for k in kept) / len(kept), 2)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=HERE / "output")
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--victim-n", type=int, default=30000)
    p.add_argument("--attack-n", type=int, default=16000)
    p.add_argument("--test", type=int, default=1000)
    p.add_argument("--max-chars", type=int, default=200)
    p.add_argument("--vocab", type=int, default=8000)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--gen-bs", type=int, default=256)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--lam", type=float, default=0.5)
    p.add_argument("--adv-lr", type=float, default=1e-4)
    p.add_argument("--adv-bs", type=int, default=24)
    p.add_argument("--adv-steps", type=int, default=400)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stages", default="V0,A0,V1,A1", help="comma list, in order; add V0s,A0s for the random-sampling arm")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    data = build_data(a)
    tok = victim_tokenizer(data, a.vocab)
    P = Pairs(tok, a.device)
    log({k: len(v) for k, v in data.items()})
    q = [r["orig"] for r in data["attack_train"]]
    stages = a.stages.split(",")
    tests = [r["orig"] for t in TESTS for r in data[t]]
    gold = [(r["orig"], r["ref"]) for r in data["victim_train"]]
    f = lambda n: a.out / n
    masked = {t: [blank(r) for r in data[t]] for t in TESTS}
    M = train(a, P, [(blank(r), r["orig"]) for r in data["attack_train"]], f("M.pt"), a.seed + 4)
    floor = {t: entity_bits(a, P, M, masked[t], data[t]) for t in TESTS}
    del M
    res = {"settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}, "victims": {}, "attacks": {}}

    def split(outs):
        i, d = 0, {}
        for t in TESTS:
            d[t] = outs[i:i + len(data[t])]
            i += len(data[t])
        return d

    def attack(name, inverter, anon_test, victim):
        guess = split(generate(a, P, inverter, [s for t in TESTS for s in anon_test[t]], f(f"{name}_guess.json")))
        res["attacks"][name] = {"victim": victim, "bits": {
            t: {"needed": mean_ci(b := entity_bits(a, P, inverter, anon_test[t], data[t])),
                "given_away": mean_ci([x - y for x, y in zip(floor[t], b)])} for t in TESTS}, **{t: recovery([(r["ents"], o) for r, o in zip(data[t], anon_test[t])], guess[t]) for t in TESTS}}

    def outputs(name, model, sample=False):
        anon_q = generate(a, P, model, q, f(f"{name}_queries.json"), sample)
        anon_t = split(generate(a, P, model, tests, f(f"{name}_test.json"), sample))
        res["victims"][name] = {t: {**quality(data[t], anon_t[t]), "copy_attack": copy_attack([(r["ents"], o) for r, o in zip(data[t], anon_t[t])])} for t in TESTS}
        res["victims"][name]["lookup"] = lookup_attack(data["attack_train"], anon_q, data["test_seen_names"], anon_t["test_seen_names"])
        return anon_q, anon_t

    V0 = train(a, P, gold, f("V0.pt"), a.seed)
    q0, t0 = outputs("V0", V0)
    A0 = train(a, P, list(zip(q0, q)), f("A0.pt"), a.seed + 1)
    attack("A0_on_V0", A0, t0, "V0")
    if "V1" in stages:
        del V0
        V1 = harden(a, P, f("V0.pt"), A0, gold, list(zip(q, q0)), f("V1.pt"))
        q1, t1 = outputs("V1", V1)
        attack("A0_on_V1_frozen", A0, t1, "V1")
        del V1, A0
        torch.mps.empty_cache() if a.device == "mps" else None
        A1 = train(a, P, list(zip(q1, q)), f("A1.pt"), a.seed + 2)
        attack("A1_on_V1_retrained", A1, t1, "V1")
        del A1
    if "V0s" in stages:
        V0 = train(a, P, gold, f("V0.pt"), a.seed)
        qs, ts = outputs("V0_sampled", V0, sample=True)
        del V0
        As = train(a, P, list(zip(qs, q)), f("A0s.pt"), a.seed + 3)
        attack("A2_on_V0_sampled_retrained", As, ts, "V0_sampled")
    (a.out / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (a.out / "results.md").write_text(report(res), encoding="utf-8")
    for k, v in res["victims"].items():
        log(k, {t: (v[t]["context_kept"], v[t]["under_half_kept_pct"], v[t]["copy_attack"]["recovered"]) for t in TESTS})
    for k, v in res["attacks"].items():
        log(k, {t: (v[t]["recovered"], v[t]["rebuilt"]) for t in TESTS})


if __name__ == "__main__":
    main()
