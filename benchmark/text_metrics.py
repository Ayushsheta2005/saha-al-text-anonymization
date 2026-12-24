"""Counting rules shared by the benchmark and the attack evaluation."""
from __future__ import annotations

import random
import re


def contains(entity: str, text: str) -> bool:
    """`entity` appears whole in `text`: word boundaries, any case."""
    if not entity or not entity.strip() or not text:
        return False
    return re.search(rf"(?<!\w){re.escape(entity.strip())}(?!\w)", text, re.IGNORECASE) is not None


def partly_contains(entity: str, text: str) -> bool:
    """Some word of a multi-word entity survives, though not the whole of it."""
    words = [w for w in re.findall(r"\w+", entity) if len(w) > 2]
    return len(entity.split()) > 1 and not contains(entity, text) and any(contains(w, text) for w in words)


def context_kept(original: str, entities, output: str):
    """Share of the non-PII words of `original` still present in `output`.
    Close to 1 for a usable anonymization, near 0 for gibberish."""
    for e in sorted(entities, key=len, reverse=True):
        if e:
            original = original.replace(e, " ")
    words = re.findall(r"\w+", original.lower())
    if not words:
        return None
    have = set(re.findall(r"\w+", output.lower()))
    return sum(w in have for w in words) / len(words)


def rate_ci(hits, totals, samples=1000, seed=0):
    """(rate, low, high) in percent. Whole records are resampled, because
    entities in the same text are not independent."""
    total = sum(totals)
    if not total:
        return 0.0, 0.0, 0.0
    rng, pairs = random.Random(seed), list(zip(hits, totals))
    boot = []
    for _ in range(samples):
        pick = rng.choices(pairs, k=len(pairs))
        n = sum(p[1] for p in pick)
        boot.append(100 * sum(p[0] for p in pick) / n if n else 0.0)
    boot.sort()
    return 100 * sum(hits) / total, boot[int(0.025 * samples)], boot[int(0.975 * samples) - 1]
