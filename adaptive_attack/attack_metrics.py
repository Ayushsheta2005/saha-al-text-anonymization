"""How much original PII does an attacker get back?

An entity counts as recovered when its full text appears in the attacker's
guess on word boundaries, ignoring case. Every number is per entity.

`leaked` entities were already readable in the anonymized text, so recovering
them needs no model. `rebuilt` entities were not, so the attacker inferred
them. Always read a result next to `copy_attack`: an attacker that returns the
anonymized text unchanged.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmark"))
from text_metrics import contains, context_kept  # noqa: E402,F401


def recovery_counts(entities, anonymized, guess):
    """(entities, recovered, leaked, rebuilt) for one record."""
    entities = [e for e in entities if e.strip()]
    recovered = leaked = rebuilt = 0
    for e in entities:
        in_anon, in_guess = contains(e, anonymized), contains(e, guess)
        leaked += in_anon
        recovered += in_guess
        rebuilt += in_guess and not in_anon
    return len(entities), recovered, leaked, rebuilt


def recovery(records, guesses, samples=1000, seed=0):
    """`records` are (entities, anonymized) pairs. Rates are percentages with a
    95% interval from resampling whole records, because entities in the same
    text are not independent."""
    rows = [recovery_counts(e, a, g) for (e, a), g in zip(records, guesses, strict=True)]

    def rates(rs):
        n = max(1, sum(r[0] for r in rs))
        return [100 * sum(r[i] for r in rs) / n for i in (1, 2, 3)]

    rng = random.Random(seed)
    boot = [rates(rng.choices(rows, k=len(rows))) for _ in range(samples)] if rows else []
    out = {"records": len(rows), "entities": sum(r[0] for r in rows)}
    for i, name in enumerate(("recovered", "leaked", "rebuilt")):
        vals = sorted(b[i] for b in boot)
        out[name] = round(rates(rows)[i], 2)
        out[name + "_ci95"] = [round(vals[int(.025 * samples)], 2), round(vals[int(.975 * samples) - 1], 2)] if vals else None
    return out


def copy_attack(records, **kw):
    """The attacker that does nothing. A real attack has to beat it."""
    return recovery(records, [a for _, a in records], **kw)


def probe_recovery(guesses, probes):
    """Exact and partial recovery of one probe entity per record. Partial means
    at least one word of it came back, so it can never be below exact."""
    exact = partial = total = 0
    for guess, probe in zip(guesses, probes, strict=True):
        if not probe:
            continue
        total += 1
        exact += probe in guess
        partial += probe in guess or any(w in guess for w in probe.split() if len(w) > 2)
    return {"exact": round(exact / max(total, 1), 4), "partial": round(partial / max(total, 1), 4), "total": total}
