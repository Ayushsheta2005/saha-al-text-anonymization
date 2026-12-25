"""Train/eval split for the attack, by probe instead of by sentence.

The first split was a coin toss per sentence, so the same 150 names (and, for
S3, paraphrases of the same sentence) sat on both sides and an inverter could
score by remembering names. Here every sentence about one name, or from one
paraphrase group, lands on the same side.
"""
import hashlib


def probe_split(*keys, eval_fraction):
    """`keys` in order of preference; the first non-empty one decides."""
    key = next((str(k).strip().lower() for k in keys if k and str(k).strip()), "")
    draw = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) / 2 ** 32
    return "eval" if draw < eval_fraction else "train"
