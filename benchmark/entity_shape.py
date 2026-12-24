"""Guess what kind of entity a string is from its form alone.

The released data labels every entity UNKNOWN. These labels are NOT the missing
annotation: they are a rule-based reading of the text, good enough to show which
kinds of string leak. Anything the rules cannot place is `word` (one token) or
`phrase` (several), which covers names, places and organisations together.
"""
from __future__ import annotations

import re

MONTHS = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*"
TITLES = {"mr", "mrs", "ms", "miss", "mx", "dr", "prof", "sir", "madam", "madame", "mister", "master", "lady", "lord",
          "mayor", "mayoress", "judge", "rev", "excellency", "baroness", "baron", "ambassador", "dame"}
GENDERS = {"male", "female", "man", "woman", "m", "f", "masculine", "feminine", "non-binary", "nonbinary", "transgender",
           "agender", "bigender", "genderfluid", "polygender", "pangender", "two-spirit", "androgynous", "trans", "other"}


def entity_shape(text: str) -> str:
    t = text.strip()
    low = t.lower().rstrip(".")
    if re.search(r"[^\s@]+@[^\s@]+", t):
        return "email"
    if low in TITLES:
        return "title"
    if low in GENDERS:
        return "gender"
    if re.fullmatch(r"\d{1,2}(?::\d{2}){1,2}\s*(?:[ap]\.?m\.?)?|\d{1,2}\s*(?:[ap]\.?m\.?|o'clock)", low):
        return "time"
    if (re.search(rf"\b{MONTHS}\b", low) and re.search(r"\d", t)) or re.match(r"\d{1,4}[/.-]\d{1,2}[/.-]\d{1,4}(?:t[\d:.]+z?)?$", low):
        return "date"
    if re.fullmatch(r"\d{1,3}", t):
        return "small number"
    digits = sum(c.isdigit() for c in t)
    if digits >= 4 and not re.search(r"[A-Za-z]{3,}\s", t):
        return "phone, ID or code"
    if digits:
        return "address-like"
    return "phrase" if len(t.split()) > 1 else "word"
