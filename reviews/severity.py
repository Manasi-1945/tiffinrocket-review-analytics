"""Urgency and severity scoring (1-5) to help ops managers prioritize critical reviews."""
from __future__ import annotations

import re

from .text_utils import extract_text_signals, safe_str

CRITICAL_TERMS = {
    "food poisoning": 3,
    "hair in my food": 3,
    "found a hair": 3,
    "double payment": 3,
    "payment deducted": 2,
    "refund still not": 2,
    "threw the bag": 2,
    "threw my food": 2,
    "bad language": 2,
    "shouted at me": 2,
    "yelled at me": 2,
    "hung up on me": 2,
    "never ordering again": 2,
    "uninstalling": 2,
    "error 500": 2,
    "stale": 2,
    "undercooked": 2,
    "2 hours": 2,
    "1 star": 2,
    "refund": 1,
    "pathetic": 1,
    "worst": 1,
    "disappointed": 1,
    "bekaar": 1,
    "bakwas": 1,
}

_EXTREME_WAIT_RE = re.compile(r"\b(?:90|100|120)\s*(?:min|mins|minutes)\b")


def score_severity(text: object, theme: str = "other", sentiment: str = "neutral") -> dict:
    """Return severity score (1-5), label, and triggered urgency reasons."""
    raw = safe_str(text)
    low = raw.lower()
    if sentiment != "negative":
        return {"severity": 1, "level": "low", "reasons": []}

    pts = 2  # baseline for any negative review
    reasons: list[str] = []

    for term, weight in CRITICAL_TERMS.items():
        if term in low:
            pts += weight
            reasons.append(term)

    if _EXTREME_WAIT_RE.search(low):
        pts += 1
        reasons.append("90+ min wait")

    if theme in ("app_issue", "rude_staff") and ("payment" in low or "rude" in low or "shouted" in low):
        pts += 1

    sig = extract_text_signals(raw)
    if sig["is_shouting"] or sig["exclamations"] >= 2:
        pts += 1
        reasons.append("high emotion (caps/!)")

    score = max(1, min(5, pts))
    if score >= 5:
        level = "critical"
    elif score >= 4:
        level = "high"
    elif score >= 3:
        level = "medium"
    else:
        level = "low"

    return {"severity": score, "level": level, "reasons": reasons[:5]}
