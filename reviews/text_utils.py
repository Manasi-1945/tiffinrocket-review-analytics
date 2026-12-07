"""Text cleaning, robustness, and privacy masking utilities for customer reviews."""
from __future__ import annotations

import re

MAX_REVIEW_CHARS = 4000

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s-]?)?(?:\d[\s-]?){10}(?!\d)")
_ORDER_ID_RE = re.compile(r"(?:\border(?:\s*id)?\s*[:#-]\s*|\bORD[-#]?|#)(?=[A-Z0-9-]*\d)[A-Z0-9-]{4,}\b", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")
_REPEAT_CHAR_RE = re.compile(r"([a-zA-Z])\1{2,}")

SLANG_MAP = {
    "pls": "please",
    "plz": "please",
    "thx": "thanks",
    "tx": "thanks",
    "tbh": "to be honest",
    "mins": "minutes",
    "min": "minutes",
    "hrs": "hours",
    "hr": "hour",
    "soo": "so",
    "vry": "very",
    "bcoz": "because",
    "cz": "because",
    "ur": "your",
    "u": "you",
    "msg": "message",
    "delivry": "delivery",
    "dlvry": "delivery",
    "recieved": "received",
    "experiance": "experience",
    "resturant": "restaurant",
    "biriyani": "biryani",
    "paymnt": "payment",
    "refnd": "refund",
    "expnsive": "expensive",
}


def safe_str(text: object, max_chars: int = MAX_REVIEW_CHARS) -> str:
    """Safely convert any input to a bounded string without raising on None/odd types."""
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    if len(text) > max_chars:
        text = text[:max_chars]
    return text


def mask_pii(text: object) -> str:
    """Mask phone numbers, email addresses, and order IDs before logging or LLM calls."""
    s = safe_str(text)
    if not s:
        return ""
    s = _EMAIL_RE.sub("[EMAIL]", s)
    s = _PHONE_RE.sub("[PHONE]", s)
    s = _ORDER_ID_RE.sub("[ORDER_ID]", s)
    return s


def collapse_repeated_chars(text: str) -> str:
    """Collapse 3+ consecutive identical letters (e.g., 'sooo' -> 'soo', 'goood' -> 'good')."""
    return _REPEAT_CHAR_RE.sub(r"\1\1", text)


def expand_slang(text: str) -> str:
    """Expand common review abbreviations and frequent misspellings."""
    tokens = text.split(" ")
    out = []
    for tok in tokens:
        stripped = tok.strip(".,!?;:\"'()")
        lower = stripped.lower()
        if lower in SLANG_MAP:
            out.append(tok.replace(stripped, SLANG_MAP[lower]) if stripped else SLANG_MAP[lower])
        else:
            out.append(tok)
    return " ".join(out)


def clean_text(text: object, mask_personal: bool = False) -> str:
    """Normalize review text while keeping emojis, Devanagari script, and punctuation cues."""
    s = safe_str(text).strip()
    if not s:
        return ""
    if mask_personal:
        s = mask_pii(s)
    s = _URL_RE.sub(" ", s)
    s = collapse_repeated_chars(s)
    s = _WHITESPACE_RE.sub(" ", s).strip()
    s = expand_slang(s)
    return s.lower()


def extract_text_signals(text: object) -> dict:
    """Extract surface signals like shouting (all caps), exclamation density, and length."""
    raw = safe_str(text).strip()
    alpha_chars = [c for c in raw if c.isalpha()]
    upper_chars = [c for c in alpha_chars if c.isupper()]
    upper_ratio = (len(upper_chars) / len(alpha_chars)) if alpha_chars else 0.0
    return {
        "char_len": len(raw),
        "word_count": len(raw.split()) if raw else 0,
        "exclamations": raw.count("!"),
        "questions": raw.count("?"),
        "upper_ratio": round(upper_ratio, 3),
        "is_shouting": len(alpha_chars) >= 6 and upper_ratio >= 0.65,
    }
