"""Multilingual support: script detection (English, Hinglish, Devanagari), normalization, and lexicons."""
from __future__ import annotations

import difflib
import functools
import re

from .text_utils import clean_text, safe_str

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_WORD_RE = re.compile(r"[a-zA-Z\u0900-\u097F']+")

HINGLISH_MARKERS = {
    "thanda", "thandi", "tha", "thi", "the", "hai", "hain", "bahut", "bohot",
    "yaar", "bhai", "khana", "khaana", "galat", "mehenga", "mehnga", "aaya",
    "nahi", "nhi", "chalega", "mast", "badhiya", "badiya", "bekaar", "bekar",
    "kitna", "mein", "kahan", "paisa", "paise", "itna", "badtameezi", "kharab",
    "bilkul", "abhi", "tak", "kya", "bakwas", "accha", "acha", "maza", "ekdum",
    "theek", "thik", "thoda", "bhi", "garam", "chahiye", "mila", "laga", "gaya",
    "khul", "raha", "hone", "baad", "pehle", "ka", "ki", "ke",
}

# Variant spelling map for Hinglish & frequent review typos
HINGLISH_VARIANTS = {
    "thandaa": "thanda",
    "thnd": "thanda",
    "thndi": "thandi",
    "bohot": "bahut",
    "bht": "bahut",
    "mehnga": "mehenga",
    "mehanga": "mehenga",
    "mahanga": "mehenga",
    "mhnga": "mehenga",
    "galt": "galat",
    "glat": "galat",
    "badtamizi": "badtameezi",
    "badtamezi": "badtameezi",
    "badtamiz": "badtameezi",
    "bdtameezi": "badtameezi",
    "badiya": "badhiya",
    "badiyaa": "badhiya",
    "bekar": "bekaar",
    "bkaar": "bekaar",
    "bakwaas": "bakwas",
    "acha": "accha",
    "achha": "accha",
    "thik": "theek",
    "nhi": "nahi",
    "naahi": "nahi",
    "khaana": "khana",
    "paise": "paisa",
    "latee": "late",
    "delivry": "delivery",
    "delievry": "delivery",
    "dilevery": "delivery",
    "crashedd": "crashed",
    "expnsive": "expensive",
    "expensiv": "expensive",
    "paymnt": "payment",
    "paymet": "payment",
    "refnd": "refund",
    "missng": "missing",
    "mising": "missing",
    "wrng": "wrong",
    "shoted": "shouted",
    "chilledd": "chilled",
    "oredr": "order",
    "ordr": "order",
    "fien": "fine",
    "cmobo": "combo",
    "wotrh": "worth",
}

# Canonical words eligible for fuzzy typo correction (len >= 5 to avoid false positives)
FUZZY_CANONICAL = [
    "delivery", "delayed", "minutes", "waiting", "tracking", "forever",
    "thanda", "lukewarm", "microwave", "freezing", "soggy", "reheated",
    "missing", "instead", "wrong", "galat", "ordered", "order", "dessert", "chutney",
    "shouted", "argued", "badtameezi", "behaviour", "impatient", "friendly", "support",
    "expensive", "mehenga", "costly", "overpriced", "delivery charge", "packing", "hidden",
    "crashed", "payment", "deducted", "coupon", "refund", "checkout", "discount", "froze",
    "badhiya", "bekaar", "bakwas", "chalega", "pathetic", "disappointed", "combo", "worth",
]


def detect_script(text: object) -> str:
    """Detect whether a review is English, Hinglish, Devanagari, or mixed."""
    s = safe_str(text)
    has_dev = bool(_DEVANAGARI_RE.search(s))
    has_latin = bool(re.search(r"[a-zA-Z]", s))
    if has_dev and has_latin:
        return "mixed"
    if has_dev:
        return "devanagari"
    tokens = set(re.findall(r"[a-zA-Z]+", s.lower()))
    if tokens & HINGLISH_MARKERS:
        return "hinglish"
    return "english"


@functools.lru_cache(maxsize=8192)
def normalize_token(tok: str, enable_fuzzy: bool = True) -> str:
    """Normalize a single token using Hinglish variant map and conservative fuzzy match."""
    low = tok.lower()
    if low in HINGLISH_VARIANTS:
        return HINGLISH_VARIANTS[low]
    if enable_fuzzy and len(low) >= 5 and low.isascii() and low.isalpha():
        if low not in FUZZY_CANONICAL and low not in HINGLISH_MARKERS:
            matches = difflib.get_close_matches(low, FUZZY_CANONICAL, n=1, cutoff=0.84)
            if matches:
                return matches[0]
    return low


def normalize_multilingual_text(text: object, enable_fuzzy: bool = True) -> str:
    """Clean text and normalize Hinglish spellings + common typos."""
    cleaned = clean_text(text)
    if not cleaned:
        return ""
    out_tokens: list[str] = []
    for raw_tok in cleaned.split(" "):
        # Preserve pure punctuation or emojis
        m = _WORD_RE.fullmatch(raw_tok)
        if m:
            out_tokens.append(normalize_token(raw_tok, enable_fuzzy=enable_fuzzy))
        else:
            # Normalize alpha substrings inside punctuated tokens (e.g., "late!!")
            out_tokens.append(
                _WORD_RE.sub(lambda mm: normalize_token(mm.group(0), enable_fuzzy=enable_fuzzy), raw_tok)
            )
    return " ".join(out_tokens)


# Multilingual theme cues: (pattern, weight). Longer / exact phrases carry higher weight.
THEME_LEXICON: dict[str, list[tuple[str, float]]] = {
    "late_delivery": [
        # English
        ("minutes late", 3.0), ("min late", 3.0), ("mins late", 3.0), ("hours late", 3.0),
        ("took forever", 2.8), ("slow delivery", 2.6), ("delivery time", 2.0), ("still waiting", 2.5),
        ("waited", 1.8), ("delayed", 2.4), ("delay", 2.2), ("roaming around", 2.4),
        ("tracking showed", 2.0), ("nearby for", 2.0), ("reached after", 2.2), ("came after", 2.0),
        ("lunch at dinner", 2.8), ("ate maggi instead", 2.5), ("stopped for chai", 2.5),
        ("estimated", 1.6), ("slower than usual", 2.2), ("just 45 mins", 2.4), ("just 50 mins", 2.4),
        ("just 60 mins", 2.4), ("just 75 mins", 2.4), ("just 90 mins", 2.4),
        ("love waiting", 2.2), ("late", 1.9),
        # Hinglish
        ("kitna late", 2.8), ("bahut time laga", 2.8), ("time laga", 2.2), ("abhi tak nahi aaya", 2.8),
        ("thoda late", 2.2), ("ho gaye", 1.4),
        # Devanagari Hindi / Marathi
        ("देर", 2.6), ("देरी", 2.6), ("लेट", 2.6), ("उशीर", 2.6), ("वेळ लागला", 2.6),
        ("अजून आले नाही", 2.8), ("अभी तक नहीं आया", 2.8),
    ],
    "cold_food": [
        # English
        ("ice cold", 3.2), ("stone cold", 3.2), ("cold and soggy", 3.0), ("cold and limp", 3.0),
        ("not even warm", 2.8), ("had to microwave", 2.8), ("microwave", 2.4), ("reheated", 2.4),
        ("lukewarm", 2.6), ("freezing", 2.4), ("gone hard", 2.0), ("free fridge service", 2.8),
        ("chilled", 2.2), ("warm-ish", 2.0), ("cold food", 3.0), ("cold", 2.3),
        # Hinglish
        ("thanda", 2.8), ("thandi", 2.8), ("garam khana chahiye", 2.8),
        # Devanagari
        ("ठंडा", 2.8), ("थंड", 2.8), ("गार", 2.4), ("थंडगार", 2.8),
    ],
    "wrong_item": [
        # English
        ("wrong order", 3.0), ("wrong item", 3.0), ("instead of", 2.8), ("half my order", 2.8),
        ("half the order", 2.8), ("someone else's order", 3.0), ("never ordered", 2.8),
        ("item missing", 2.8), ("missing from", 2.8), ("was missing", 2.6), ("missing", 2.3),
        ("not in bag", 2.6), ("asked for no", 2.2), ("full of", 1.8), ("got only 1", 2.4),
        ("extra cheese, no cheese", 2.8), ("small mixup", 2.4), ("mystery box", 2.6),
        ("surprise", 1.5), ("different drink", 2.4), ("wrong", 2.0),
        # Hinglish
        ("galat order", 3.0), ("galat", 2.2), ("kahan hai", 2.2), ("bag mein nahi", 2.8),
        # Devanagari
        ("चुकीची", 2.8), ("चुकीचा", 2.8), ("गलत", 2.8), ("गहाळ", 2.6), ("गायब", 2.6),
        ("मिळाले नाही", 2.4), ("नहीं था", 2.0),
    ],
    "rude_staff": [
        # English
        ("rude rider", 3.0), ("rude behaviour", 3.0), ("rude behavior", 3.0), ("was rude", 2.8),
        ("so rude", 2.8), ("very rude", 2.8), ("shouted at me", 3.0), ("yelled at me", 3.0),
        ("hung up on me", 3.0), ("argued about", 2.8), ("threw the bag", 3.0), ("threw my food", 3.0),
        ("bad language", 2.8), ("bad behaviour", 2.8), ("not very friendly", 2.4),
        ("wasn't very friendly", 2.4), ("didn't help", 2.0), ("impatient", 2.4),
        ("in a hurry", 1.8), ("refused to come", 2.6), ("great manners", 2.2),
        ("rude", 2.5), ("shouted", 2.5), ("yelled", 2.5), ("attitude", 2.0),
        # Hinglish
        ("badtameezi", 3.0), ("attitude bahut kharab", 3.0), ("kharab hai", 1.6),
        # Devanagari
        ("उद्धट", 2.8), ("बदतमीज़ी", 3.0), ("बदतमीजी", 3.0), ("ओरडला", 2.6), ("चिल्लाया", 2.6),
    ],
    "price": [
        # English
        ("way too expensive", 3.0), ("too expensive", 2.8), ("too costly", 2.8), ("overpriced", 2.8),
        ("delivery charge", 2.8), ("delivery fee", 2.8), ("surge fee", 3.0), ("packing charge", 3.0),
        ("hidden charges", 3.0), ("not worth the money", 2.8), ("worth the money", 2.2),
        ("value for money", 3.0), ("great value", 2.8), ("combo offer", 3.0), ("great deal", 2.6),
        ("worth it", 2.4), ("taxes and fees", 2.8), ("doubled my bill", 2.8),
        ("prices went up", 2.8), ("prices are ok", 2.6), ("bit pricey", 2.6), ("pricey", 2.4),
        ("costs double", 2.6), ("fees are slightly high", 2.6), ("wow so cheap", 2.4),
        ("cheap and filling", 2.4), ("portion was tiny", 2.2), ("expensive", 2.4), ("costly", 2.3),
        # Hinglish
        ("bahut mehenga", 3.0), ("mehenga", 2.8), ("itna paisa", 2.6),
        # Devanagari
        ("महाग", 2.8), ("महंगा", 2.8), ("जास्त पैसे", 2.6), ("किंमत जास्त", 2.6),
    ],
    "app_issue": [
        # English
        ("app crashed", 3.2), ("app crash", 3.2), ("crashed during payment", 3.2),
        ("payment deducted", 3.2), ("payment failed", 3.0), ("double payment", 3.2),
        ("coupon code", 2.8), ("promo code", 2.8), ("discount not given", 3.0),
        ("logging me out", 3.0), ("map is stuck", 2.8), ("cant track", 2.6), ("can't track", 2.6),
        ("otp never came", 3.0), ("refund still not", 2.8), ("error 500", 3.0),
        ("app froze", 3.0), ("app is so slow", 2.8), ("app was a bit slow", 2.6),
        ("app was slow", 2.6), ("restart the app", 2.8), ("app is ok", 2.6),
        ("app design", 2.6), ("cannot add address", 2.8), ("app not working", 3.0),
        ("nothing loads", 2.8), ("crashes every time", 3.0), ("crashed", 2.6), ("coupon", 2.3),
        ("otp", 2.3), ("checkout", 2.0),
        # Hinglish
        ("app hang", 3.0), ("khul hi nahi raha", 3.0), ("update ke baad app", 2.8),
        # Devanagari
        ("ऐप क्रैश", 3.0), ("अॅप क्रॅश", 3.0), ("पेमेंट", 2.4), ("कूपन", 2.4), ("रिफंड", 2.2),
    ],
}

# Positive & neutral cues used by rules + sarcasm detector
POSITIVE_PHRASES = [
    "loved the", "loved it", "love the", "amazing", "best", "yummy", "tasty and fresh",
    "superb", "10/10", "perfect", "always on time", "thank you", "thanks", "will order again",
    "keep it up", "recommended", "go-to app", "tasted like home", "good packaging",
    "very polite", "easy to use", "mast", "badhiya", "maza aa gaya", "good value",
    "cheap and filling", "great deal", "worth it", "good", "nice", "tasty", "great", "lovely",
    "अच्छा", "बढ़िया", "स्वादिष्ट", "छान", "उत्तम", "मस्त",
]

NEUTRAL_PHRASES = [
    "it was ok", "was ok", "ok ok", "average", "theek tha", "not bad", "nothing special",
    "normal experience", "could be better", "not great, not terrible", "nothing to complain",
    "same as always", "same taste as last time", "first time ordering", "was fine",
    "was alright", "chalega", "not a big deal", "not a big thing", "no issue", "no problem",
    "whatever", "getting used to it", "slightly cold", "bit cold", "a bit slow",
    "bit delayed", "bit pricey", "slightly high", "small mixup", "bit impatient",
    "ठीक था", "सरासरी", "ठीक आहे",
]

NEGATIVE_OTHER_PHRASES = [
    "too spicy", "taste was bad", "too much oil", "a bit oily", "found a hair", "hair in my food",
    "tasted stale", "stale", "packaging leaked", "leaked everywhere", "bekaar", "undercooked",
    "bakwas", "pathetic", "worst", "1 star", "never ordering again", "disappointed",
    "uninstalling", "food poisoning", "खराब", "बेकार", "घाण", "शिळे", "बासी",
]
