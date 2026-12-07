"""Rule-based baseline with negation, sarcasm, mixed-meaning, and multi-problem resolution."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .emoji_map import extract_emoji_signals
from .lang import (
    NEGATIVE_OTHER_PHRASES,
    NEUTRAL_PHRASES,
    POSITIVE_PHRASES,
    THEME_LEXICON,
    detect_script,
    normalize_multilingual_text,
)
from .text_utils import extract_text_signals, safe_str

PROBLEMS = ("late_delivery", "cold_food", "wrong_item", "rude_staff", "price", "app_issue")

# Positive negation of a problem (e.g. "not late", "never cold") -> not a complaint
_NEGATED_GOOD_PATTERNS = [
    (re.compile(r"\b(?:not|never|wasn't|isnt|isn't)\s+(?:at\s+all\s+)?late\b"), "late_delivery"),
    (re.compile(r"\b(?:not|never|wasn't|isnt|isn't)\s+(?:at\s+all\s+)?cold\b"), "cold_food"),
    (re.compile(r"\b(?:nothing|no\s+items?)\s+missing\b"), "wrong_item"),
    (re.compile(r"\b(?:not|never|wasn't)\s+rude\b"), "rude_staff"),
    (re.compile(r"\b(?:not|never)\s+(?:too\s+)?(?:expensive|costly|overpriced)\b"), "price"),
    (re.compile(r"\balways\s+on\s+time\b"), "late_delivery"),
    (re.compile(r"\bsuper\s+fast\s+delivery\b(?!.*\b(?:just|only)\s+\d+\s+min)"), "late_delivery"),
    (re.compile(r"\bhot\s+food\b"), "cold_food"),
    (re.compile(r"\brider\s+was\s+(?:very\s+)?polite\b"), "rude_staff"),
    (re.compile(r"\bgreat\s+app\b(?!.*crash)"), "app_issue"),
]

_PRICE_PATTERN_RE = re.compile(r"\brs\.?\s*\d+\s+for\s+(?:a\s+|small|tiny|\d+\s+pieces?)|\b\d+\s+hours?\s+for\s+a\b")

# Sarcasm patterns combining positive framing with negative facts
_SARCASM_PATTERNS = [
    re.compile(r"\b(?:great|amazing|super\s+fast|wow|love|thanks)\b.*\b(?:late|mins?|minutes|hours?|waiting|dinner\s+time)\b"),
    re.compile(r"\b(?:loved|nice|thanks)\b.*\b(?:cold|chilled|fridge)\b"),
    re.compile(r"\b(?:thanks|love|great\s+job)\b.*\b(?:surprise|mystery\s+box|missing|instead|got)\b"),
    re.compile(r"\b(?:lovely|very\s+polite|great\s+manners)\b.*\b(?:shouted|hung\s+up|threw|rude)\b"),
    re.compile(r"\b(?:great\s+value|wow\s+so\s+cheap|love\s+paying)\b.*\brs\s*\d+"),
    re.compile(r"\b(?:love\s+how|great\s+app|nice\s+update)\b.*\b(?:crash|crashes|crashed|nothing\s+loads)\b"),
]

_MILD_MITIGATORS = re.compile(
    r"\b(?:but\s+(?:ok|fine|chalega|taste\s+was\s+fine|no\s+issue|they\s+refunded)|"
    r"not\s+a\s+big\s+(?:deal|thing)|no\s+issue|no\s+problem|a\s+little\s+late\s+but\s+(?:ok|fine)|"
    r"thoda\s+late\s+tha\s+but\s+chalega|reheated\s+it)\b"
)

_CONTRAST_SPLIT_RE = re.compile(r"\b(?:but|though|however|lekin)\b")


@dataclass
class RulePrediction:
    theme: str
    secondary_theme: str | None
    sentiment: str
    confidence: float
    theme_confidence: float
    sentiment_confidence: float
    is_sarcastic: bool
    negations_triggered: list[str] = field(default_factory=list)
    matched_cues: list[str] = field(default_factory=list)
    theme_scores: dict[str, float] = field(default_factory=dict)
    script: str = "english"


def _find_phrase_positions(text: str, phrase: str) -> list[int]:
    """Find occurrences using word boundaries for ASCII text so 'plate' != 'late'."""
    if phrase.isascii():
        pattern = r"(?<![a-zA-Z0-9])" + re.escape(phrase) + r"(?![a-zA-Z0-9])"
    else:
        pattern = re.escape(phrase)
    return [m.start() for m in re.finditer(pattern, text)]


def predict_rule(text: object) -> RulePrediction:
    """Apply multilingual keywords, emojis, negation, sarcasm, and contrast rules."""
    raw = safe_str(text).strip()
    if not raw:
        return RulePrediction(
            theme="other",
            secondary_theme=None,
            sentiment="neutral",
            confidence=0.35,
            theme_confidence=0.4,
            sentiment_confidence=0.35,
            is_sarcastic=False,
            matched_cues=["empty_input"],
            script="english",
        )

    norm = normalize_multilingual_text(raw)
    script = detect_script(raw)
    emoji_sig = extract_emoji_signals(raw)
    text_sig = extract_text_signals(raw)

    negations_triggered: list[str] = []
    blocked_themes: set[str] = set()
    matched_cues: list[str] = []

    for pat, blocked_theme in _NEGATED_GOOD_PATTERNS:
        if pat.search(norm):
            blocked_themes.add(blocked_theme)
            negations_triggered.append(f"negated:{blocked_theme}")

    # Score problem themes, giving first-mentioned complaint a priority boost
    theme_scores: dict[str, float] = {t: 0.0 for t in PROBLEMS}
    first_pos: dict[str, int] = {}
    text_len = max(len(norm), 1)

    for theme, entries in THEME_LEXICON.items():
        if theme in blocked_themes:
            continue
        for phrase, weight in entries:
            positions = _find_phrase_positions(norm, phrase)
            if positions:
                pos = positions[0]
                # Earlier mention gets up to +35% weight (brief: "first and most")
                position_bonus = 1.0 + 0.35 * (1.0 - pos / text_len)
                # Contrast boost if phrase appears after "food was tasty but ..."
                contrast_match = _CONTRAST_SPLIT_RE.search(norm)
                if contrast_match and pos > contrast_match.start():
                    position_bonus += 0.25
                theme_scores[theme] += weight * position_bonus
                if theme not in first_pos or pos < first_pos[theme]:
                    first_pos[theme] = pos
                matched_cues.append(f"kw:{theme}:{phrase}")

    # Add price / time numeric patterns (e.g. "rs 249 for a small pizza", "2 hours for a dosa")
    m_price = re.search(r"\brs\.?\s*\d+\s+for\s+(?:a\s+|small|tiny|\d+\s+pieces?)", norm)
    if m_price and "price" not in blocked_themes:
        theme_scores["price"] += 2.8
        first_pos.setdefault("price", m_price.start())
        matched_cues.append("kw:price:rs_for_item")
    m_hours = re.search(r"\b\d+\s+hours?\s+for\s+a\b", norm)
    if m_hours and "late_delivery" not in blocked_themes:
        theme_scores["late_delivery"] += 2.8
        first_pos.setdefault("late_delivery", m_hours.start())
        matched_cues.append("kw:late_delivery:hours_for_item")

    # Add emoji theme scores
    for theme, e_score in emoji_sig.theme_scores.items():
        if theme not in blocked_themes:
            theme_scores[theme] = theme_scores.get(theme, 0.0) + e_score
            matched_cues.append(f"emoji:{theme}")

    # Pick primary and optional secondary theme
    ranked = sorted(
        ((t, sc) for t, sc in theme_scores.items() if sc > 0.0),
        key=lambda item: (-item[1], first_pos.get(item[0], 10**9), item[0]),
    )

    if ranked and ranked[0][1] >= 1.5:
        primary_theme = ranked[0][0]
        secondary_theme = ranked[1][0] if len(ranked) > 1 and ranked[1][1] >= 2.0 else None
        top_sc = ranked[0][1]
        second_sc = ranked[1][1] if len(ranked) > 1 else 0.0
        theme_conf = min(0.97, 0.55 + 0.12 * (top_sc - second_sc) + 0.04 * min(top_sc, 5.0))
    else:
        primary_theme = "other"
        secondary_theme = None
        theme_conf = 0.72 if not ranked else 0.48

    # Sentiment scoring
    pos_score = 0.0
    neg_score = 0.0
    neu_score = 0.0

    # Handle contrast like "food was tasty but cold" -> downweight praise before "but"
    contrast_m = _CONTRAST_SPLIT_RE.search(norm)
    pre_contrast_end = contrast_m.start() if contrast_m else None

    for phrase in POSITIVE_PHRASES:
        positions = _find_phrase_positions(norm, phrase)
        if positions:
            w = 2.0
            if pre_contrast_end is not None and positions[0] < pre_contrast_end and primary_theme != "other":
                w = 0.4  # Praise before "but <problem>" shouldn't flip negative to positive
            pos_score += w
            matched_cues.append(f"pos:{phrase}")

    for phrase in NEUTRAL_PHRASES:
        if _find_phrase_positions(norm, phrase):
            neu_score += 2.3
            matched_cues.append(f"neu:{phrase}")

    for phrase in NEGATIVE_OTHER_PHRASES:
        if _find_phrase_positions(norm, phrase):
            neg_score += 2.6
            matched_cues.append(f"neg:{phrase}")

    # Problem themes imply negative sentiment unless explicitly mitigated
    if primary_theme != "other":
        neg_score += 2.0

    # Emoji sentiment
    for s_label, e_sc in emoji_sig.sentiment_scores.items():
        if s_label == "positive":
            pos_score += e_sc
        elif s_label == "negative":
            neg_score += e_sc
        elif s_label == "neutral":
            neu_score += e_sc
        matched_cues.append(f"emoji_sent:{s_label}")

    # Mild mitigators ("a little late but ok", "not a big deal", "no issue")
    has_mitigator = bool(_MILD_MITIGATORS.search(norm))
    if has_mitigator:
        neu_score += 2.8
        neg_score = max(0.0, neg_score - 1.3)
        matched_cues.append("rule:mitigator")

    # Negated negatives like "not bad", "not terrible" -> neutral
    if re.search(r"\b(?:not|never)\s+(?:bad|terrible|horrible|awful)\b", norm):
        neu_score += 3.5
        neg_score = max(0.0, neg_score - 2.0)
        negations_triggered.append("negated_negative")

    # Negated positives like "not good", "not tasty", "not worth"
    if re.search(r"\b(?:not|never|wasn't|isn't)\s+(?:very\s+)?(?:good|tasty|fresh|worth|working|placed|given)\b", norm):
        neg_score += 2.8
        pos_score = max(0.0, pos_score - 1.8)
        negations_triggered.append("negated_positive")

    # Sarcasm detection
    is_sarcastic = False
    if any(p.search(norm) for p in _SARCASM_PATTERNS):
        is_sarcastic = True
    elif emoji_sig.has_sarcasm_emoji and (primary_theme != "other" or pos_score > 0):
        # E.g. "great, only 90 mins late 👏" or "amazing service 🙄"
        is_sarcastic = True
    elif primary_theme != "other" and pos_score >= 2.0 and not has_mitigator and "worth it" not in norm and "good value" not in norm and "great deal" not in norm and "cheap and filling" not in norm:
        # Positive phrasing paired directly with an unmitigated complaint ("great, 90 mins late")
        is_sarcastic = True

    if is_sarcastic:
        neg_score += 4.5
        pos_score = 0.0
        matched_cues.append("rule:sarcasm")

    # Shouting / multi-exclamation boost for negative complaints
    if text_sig["is_shouting"] and (primary_theme != "other" or neg_score > 0):
        neg_score += 1.0
        matched_cues.append("signal:shouting")

    # Decide sentiment
    scores_map = {"negative": neg_score, "neutral": neu_score, "positive": pos_score}
    if max(scores_map.values()) == 0.0:
        sentiment = "neutral"
        sent_conf = 0.42
    else:
        ordered_sent = sorted(scores_map.items(), key=lambda kv: (-kv[1], kv[0]))
        sentiment = ordered_sent[0][0]
        margin = ordered_sent[0][1] - ordered_sent[1][1]
        sent_conf = min(0.97, 0.52 + 0.12 * margin + 0.04 * min(ordered_sent[0][1], 5.0))

    overall_conf = round(min(theme_conf, sent_conf), 3)

    return RulePrediction(
        theme=primary_theme,
        secondary_theme=secondary_theme,
        sentiment=sentiment,
        confidence=overall_conf,
        theme_confidence=round(theme_conf, 3),
        sentiment_confidence=round(sent_conf, 3),
        is_sarcastic=is_sarcastic,
        negations_triggered=negations_triggered,
        matched_cues=matched_cues[:12],
        theme_scores={k: round(v, 2) for k, v in theme_scores.items() if v > 0},
        script=script,
    )
