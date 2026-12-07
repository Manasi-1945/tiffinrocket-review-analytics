"""Emoji-to-theme, sentiment, and sarcasm signal mapping (pure Python, zero dependencies)."""
from __future__ import annotations

from dataclasses import dataclass

from .text_utils import safe_str

EMOJI_THEME: dict[str, tuple[str, float]] = {
    "🥶": ("cold_food", 2.5),
    "🧊": ("cold_food", 2.2),
    "❄️": ("cold_food", 2.0),
    "☃️": ("cold_food", 1.8),
    "🐢": ("late_delivery", 2.2),
    "🐌": ("late_delivery", 2.2),
    "⏰": ("late_delivery", 2.0),
    "⏳": ("late_delivery", 1.8),
    "⌛": ("late_delivery", 1.8),
    "🕐": ("late_delivery", 1.2),
    "🍟": ("wrong_item", 1.0),
    "📦": ("wrong_item", 1.0),
    "❓": ("wrong_item", 1.0),
    "🗣️": ("rude_staff", 1.2),
    "💸": ("price", 2.2),
    "💰": ("price", 1.5),
    "🤑": ("price", 1.5),
    "📱": ("app_issue", 1.8),
    "🐛": ("app_issue", 1.5),
    "💳": ("app_issue", 1.5),
}

EMOJI_SENTIMENT: dict[str, tuple[str, float]] = {
    # Negative
    "😡": ("negative", 2.5),
    "😤": ("negative", 2.2),
    "👎": ("negative", 2.5),
    "🤬": ("negative", 2.8),
    "😞": ("negative", 2.0),
    "😠": ("negative", 2.3),
    "😢": ("negative", 1.8),
    "😭": ("negative", 1.8),
    "💔": ("negative", 2.0),
    "🤢": ("negative", 2.4),
    "🤮": ("negative", 2.6),
    "🥶": ("negative", 1.6),
    "💩": ("negative", 2.5),
    # Positive
    "😋": ("positive", 2.4),
    "❤️": ("positive", 2.5),
    "❤": ("positive", 2.5),
    "👍": ("positive", 2.2),
    "🔥": ("positive", 2.0),
    "😍": ("positive", 2.5),
    "🙏": ("positive", 1.8),
    "😊": ("positive", 2.0),
    "🥳": ("positive", 2.2),
    "🌟": ("positive", 1.8),
    "⭐": ("positive", 1.8),
    "👌": ("positive", 2.0),
    "💯": ("positive", 2.2),
    # Neutral
    "😐": ("neutral", 2.0),
    "🤷": ("neutral", 2.0),
    "🫤": ("neutral", 2.0),
    "😶": ("neutral", 1.6),
}

# Emojis commonly used sarcastically in reviews when paired with positive words or problems
SARCASM_EMOJIS = {"🙄", "👏", "🙃", "🤡"}
AMBIGUOUS_LAUGH_EMOJIS = {"😂", "🤣"}


@dataclass
class EmojiSignals:
    emojis_found: list[str]
    theme_scores: dict[str, float]
    sentiment_scores: dict[str, float]
    has_sarcasm_emoji: bool
    has_laugh_emoji: bool
    is_emoji_only: bool


def extract_emoji_signals(text: object) -> EmojiSignals:
    """Detect known theme, sentiment, and sarcasm emojis in text."""
    raw = safe_str(text)
    found: list[str] = []
    theme_scores: dict[str, float] = {}
    sentiment_scores: dict[str, float] = {}
    has_sarcasm = False
    has_laugh = False

    all_known = set(EMOJI_THEME) | set(EMOJI_SENTIMENT) | SARCASM_EMOJIS | AMBIGUOUS_LAUGH_EMOJIS
    for ch in raw:
        if ch in all_known:
            found.append(ch)
            if ch in EMOJI_THEME:
                t, w = EMOJI_THEME[ch]
                theme_scores[t] = theme_scores.get(t, 0.0) + w
            if ch in EMOJI_SENTIMENT:
                s, w = EMOJI_SENTIMENT[ch]
                sentiment_scores[s] = sentiment_scores.get(s, 0.0) + w
            if ch in SARCASM_EMOJIS:
                has_sarcasm = True
            if ch in AMBIGUOUS_LAUGH_EMOJIS:
                has_laugh = True

    stripped_non_emoji = "".join(ch for ch in raw if ch not in all_known and not ch.isspace())
    # Ignore variation selectors like \ufe0f and zero-width joiners
    stripped_non_emoji = stripped_non_emoji.replace("\ufe0f", "").replace("\u200d", "")
    is_emoji_only = bool(found) and len(stripped_non_emoji) == 0

    return EmojiSignals(
        emojis_found=found,
        theme_scores=theme_scores,
        sentiment_scores=sentiment_scores,
        has_sarcasm_emoji=has_sarcasm,
        has_laugh_emoji=has_laugh,
        is_emoji_only=is_emoji_only,
    )


def emojis_to_feature_tokens(text: object) -> str:
    """Convert emojis into text tokens so TF-IDF / Naive Bayes can learn from them cleanly."""
    sig = extract_emoji_signals(text)
    tokens: list[str] = []
    for t in sig.theme_scores:
        tokens.append(f"__emoji_theme_{t}__")
    for s in sig.sentiment_scores:
        tokens.append(f"__emoji_sent_{s}__")
    if sig.has_sarcasm_emoji:
        tokens.append("__emoji_sarcasm__")
    if sig.has_laugh_emoji:
        tokens.append("__emoji_laugh__")
    return " ".join(tokens)
