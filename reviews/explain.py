"""Explainability helpers showing why a review received its theme and sentiment."""
from __future__ import annotations

from .emoji_map import extract_emoji_signals
from .rules import RulePrediction


def top_linear_features(
    vectorizer,
    classifier,
    text: str,
    predicted_label: str,
    top_k: int = 4,
) -> list[str]:
    """Extract top contributing n-gram features from a linear sklearn model, if available."""
    try:
        classes = list(classifier.classes_)
        if predicted_label not in classes or not hasattr(classifier, "coef_"):
            return []
        cls_idx = classes.index(predicted_label)
        vec = vectorizer.transform([text])
        coef = classifier.coef_[cls_idx] if classifier.coef_.shape[0] > 1 else classifier.coef_[0]
        names = vectorizer.get_feature_names_out()
        indices = vec.nonzero()[1]
        scored = [(float(vec[0, j] * coef[j]), str(names[j])) for j in indices]
        scored.sort(key=lambda item: -item[0])
        return [name for val, name in scored[:top_k] if val > 0]
    except Exception:
        return []


def build_explanation(
    rule_pred: RulePrediction,
    raw_text: str,
    source: str,
    ml_theme_features: list[str] | None = None,
    ml_sentiment_features: list[str] | None = None,
) -> dict:
    """Assemble a concise, human-readable explanation payload for a single review."""
    emoji_sig = extract_emoji_signals(raw_text)
    reasons: list[str] = []

    if rule_pred.is_sarcastic:
        reasons.append("sarcasm detected (positive praise + negative cue/emoji)")
    if rule_pred.negations_triggered:
        reasons.append(f"negation applied ({', '.join(rule_pred.negations_triggered)})")
    if emoji_sig.emojis_found:
        reasons.append(f"emojis: {' '.join(emoji_sig.emojis_found[:4])}")
    if rule_pred.matched_cues:
        kw_cues = [c for c in rule_pred.matched_cues if c.startswith("kw:")][:4]
        if kw_cues:
            reasons.append("keywords: " + ", ".join(c.split(":", 2)[2] for c in kw_cues))
    if ml_theme_features:
        reasons.append("model theme features: " + ", ".join(ml_theme_features[:3]))
    if ml_sentiment_features:
        reasons.append("model sentiment features: " + ", ".join(ml_sentiment_features[:3]))

    return {
        "source": source,
        "script": rule_pred.script,
        "sarcasm": rule_pred.is_sarcastic,
        "emojis": emoji_sig.emojis_found,
        "matched_cues": rule_pred.matched_cues[:8],
        "ml_theme_features": ml_theme_features or [],
        "ml_sentiment_features": ml_sentiment_features or [],
        "summary": "; ".join(reasons) if reasons else "general lexical distribution",
    }
