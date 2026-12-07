"""Slice-level accuracy evaluation (language/script, length, emoji presence, sarcasm)."""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reviews.emoji_map import extract_emoji_signals  # noqa: E402
from reviews.lang import detect_script  # noqa: E402
from reviews.rules import predict_rule  # noqa: E402


def compute_slice_metrics(
    texts: list[str],
    true_themes: list[str],
    true_sents: list[str],
    pred_themes: list[str],
    pred_sents: list[str],
) -> dict[str, dict]:
    """Compute theme and sentiment accuracy broken down by meaningful real-world slices."""
    buckets: dict[str, list[int]] = defaultdict(list)

    for idx, text in enumerate(texts):
        script = detect_script(text)
        buckets[f"script:{script}"].append(idx)

        wc = len(text.split())
        if wc <= 4:
            buckets["length:short(<=4w)"].append(idx)
        elif wc <= 12:
            buckets["length:medium(5-12w)"].append(idx)
        else:
            buckets["length:long(>12w)"].append(idx)

        esig = extract_emoji_signals(text)
        buckets["emoji:with_emoji" if esig.emojis_found else "emoji:no_emoji"].append(idx)

        rp = predict_rule(text)
        if rp.is_sarcastic:
            buckets["phenomenon:sarcasm_cue"].append(idx)
        if rp.secondary_theme is not None:
            buckets["phenomenon:two_problems"].append(idx)

    summary: dict[str, dict] = {}
    for name in sorted(buckets):
        idxs = buckets[name]
        n = len(idxs)
        t_acc = sum(1 for i in idxs if pred_themes[i] == true_themes[i]) / n
        s_acc = sum(1 for i in idxs if pred_sents[i] == true_sents[i]) / n
        summary[name] = {
            "count": n,
            "theme_acc": round(t_acc, 4),
            "sentiment_acc": round(s_acc, 4),
        }
    return summary
