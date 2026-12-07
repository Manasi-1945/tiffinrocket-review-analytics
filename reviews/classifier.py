"""Theme and sentiment for TiffinRocket reviews, and the weekly report.

Write `classify` and `weekly_report` so they do exactly what their docstrings say. `load_reviews` is done for you.
Use any approach you like (rules, a trained model, an AI model through llm.py, or a mix): RESEARCH.md says why.
You may add files, modules and packages (list them in requirements.txt), but keep these two functions importable
as `from reviews import classify, weekly_report`.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

from .hybrid import HybridReviewClassifier

THEMES = ("late_delivery", "cold_food", "wrong_item", "rude_staff", "price", "app_issue", "other")
SENTIMENTS = ("positive", "negative", "neutral")
DATA = Path(__file__).resolve().parents[1] / "data" / "reviews.csv"
CLEANED_DATA = Path(__file__).resolve().parents[1] / "data" / "reviews_cleaned.csv"

_CACHED_MODEL: HybridReviewClassifier | None = None
_CACHED_SOURCE_KEY: str | None = None


def load_reviews(path: str | Path = DATA) -> list[dict]:
    """Every row of reviews.csv as a dict of strings: review_id, date, text, theme, sentiment
    (theme and sentiment are "" when the review is not labelled). Done for you."""
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _load_training_rows() -> tuple[list[str], list[str], list[str], str]:
    """Load labelled rows from cleaned dataset if newer than DATA, else data/reviews.csv."""
    if CLEANED_DATA.exists() and (not DATA.exists() or CLEANED_DATA.stat().st_mtime >= DATA.stat().st_mtime):
        source_path = CLEANED_DATA
    else:
        source_path = DATA
    if not source_path.exists():
        return [], [], [], "none"
    rows = load_reviews(source_path)
    labelled = [
        r for r in rows
        if r.get("theme") in THEMES and r.get("sentiment") in SENTIMENTS and r.get("text", "").strip()
    ]
    texts = [r["text"] for r in labelled]
    themes = [r["theme"] for r in labelled]
    sentiments = [r["sentiment"] for r in labelled]
    return texts, themes, sentiments, f"{source_path}:{len(texts)}"


def get_classifier(retrain: bool = False) -> HybridReviewClassifier:
    """Return a lazily trained HybridReviewClassifier cached in memory."""
    global _CACHED_MODEL, _CACHED_SOURCE_KEY
    texts, themes, sentiments, source_key = _load_training_rows()
    if _CACHED_MODEL is not None and not retrain and _CACHED_SOURCE_KEY == source_key:
        return _CACHED_MODEL

    clf = HybridReviewClassifier(random_state=42)
    if texts:
        clf.fit(texts, themes, sentiments)
    _CACHED_MODEL = clf
    _CACHED_SOURCE_KEY = source_key
    return clf


def classify_detailed(texts: list[str], include_explain: bool = True) -> list[dict]:
    """Extended classification returning confidence, needs_human_review, severity, and explanation."""
    if not texts:
        return []
    return get_classifier().predict_detailed(texts, include_explain=include_explain)


def classify(texts: list[str]) -> list[dict]:
    """One {"theme": str, "sentiment": str} per text, in the same order (an empty list gives []).

    theme is one of THEMES: the main problem the review is about. When a review mentions two problems, it is the
    one the customer complains about first and most. A review with no problem (praise, "it was ok", or a complaint
    that is none of the six, such as the taste) is "other".
    sentiment is one of SENTIMENTS: how the customer feels. Sarcasm counts as what they mean:
    "great, only 90 minutes late" is negative.

    We call it on a few hundred reviews you have never seen, written the same way as yours.
    """
    if not texts:
        return []
    return get_classifier().predict(texts)


def weekly_report(reviews: list[dict], week_start: str) -> list[dict]:
    """The top 3 problems in one week, as [{"theme": str, "count": int, "example": str}, ...].

    reviews: dicts with at least "date" ("YYYY-MM-DD") and "text". If a review already has "theme" and "sentiment"
    (both non-empty), use them as they are; otherwise classify it.
    week_start: "YYYY-MM-DD"; the week is that day and the 6 days after it. Ignore reviews outside the week.

    Count only negative reviews, and never the theme "other". Return the 3 themes with the most such reviews,
    most first (a tie goes in alphabetical order of theme); fewer if fewer themes have any. count is the number of
    those reviews; example is the text of the earliest one (by date, then by its place in the list).
    """
    if not reviews:
        return []

    start_d = date.fromisoformat(week_start)
    end_d = start_d + timedelta(days=6)

    in_week: list[tuple[int, str, dict]] = []
    to_classify_idx: list[int] = []
    to_classify_texts: list[str] = []

    for idx, rev in enumerate(reviews):
        raw_date = (rev.get("date") or "").strip()
        try:
            d = date.fromisoformat(raw_date)
        except ValueError:
            continue
        if not (start_d <= d <= end_d):
            continue

        theme = (rev.get("theme") or "").strip()
        sentiment = (rev.get("sentiment") or "").strip()
        in_week.append((idx, raw_date, rev))
        if not (theme and sentiment):
            to_classify_idx.append(len(in_week) - 1)
            to_classify_texts.append(rev.get("text", ""))

    if to_classify_texts:
        preds = classify(to_classify_texts)
        resolved_labels: dict[int, tuple[str, str]] = {
            pos: (pred["theme"], pred["sentiment"])
            for pos, pred in zip(to_classify_idx, preds)
        }
    else:
        resolved_labels = {}

    grouped: dict[str, list[tuple[str, int, str]]] = defaultdict(list)
    for pos, (orig_idx, raw_date, rev) in enumerate(in_week):
        if pos in resolved_labels:
            theme, sentiment = resolved_labels[pos]
        else:
            theme = (rev.get("theme") or "").strip()
            sentiment = (rev.get("sentiment") or "").strip()

        if sentiment == "negative" and theme != "other" and theme in THEMES:
            grouped[theme].append((raw_date, orig_idx, rev.get("text", "")))

    ranked = sorted(
        grouped.items(),
        key=lambda item: (-len(item[1]), item[0]),
    )[:3]

    report: list[dict] = []
    for theme, entries in ranked:
        entries.sort(key=lambda e: (e[0], e[1]))
        report.append({
            "theme": theme,
            "count": len(entries),
            "example": entries[0][2],
        })
    return report
