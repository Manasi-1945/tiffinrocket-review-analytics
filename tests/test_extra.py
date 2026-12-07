"""Comprehensive unit and edge-case tests for TiffinRocket Review Intelligence."""
from __future__ import annotations

import json

from reviews import SENTIMENTS, THEMES, classify, weekly_report
from reviews.classifier import classify_detailed
from reviews.hybrid import HybridReviewClassifier, PurePythonNBModel
from reviews.report import main as cli_main
from reviews.severity import score_severity
from reviews.text_utils import mask_pii, safe_str


def test_hinglish_and_typo_variants():
    samples = [
        "khana bilkul thandaa tha",
        "bohot mehnga hai yaar",
        "galt order aaya bag mein",
        "rider ne badtamizi ki",
        "delievry kitna late aaya",
    ]
    preds = classify(samples)
    assert [p["theme"] for p in preds] == [
        "cold_food",
        "price",
        "wrong_item",
        "rude_staff",
        "late_delivery",
    ]
    assert all(p["sentiment"] == "negative" for p in preds)


def test_devanagari_hindi_and_marathi():
    samples = [
        "खाना बिल्कुल ठंडा था",
        "ऑर्डर बहुत देर से आया",
        "ऐप क्रैश हो गया",
        "खाना बहुत अच्छा और स्वादिष्ट था",
    ]
    preds = classify(samples)
    assert [p["theme"] for p in preds] == ["cold_food", "late_delivery", "app_issue", "other"]
    assert preds[0]["sentiment"] == "negative"
    assert preds[3]["sentiment"] == "positive"


def test_emoji_only_and_emoji_cues():
    preds = classify(["🥶🥶", "😋❤️", "😡👎", "🐢⏰"])
    assert preds[0]["theme"] == "cold_food" and preds[0]["sentiment"] == "negative"
    assert preds[1]["theme"] == "other" and preds[1]["sentiment"] == "positive"
    assert preds[2]["sentiment"] == "negative"
    assert preds[3]["theme"] == "late_delivery"


def test_negation_and_contrast_handling():
    preds = classify([
        "not late, food was hot and rider was very polite",
        "not bad",
        "food was tasty but biryani was ice cold",
        "came 10 min late, not a big deal",
    ])
    assert preds[0] == {"theme": "other", "sentiment": "positive"}
    assert preds[1] == {"theme": "other", "sentiment": "neutral"}
    assert preds[2] == {"theme": "cold_food", "sentiment": "negative"}
    assert preds[3]["theme"] == "late_delivery"
    assert preds[3]["sentiment"] in ("neutral", "negative")


def test_sarcasm_routes_to_negative():
    preds = classify([
        "great, only 90 minutes late 👏",
        "thanks for the free fridge service, pizza was chilled",
        "lovely rider, shouted at me for asking where he was",
        "love how the app crashes every time i pay 🙄",
    ])
    assert [p["theme"] for p in preds] == ["late_delivery", "cold_food", "rude_staff", "app_issue"]
    assert all(p["sentiment"] == "negative" for p in preds)


def test_multi_problem_primary_and_secondary():
    detailed = classify_detailed(["app crashed during payment and also food was cold"])
    assert detailed[0]["theme"] == "app_issue"
    assert detailed[0]["secondary_theme"] == "cold_food"


def test_bad_inputs_never_crash():
    bad_inputs = ["", "   ", None, "!@#$%^&*()", "x" * 10000]  # type: ignore[list-item]
    preds = classify(bad_inputs)
    assert len(preds) == len(bad_inputs)
    for p in preds:
        assert p["theme"] in THEMES
        assert p["sentiment"] in SENTIMENTS
    assert safe_str(None) == ""


def test_privacy_pii_masking():
    raw = "Call +91 9876543210 or user.name@example.com about #ORD998877, never ordering again"
    masked = mask_pii(raw)
    assert "9876543210" not in masked
    assert "user.name@example.com" not in masked
    assert "ORD998877" not in masked
    assert "never ordering again" in masked
    assert "[PHONE]" in masked and "[EMAIL]" in masked and "[ORDER_ID]" in masked


def test_pure_python_nb_fallback():
    nb = PurePythonNBModel(THEMES).fit(
        ["food was cold", "late delivery", "app crashed"],
        ["cold_food", "late_delivery", "app_issue"],
    )
    probs = nb.predict_proba(["food was cold"])
    assert max(probs[0], key=probs[0].get) == "cold_food"

    clf = HybridReviewClassifier(prefer_sklearn=False).fit(
        ["biryani was ice cold", "waited 90 mins", "loved the pizza 😋"],
        ["cold_food", "late_delivery", "other"],
        ["negative", "negative", "positive"],
    )
    preds = clf.predict(["food was cold", "loved the pizza 😋"])
    assert preds[0]["theme"] == "cold_food"
    assert preds[1]["sentiment"] == "positive"


def test_confidence_severity_and_explainability():
    detailed = classify_detailed([
        "double payment taken and food poisoning!! worst experience never ordering again",
        "ok",
    ])
    assert detailed[0]["severity"] >= 4
    assert detailed[0]["severity_level"] in ("high", "critical")
    assert "summary" in detailed[0]["explanation"]
    assert 0.0 <= detailed[1]["confidence"] <= 1.0
    assert isinstance(detailed[1]["needs_human_review"], bool)
    assert score_severity("loved it", "other", "positive")["severity"] == 1


def test_weekly_report_ties_and_earliest_example():
    reviews = [
        {"date": "2026-10-07", "text": "price 2", "theme": "price", "sentiment": "negative"},
        {"date": "2026-10-05", "text": "price earliest", "theme": "price", "sentiment": "negative"},
        {"date": "2026-10-05", "text": "cold first in list", "theme": "cold_food", "sentiment": "negative"},
        {"date": "2026-10-05", "text": "cold second in list", "theme": "cold_food", "sentiment": "negative"},
        {"date": "2026-10-06", "text": "rude", "theme": "rude_staff", "sentiment": "negative"},
        {"date": "2026-10-06", "text": "good food", "theme": "other", "sentiment": "positive"},
    ]
    rep = weekly_report(reviews, "2026-10-05")
    # cold_food (2) and price (2) tie -> alphabetical: cold_food before price
    assert rep == [
        {"theme": "cold_food", "count": 2, "example": "cold first in list"},
        {"theme": "price", "count": 2, "example": "price earliest"},
        {"theme": "rude_staff", "count": 1, "example": "rude"},
    ]
    assert weekly_report(reviews, "2026-11-01") == []


def test_cli_report_and_classify(capsys):
    rc = cli_main(["report", "--week", "1", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert "top_3" in out and "theme_trends" in out

    rc2 = cli_main(["classify", "khana bilkul thanda tha 🥶"])
    assert rc2 == 0
    out2 = json.loads(capsys.readouterr().out)
    assert out2["theme"] == "cold_food" and out2["sentiment"] == "negative"
