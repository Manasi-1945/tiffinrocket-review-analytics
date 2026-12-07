"""Sample tests: they fail until you write reviews/classifier.py. Add your own tests next to these: we read them.

Run `python data/generate.py --me <your email>` first: some tests use your data.
"""
from reviews import SENTIMENTS, THEMES, classify, load_reviews, weekly_report


def test_classify_gives_one_label_pair_per_text():
    got = classify(["food was cold", "Loved the biryani 😋", "app crashed during payment"])
    assert len(got) == 3
    assert all(g["theme"] in THEMES and g["sentiment"] in SENTIMENTS for g in got)
    assert classify([]) == []


def test_classify_obvious_reviews():
    got = classify(["the biryani was ice cold", "rider shouted at me", "app crashed during payment"])
    assert [g["theme"] for g in got] == ["cold_food", "rude_staff", "app_issue"]
    assert {g["sentiment"] for g in got} == {"negative"}


def r(day, theme, sentiment, text):
    return {"date": f"2026-10-{day:02d}", "text": text, "theme": theme, "sentiment": sentiment}


def test_weekly_report_counts_only_negative_problems_in_the_week():
    reviews = [r(4, "price", "negative", "last week"),
               r(6, "late_delivery", "negative", "late 2"), r(5, "late_delivery", "negative", "late 1"),
               r(7, "cold_food", "negative", "cold"), r(7, "app_issue", "positive", "nice app"),
               r(8, "other", "negative", "bad taste"), r(8, "other", "negative", "too spicy")]
    assert weekly_report(reviews, "2026-10-05") == [
        {"theme": "late_delivery", "count": 2, "example": "late 1"},
        {"theme": "cold_food", "count": 1, "example": "cold"},
    ]


def test_weekly_report_on_your_data():
    rows = load_reviews()
    report = weekly_report([{"date": x["date"], "text": x["text"]} for x in rows], rows[0]["date"])
    assert 1 <= len(report) <= 3
    assert all(x["theme"] in THEMES and x["theme"] != "other" for x in report)
    assert [x["count"] for x in report] == sorted((x["count"] for x in report), reverse=True)
