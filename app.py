"""Optional Streamlit interactive dashboard for TiffinRocket Review Intelligence.

Run with:
    streamlit run app.py
"""
from __future__ import annotations

try:
    import streamlit as st  # type: ignore
except ImportError as exc:  # pragma: no cover
    raise SystemExit("Streamlit is not installed. Run `pip install streamlit` to launch app.py.") from exc

from reviews.classifier import classify_detailed, load_reviews
from reviews.report import build_weekly_trend_report, get_week_starts


def main() -> None:
    st.set_page_config(page_title="TiffinRocket Review Intelligence", page_icon="🍽️", layout="wide")
    st.title("TiffinRocket Customer Review Intelligence")
    st.caption("Multilingual (English, Hinglish, Devanagari) + Emoji + Sarcasm Hybrid Classifier & Weekly Ops Dashboard")

    rows = load_reviews()
    week_starts = get_week_starts(rows)

    col_left, col_right = st.columns([2, 1])
    with col_left:
        selected_week = st.selectbox("Select Week", week_starts, index=len(week_starts) - 1 if week_starts else 0)
    idx = week_starts.index(selected_week) if selected_week in week_starts else 0
    prev_week = week_starts[idx - 1] if idx > 0 else None
    rep = build_weekly_trend_report(rows, selected_week, prev_week_start=prev_week)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Reviews in Week", rep["total_reviews"])
    m2.metric("Negative Problems", rep["negative_problem_reviews"])
    m3.metric("Top Problem", rep["top_3"][0]["theme"] if rep["top_3"] else "none")
    m4.metric("Human Review Queue", f"{rep['needs_human_review_count']} ({rep['needs_human_review_pct']}%)")

    st.info(f"**Recommended First Ops Action:** {rep['ops_recommendation']}")

    st.subheader("Top 3 Customer Problems This Week")
    for rank, item in enumerate(rep["top_3"], 1):
        st.markdown(f"**{rank}. `{item['theme']}`** — **{item['count']}** negative reviews  \n> *Example:* {item['example']}")

    st.subheader("All Problem Themes (Week-over-Week)")
    st.dataframe(rep["theme_trends"], use_container_width=True)

    if rep["urgent_reviews"]:
        st.subheader("Urgent Escalations (Severity >= 4)")
        st.dataframe(
            [
                {
                    "Date": u["date"],
                    "Theme": u["theme"],
                    "Severity": u["severity"],
                    "Review (PII Masked)": u["masked_text"],
                    "Triggers": ", ".join(u["severity_reasons"]),
                }
                for u in rep["urgent_reviews"]
            ],
            use_container_width=True,
        )

    st.divider()
    st.subheader("Live Review Inspector (Try Hinglish, Devanagari, Emojis, or Sarcasm)")
    sample_text = st.text_area(
        "Enter a customer review:",
        value="great, only 90 minutes late 👏. also food was thanda 🥶",
        height=90,
    )
    if st.button("Analyze Review"):
        pred = classify_detailed([sample_text])[0]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Primary Theme", pred["theme"])
        c2.metric("Sentiment", pred["sentiment"])
        c3.metric("Confidence", f"{pred['confidence']:.2f}")
        c4.metric("Severity (1-5)", f"{pred['severity']} ({pred['severity_level']})")
        if pred["secondary_theme"]:
            st.write(f"**Secondary Theme:** `{pred['secondary_theme']}`")
        st.write(f"**Needs Human Review:** `{pred['needs_human_review']}` | **Explanation:** {pred['explanation']['summary']}")
        st.json(pred)


if __name__ == "__main__":
    main()
