"""Clean, structured operations dashboard for TiffinRocket Customer Review Tagging.

Run with:
    python -m streamlit run app.py
"""
from __future__ import annotations

import csv
import io
import json
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

try:
    import streamlit as st  # type: ignore
except ImportError as exc:  # pragma: no cover
    raise SystemExit("Streamlit is not installed. Run `pip install streamlit` to launch app.py.") from exc

try:
    import altair as alt  # type: ignore
    import pandas as pd  # type: ignore
    _HAS_CHARTS = True
except ImportError:  # pragma: no cover
    alt = None
    pd = None
    _HAS_CHARTS = False

from reviews.classifier import SENTIMENTS, THEMES, classify_detailed, load_reviews
from reviews.lang import detect_script
from reviews.report import ACTION_RECOMMENDATIONS, PROBLEMS, get_week_starts
from reviews.rules import predict_rule
from reviews.text_utils import mask_pii

ROOT = Path(__file__).resolve().parent
BENCHMARK_JSON = ROOT / "reports" / "benchmark_results.json"

THEME_NAMES = {
    "late_delivery": "Late Delivery",
    "cold_food": "Cold Food",
    "wrong_item": "Wrong / Missing Item",
    "rude_staff": "Rude Staff",
    "price": "Price & Fees",
    "app_issue": "App & Payment",
    "other": "Other",
}

# Restrained, cohesive palette for charts (slate / muted blue / muted amber / muted red)
THEME_PALETTE = [
    "#1e3a5f",
    "#3b6ea5",
    "#5b8fb9",
    "#7c6f9c",
    "#b45309",
    "#9f1239",
]

SAMPLE_INPUTS = {
    "Sarcasm": "great, only 90 minutes late 👏",
    "Hinglish": "khana bilkul thanda tha 🥶 aur rider ne badtameezi ki",
    "Hindi (Devanagari)": "ऐप क्रैश हो गया और पेमेंट कट गया",
    "Two issues": "app crashed during payment and also food was cold",
    "Negation": "not late at all, hot food and rider was very polite",
}


def _apply_clean_theme() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2.5rem;
            max-width: 1140px;
        }
        .tr-topbar {
            background-color: #13294b;
            color: #f8fafc;
            padding: 1.1rem 1.4rem;
            border-radius: 10px;
            border-bottom: 3px solid #2b6cb0;
            margin-bottom: 1.15rem;
        }
        .tr-topbar h1 {
            color: #ffffff;
            margin: 0;
            font-size: 1.6rem;
            font-weight: 600;
            letter-spacing: -0.015em;
        }
        .tr-topbar p {
            color: #cbd5e1;
            margin: 0.25rem 0 0 0;
            font-size: 0.92rem;
        }
        h2, h3, .stSubheader {
            color: #13294b !important;
            letter-spacing: -0.01em;
            font-weight: 600 !important;
        }
        div[data-testid="stMetric"] {
            background-color: #ffffff;
            border: 1px solid #cbd5e1;
            border-top: 3px solid #1e3a5f;
            border-radius: 8px;
            padding: 0.75rem 0.95rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        div[data-testid="stMetricLabel"] {
            color: #475569;
            font-weight: 500;
        }
        div[data-testid="stMetricValue"] {
            color: #0f172a;
            font-size: 1.55rem;
        }
        div[data-testid="stDataFrame"], div[data-testid="stTable"] {
            background-color: #ffffff;
            border-radius: 8px;
        }
        button[data-baseweb="tab"] {
            font-weight: 500;
            color: #334155;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            color: #13294b;
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner="Loading and scoring reviews...")
def _load_data() -> tuple[list[dict], list[str]]:
    rows = load_reviews()
    week_starts = get_week_starts(rows)
    texts = [r.get("text", "") for r in rows]
    preds = classify_detailed(texts, include_explain=False)

    week_windows = [
        (date.fromisoformat(ws), date.fromisoformat(ws) + timedelta(days=6), f"Week {i+1} ({ws})")
        for i, ws in enumerate(week_starts)
    ]

    records: list[dict] = []
    for row, det in zip(rows, preds):
        has_label = bool((row.get("theme") or "").strip() and (row.get("sentiment") or "").strip())
        theme = row["theme"] if has_label else det["theme"]
        sentiment = row["sentiment"] if has_label else det["sentiment"]
        raw_text = row.get("text", "")
        rp = predict_rule(raw_text)

        week_label = "Other"
        try:
            d = date.fromisoformat((row.get("date") or "").strip())
            for s_d, e_d, lbl in week_windows:
                if s_d <= d <= e_d:
                    week_label = lbl
                    break
        except ValueError:
            pass

        cues = [c.split(":", 2)[2] for c in rp.matched_cues if c.startswith("kw:")][:3]
        reason = ", ".join(cues) if cues else det["source"]
        if rp.is_sarcastic:
            reason = f"sarcasm; {reason}" if cues else "sarcasm"

        records.append({
            "review_id": row.get("review_id", ""),
            "date": row.get("date", ""),
            "week": week_label,
            "text": raw_text,
            "masked_text": mask_pii(raw_text),
            "theme": theme,
            "sentiment": sentiment,
            "source": "Labelled (600)" if has_label else "Predicted (980)",
            "confidence": float(det["confidence"]),
            "severity": int(det["severity"]),
            "script": rp.script or detect_script(raw_text),
            "reason": reason,
        })
    return records, week_starts


def _to_csv_bytes(rows: list[dict]) -> bytes:
    if not rows:
        return b""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def _render_weekly_overview(
    all_rows: list[dict],
    filtered: list[dict],
    week_starts: list[str],
    selected_week: str,
    conf_cutoff: float,
    mask_personal: bool,
) -> None:
    total = len(filtered)
    neg_issues = [r for r in filtered if r["sentiment"] == "negative" and r["theme"] in PROBLEMS]
    flagged = [r for r in filtered if r["confidence"] < conf_cutoff]

    grouped: dict[str, list[dict]] = {t: [] for t in PROBLEMS}
    for r in neg_issues:
        grouped[r["theme"]].append(r)
    ranked = sorted(((t, lst) for t, lst in grouped.items() if lst), key=lambda kv: (-len(kv[1]), kv[0]))
    top_theme = ranked[0][0] if ranked else None

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Reviews", f"{total:,}")
    c2.metric("Negative Complaints", f"{len(neg_issues):,}")
    c3.metric("Top Issue", THEME_NAMES.get(top_theme, "None") if top_theme else "None")
    c4.metric("Needs Human Review", f"{len(flagged):,}", f"{(100*len(flagged)/total):.1f}%" if total else "0%")

    if top_theme:
        st.caption(f"Recommended action for {THEME_NAMES[top_theme]}: {ACTION_RECOMMENDATIONS[top_theme]}")

    st.divider()

    week_labels = [f"Week {i+1} ({ws})" for i, ws in enumerate(week_starts)]
    prev_counts: Counter = Counter()
    if selected_week in week_labels and week_labels.index(selected_week) > 0:
        prev_lbl = week_labels[week_labels.index(selected_week) - 1]
        for r in all_rows:
            if r["week"] == prev_lbl and r["sentiment"] == "negative" and r["theme"] in PROBLEMS:
                prev_counts[r["theme"]] += 1

    col_left, col_right = st.columns([1.15, 1.0])

    with col_left:
        st.subheader("Top 3 Problems")
        if not ranked:
            st.info("No negative complaints match the current filters.")
        else:
            top_table = []
            for idx, (t, items) in enumerate(ranked[:3], 1):
                earliest = sorted(items, key=lambda x: (x["date"], x["review_id"]))[0]
                ex = earliest["masked_text"] if mask_personal else earliest["text"]
                delta_str = "-"
                if prev_counts:
                    diff = len(items) - prev_counts[t]
                    delta_str = f"{diff:+d} vs prev"
                top_table.append({
                    "Rank": idx,
                    "Theme": THEME_NAMES.get(t, t),
                    "Count": len(items),
                    "WoW": delta_str,
                    "Earliest Example": ex,
                })
            st.dataframe(top_table, width="stretch", hide_index=True)

        st.subheader("Urgent Reviews (Severity 4–5)")
        urgent = sorted(
            [r for r in filtered if r["sentiment"] == "negative" and r["severity"] >= 4],
            key=lambda r: (-r["severity"], r["date"]),
        )[:5]
        if not urgent:
            st.caption("No Severity 4–5 reviews in the selected filter.")
        else:
            urgent_table = [
                {
                    "Date": u["date"],
                    "Theme": THEME_NAMES.get(u["theme"], u["theme"]),
                    "Severity": u["severity"],
                    "Review": u["masked_text"] if mask_personal else u["text"],
                }
                for u in urgent
            ]
            st.dataframe(urgent_table, width="stretch", hide_index=True)

    with col_right:
        st.subheader("Complaint Trend Across Weeks")
        trend_rows = []
        for lbl in week_labels:
            w_neg = [r for r in all_rows if r["week"] == lbl and r["sentiment"] == "negative" and r["theme"] in PROBLEMS]
            cnt = Counter(r["theme"] for r in w_neg)
            for t in PROBLEMS:
                trend_rows.append({"Week": lbl.split(" ")[0] + " " + lbl.split(" ")[1], "Theme": THEME_NAMES[t], "Complaints": cnt[t]})

        if _HAS_CHARTS and trend_rows:
            df_t = pd.DataFrame(trend_rows)
            line = (
                alt.Chart(df_t)
                .mark_line(point=True, strokeWidth=2)
                .encode(
                    x=alt.X("Week:N", title=None),
                    y=alt.Y("Complaints:Q", title="Negative reviews"),
                    color=alt.Color(
                        "Theme:N",
                        scale=alt.Scale(range=THEME_PALETTE),
                        legend=alt.Legend(orient="bottom", columns=3, title=None),
                    ),
                    tooltip=["Week", "Theme", "Complaints"],
                )
                .properties(height=270)
            )
            st.altair_chart(line, width="stretch")

        st.subheader("Sentiment Distribution")
        sent_cnt = Counter(r["sentiment"] for r in filtered)
        sent_rows = [{"Sentiment": s.title(), "Count": sent_cnt[s]} for s in SENTIMENTS]
        if _HAS_CHARTS and filtered:
            df_s = pd.DataFrame(sent_rows)
            bar = (
                alt.Chart(df_s)
                .mark_bar(size=24)
                .encode(
                    y=alt.Y("Sentiment:N", sort=["Negative", "Positive", "Neutral"], title=None),
                    x=alt.X("Count:Q", title="Reviews"),
                    color=alt.Color(
                        "Sentiment:N",
                        scale=alt.Scale(
                            domain=["Negative", "Neutral", "Positive"],
                            range=["#b91c1c", "#64748b", "#15803d"],
                        ),
                        legend=None,
                    ),
                    tooltip=["Sentiment", "Count"],
                )
                .properties(height=150)
            )
            st.altair_chart(bar, width="stretch")


def _render_classify_tab(conf_cutoff: float) -> None:
    st.subheader("Test a Review")
    if "sample_text" not in st.session_state:
        st.session_state["sample_text"] = SAMPLE_INPUTS["Sarcasm"]

    cols = st.columns(len(SAMPLE_INPUTS))
    for i, (name, text) in enumerate(SAMPLE_INPUTS.items()):
        if cols[i].button(name, width="stretch", key=f"ex_{i}"):
            st.session_state["sample_text"] = text

    text_val = st.text_area("Customer review text", key="sample_text", height=95)
    multi = st.checkbox("Classify each line as a separate review", value=False)

    if not text_val.strip():
        st.info("Enter a review above to classify it.")
        return

    if multi:
        lines = [ln.strip() for ln in text_val.splitlines() if ln.strip()]
        preds = classify_detailed(lines, include_explain=True)
        out = [
            {
                "Review": mask_pii(t),
                "Theme": THEME_NAMES.get(p["theme"], p["theme"]),
                "Secondary": THEME_NAMES.get(p["secondary_theme"], "-") if p["secondary_theme"] else "-",
                "Sentiment": p["sentiment"],
                "Confidence": p["confidence"],
                "Needs Review": p["confidence"] < conf_cutoff,
                "Severity": p["severity"],
                "Reason": p["explanation"]["summary"],
            }
            for t, p in zip(lines, preds)
        ]
        st.dataframe(out, width="stretch", hide_index=True)
        return

    res = classify_detailed([text_val], include_explain=True)[0]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Theme", THEME_NAMES.get(res["theme"], res["theme"]))
    m2.metric("Sentiment", res["sentiment"].title())
    m3.metric("Confidence", f"{res['confidence']:.2f}", "Review" if res["confidence"] < conf_cutoff else "Auto")
    m4.metric("Severity", f"{res['severity']} / 5")

    st.divider()
    d_left, d_right = st.columns(2)
    with d_left:
        st.markdown("**Classification Details**")
        st.table([
            {"Field": "Secondary theme", "Value": THEME_NAMES.get(res["secondary_theme"], "None") if res["secondary_theme"] else "None"},
            {"Field": "Script detected", "Value": res["explanation"]["script"]},
            {"Field": "Sarcasm detected", "Value": "Yes" if res["explanation"]["sarcasm"] else "No"},
            {"Field": "Needs human review", "Value": "Yes" if res["confidence"] < conf_cutoff else "No"},
        ])
    with d_right:
        st.markdown("**Model & Guardrail Signals**")
        st.table([
            {"Field": "Explanation", "Value": res["explanation"]["summary"]},
            {"Field": "Emojis", "Value": " ".join(res["explanation"]["emojis"]) or "None"},
            {"Field": "PII-masked text", "Value": mask_pii(text_val)},
            {"Field": "Decision path", "Value": res["source"]},
        ])


def _render_explorer_tab(filtered: list[dict], conf_cutoff: float, mask_personal: bool) -> None:
    st.subheader("Review Explorer")
    c1, c2 = st.columns([2, 1])
    search = c1.text_input("Search text or keyword", "")
    view_mode = c2.selectbox(
        "Filter queue",
        ["All matching", "Low confidence (needs review)", "Urgent (Severity 4–5)", "Sarcasm"],
    )

    rows_out = filtered
    if search.strip():
        q = search.strip().lower()
        rows_out = [r for r in rows_out if q in r["text"].lower() or q in r["reason"].lower()]
    if view_mode == "Low confidence (needs review)":
        rows_out = [r for r in rows_out if r["confidence"] < conf_cutoff]
    elif view_mode == "Urgent (Severity 4–5)":
        rows_out = [r for r in rows_out if r["severity"] >= 4 and r["sentiment"] == "negative"]
    elif view_mode == "Sarcasm":
        rows_out = [r for r in rows_out if "sarcasm" in r["reason"]]

    st.caption(f"{len(rows_out):,} reviews")
    table_rows = [
        {
            "ID": r["review_id"],
            "Date": r["date"],
            "Review": r["masked_text"] if mask_personal else r["text"],
            "Theme": r["theme"],
            "Sentiment": r["sentiment"],
            "Confidence": r["confidence"],
            "Severity": r["severity"],
            "Script": r["script"],
            "Source": r["source"],
        }
        for r in rows_out
    ]
    st.dataframe(table_rows, width="stretch", height=440, hide_index=True)

    if table_rows:
        st.download_button(
            "Export CSV",
            data=_to_csv_bytes(table_rows),
            file_name="tiffinrocket_reviews_export.csv",
            mime="text/csv",
        )


def _render_benchmarks_tab() -> None:
    st.subheader("Evaluation Summary")
    if not BENCHMARK_JSON.exists():
        st.info("Run `python tools/evaluate.py` to generate `reports/benchmark_results.json`.")
        return

    data = json.loads(BENCHMARK_JSON.read_text(encoding="utf-8"))
    rows = []
    for r in data.get("cv_comparison", []):
        rows.append({
            "Method": r["name"],
            "Theme Acc (5-fold CV)": f"{r['theme_mean']:.3f} ± {r['theme_std']:.3f}",
            "Sentiment Acc (5-fold CV)": f"{r['sent_mean']:.3f} ± {r['sent_std']:.3f}",
            "Sec / 1k": round(r["sec_per_1k"], 2),
            "Rs / 1k": f"{r['rs_per_1k']:.2f}",
        })
    if data.get("cleaned_cv"):
        r = data["cleaned_cv"]
        rows.append({
            "Method": r["name"],
            "Theme Acc (5-fold CV)": f"{r['theme_mean']:.3f} ± {r['theme_std']:.3f}",
            "Sentiment Acc (5-fold CV)": f"{r['sent_mean']:.3f} ± {r['sent_std']:.3f}",
            "Sec / 1k": round(r["sec_per_1k"], 2),
            "Rs / 1k": f"{r['rs_per_1k']:.2f}",
        })
    st.dataframe(rows, width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Confidence vs. Coverage**")
        st.dataframe(
            [
                {
                    "Cutoff": f">= {c['threshold']:.2f}",
                    "Coverage": f"{c['coverage']*100:.1f}%",
                    "Theme Acc": c["theme_acc"],
                    "Sentiment Acc": c["sentiment_acc"],
                }
                for c in data.get("confidence_coverage", [])
            ],
            width="stretch",
            hide_index=True,
        )
    with c2:
        st.markdown("**Accuracy by Slice**")
        st.dataframe(
            [
                {
                    "Slice": k,
                    "Count": v["count"],
                    "Theme Acc": v["theme_acc"],
                    "Sentiment Acc": v["sentiment_acc"],
                }
                for k, v in data.get("slice_metrics", {}).items()
            ],
            width="stretch",
            hide_index=True,
        )


def main() -> None:
    st.set_page_config(page_title="TiffinRocket Review Analytics", layout="wide")
    _apply_clean_theme()

    st.markdown(
        """
        <div class="tr-topbar">
            <h1>TiffinRocket Review Analytics</h1>
            <p>Customer complaint tagging, sentiment analysis, and weekly operations reporting</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    all_rows, week_starts = _load_data()
    week_options = ["All Weeks"] + [f"Week {i+1} ({ws})" for i, ws in enumerate(week_starts)]

    with st.sidebar:
        st.header("Filters")
        selected_week = st.selectbox("Week", week_options, index=len(week_options) - 1)
        selected_themes = st.multiselect(
            "Themes",
            options=list(THEMES),
            default=list(THEMES),
            format_func=lambda t: THEME_NAMES.get(t, t),
        )
        selected_sents = st.multiselect(
            "Sentiments",
            options=list(SENTIMENTS),
            default=list(SENTIMENTS),
            format_func=lambda s: s.title(),
        )
        conf_cutoff = st.slider("Review confidence threshold", 0.30, 0.85, 0.55, 0.05)
        mask_personal = st.checkbox("Mask PII (phone, email, order ID)", value=True)

    filtered = [
        r for r in all_rows
        if (selected_week == "All Weeks" or r["week"] == selected_week)
        and r["theme"] in selected_themes
        and r["sentiment"] in selected_sents
    ]

    t1, t2, t3, t4 = st.tabs(["Weekly Report", "Classify Review", "Review Explorer", "Benchmarks"])
    with t1:
        _render_weekly_overview(all_rows, filtered, week_starts, selected_week, conf_cutoff, mask_personal)
    with t2:
        _render_classify_tab(conf_cutoff)
    with t3:
        _render_explorer_tab(filtered, conf_cutoff, mask_personal)
    with t4:
        _render_benchmarks_tab()


if __name__ == "__main__":
    main()
