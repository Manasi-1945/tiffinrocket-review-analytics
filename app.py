"""Modern, interactive Streamlit dashboard for TiffinRocket Review Intelligence.

Run with:
    python -m streamlit run app.py
"""
from __future__ import annotations

import csv
import html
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

THEME_LABELS = {
    "late_delivery": "Late Delivery",
    "cold_food": "Cold Food",
    "wrong_item": "Wrong / Missing Item",
    "rude_staff": "Rude Staff",
    "price": "Pricing & Fees",
    "app_issue": "App & Payments",
    "other": "Other / General",
}

SENTIMENT_COLORS = {
    "negative": "#ef4444",
    "neutral": "#64748b",
    "positive": "#10b981",
}

PRESET_REVIEWS = {
    "Sarcasm (Late + Emoji)": "great, only 90 minutes late 👏",
    "Hinglish + Emoji": "khana bilkul thanda tha 🥶 aur rider ne badtameezi ki",
    "Devanagari Hindi": "ऐप क्रैश हो गया और पेमेंट कट गया",
    "Two Problems": "app crashed during payment and also food was cold",
    "Negation + Praise": "not late at all, hot food and rider was very polite 😋",
    "Critical Escalation + PII": "double payment taken on #ORD98765!! call 9876543210, never ordering again!",
}


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1220px;
        }
        .tr-hero {
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #334155 100%);
            border: 1px solid rgba(255, 90, 54, 0.35);
            border-radius: 16px;
            padding: 1.35rem 1.6rem;
            margin-bottom: 1.25rem;
            color: #f8fafc;
        }
        .tr-hero-badge {
            display: inline-block;
            background: rgba(255, 90, 54, 0.18);
            color: #ff8566;
            border: 1px solid rgba(255, 90, 54, 0.45);
            border-radius: 999px;
            padding: 0.18rem 0.7rem;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.02em;
            margin-bottom: 0.45rem;
        }
        .tr-hero h1 {
            margin: 0;
            font-size: 1.75rem;
            font-weight: 700;
            color: #ffffff;
        }
        .tr-hero p {
            margin: 0.35rem 0 0 0;
            color: #cbd5e1;
            font-size: 0.95rem;
        }
        .tr-card {
            background: rgba(148, 163, 184, 0.08);
            border: 1px solid rgba(148, 163, 184, 0.24);
            border-radius: 14px;
            padding: 1rem 1.15rem;
            height: 100%;
        }
        .tr-rank-pill {
            display: inline-block;
            padding: 0.15rem 0.55rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 700;
            background: rgba(255, 90, 54, 0.15);
            color: #ff6b4a;
            border: 1px solid rgba(255, 90, 54, 0.35);
        }
        .tr-delta-up {
            color: #ef4444;
            font-weight: 600;
            font-size: 0.84rem;
        }
        .tr-delta-down {
            color: #10b981;
            font-weight: 600;
            font-size: 0.84rem;
        }
        .tr-delta-flat {
            color: #94a3b8;
            font-weight: 600;
            font-size: 0.84rem;
        }
        .tr-quote {
            margin-top: 0.55rem;
            padding: 0.55rem 0.75rem;
            border-left: 3px solid #ff5a36;
            background: rgba(148, 163, 184, 0.08);
            border-radius: 0 8px 8px 0;
            font-size: 0.88rem;
            font-style: italic;
        }
        .tr-pill {
            display: inline-block;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            margin-right: 0.35rem;
        }
        .tr-sev-5, .tr-sev-4 {
            background: rgba(239, 68, 68, 0.16);
            color: #ef4444;
            border: 1px solid rgba(239, 68, 68, 0.4);
        }
        .tr-sev-3 {
            background: rgba(245, 158, 11, 0.16);
            color: #f59e0b;
            border: 1px solid rgba(245, 158, 11, 0.4);
        }
        .tr-sev-2, .tr-sev-1 {
            background: rgba(16, 185, 129, 0.14);
            color: #10b981;
            border: 1px solid rgba(16, 185, 129, 0.35);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner="Scoring customer reviews with Hybrid NLP engine...")
def _load_enriched_dataset() -> tuple[list[dict], list[str]]:
    """Load reviews.csv and enrich every row once with model confidence, severity, and cues."""
    rows = load_reviews()
    week_starts = get_week_starts(rows)
    texts = [r.get("text", "") for r in rows]
    preds = classify_detailed(texts, include_explain=False)

    week_dates = [(date.fromisoformat(ws), date.fromisoformat(ws) + timedelta(days=6), f"W{i+1} ({ws})")
                  for i, ws in enumerate(week_starts)]

    enriched: list[dict] = []
    for row, det in zip(rows, preds):
        has_gold = bool((row.get("theme") or "").strip() and (row.get("sentiment") or "").strip())
        theme = row["theme"] if has_gold else det["theme"]
        sentiment = row["sentiment"] if has_gold else det["sentiment"]
        raw_t = row.get("text", "")
        rp = predict_rule(raw_t)

        week_label = "Other"
        try:
            d = date.fromisoformat((row.get("date") or "").strip())
            for s_d, e_d, lbl in week_dates:
                if s_d <= d <= e_d:
                    week_label = lbl
                    break
        except ValueError:
            pass

        cues = [c.split(":", 2)[2] for c in rp.matched_cues if c.startswith("kw:")][:3]
        why_parts = []
        if rp.is_sarcastic:
            why_parts.append("sarcasm")
        if cues:
            why_parts.append("keywords: " + ", ".join(cues))

        enriched.append({
            "review_id": row.get("review_id", ""),
            "date": row.get("date", ""),
            "week": week_label,
            "text": raw_t,
            "masked_text": mask_pii(raw_t),
            "theme": theme,
            "secondary_theme": det.get("secondary_theme"),
            "sentiment": sentiment,
            "label_source": "Intern (600)" if has_gold else "Model (980)",
            "confidence": float(det["confidence"]),
            "severity": int(det["severity"]),
            "severity_level": det["severity_level"],
            "severity_reasons": ", ".join(det["severity_reasons"]),
            "script": rp.script or detect_script(raw_t),
            "sarcasm": bool(rp.is_sarcastic),
            "explanation": "; ".join(why_parts) if why_parts else det["source"],
        })
    return enriched, week_starts


def _rows_to_csv_bytes(items: list[dict]) -> bytes:
    buf = io.StringIO()
    if not items:
        return b""
    fields = list(items[0].keys())
    writer = csv.DictWriter(buf, fieldnames=fields)
    writer.writeheader()
    writer.writerows(items)
    return buf.getvalue().encode("utf-8")


def _render_overview_tab(
    all_rows: list[dict],
    filtered_rows: list[dict],
    week_starts: list[str],
    selected_week: str,
    conf_threshold: float,
    use_pii_mask: bool,
) -> None:
    total = len(filtered_rows)
    neg_problems = [r for r in filtered_rows if r["sentiment"] == "negative" and r["theme"] in PROBLEMS]
    neg_count = len(neg_problems)
    flagged = [r for r in filtered_rows if r["confidence"] < conf_threshold]
    flagged_pct = (100.0 * len(flagged) / total) if total else 0.0
    neg_pct = (100.0 * neg_count / total) if total else 0.0

    # Top 3 problems in current filter
    grouped: dict[str, list[dict]] = {t: [] for t in PROBLEMS}
    for r in neg_problems:
        grouped[r["theme"]].append(r)
    ranked = sorted(
        ((t, lst) for t, lst in grouped.items() if lst),
        key=lambda kv: (-len(kv[1]), kv[0]),
    )
    top_theme = ranked[0][0] if ranked else "none"

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Reviews in View", f"{total:,}")
    k2.metric("Negative Problem Reviews", f"{neg_count:,}", f"{neg_pct:.1f}% of view")
    k3.metric("Top Issue", THEME_LABELS.get(top_theme, "None"), f"{len(ranked[0][1])} complaints" if ranked else "0")
    k4.metric("Human Review Queue", f"{len(flagged):,}", f"{flagged_pct:.1f}% (< {conf_threshold:.2f} conf)")

    rec = ACTION_RECOMMENDATIONS.get(top_theme, "No critical theme spikes in the current filter.")
    st.info(f"**Recommended First Ops Action:** {rec}")

    # Previous week counts for WoW comparison if a single week is chosen
    prev_counts: Counter = Counter()
    week_labels = [f"W{i+1} ({ws})" for i, ws in enumerate(week_starts)]
    if selected_week in week_labels and week_labels.index(selected_week) > 0:
        prev_lbl = week_labels[week_labels.index(selected_week) - 1]
        for r in all_rows:
            if r["week"] == prev_lbl and r["sentiment"] == "negative" and r["theme"] in PROBLEMS:
                prev_counts[r["theme"]] += 1

    st.subheader("Top 3 Customer Problems")
    if not ranked:
        st.warning("No negative problem reviews match your current sidebar filters.")
    else:
        cols = st.columns(min(3, len(ranked)))
        for idx, (theme, items) in enumerate(ranked[:3]):
            items_sorted = sorted(items, key=lambda x: (x["date"], x["review_id"]))
            ex_text = items_sorted[0]["masked_text"] if use_pii_mask else items_sorted[0]["text"]
            delta_html = ""
            if prev_counts:
                diff = len(items) - prev_counts[theme]
                if diff > 0:
                    delta_html = f'<span class="tr-delta-up">▲ +{diff} vs prev week</span>'
                elif diff < 0:
                    delta_html = f'<span class="tr-delta-down">▼ {diff} vs prev week</span>'
                else:
                    delta_html = '<span class="tr-delta-flat">● steady vs prev week</span>'

            with cols[idx]:
                st.markdown(
                    f"""
                    <div class="tr-card">
                        <span class="tr-rank-pill">#{idx + 1} PRIORITY</span>
                        <h3 style="margin: 0.45rem 0 0.15rem 0;">{html.escape(THEME_LABELS.get(theme, theme))}</h3>
                        <div style="font-size: 1.45rem; font-weight: 700;">{len(items)} <span style="font-size: 0.88rem; font-weight: 400; opacity: 0.75;">complaints</span></div>
                        <div style="margin-top: 0.2rem;">{delta_html}</div>
                        <div class="tr-quote">"{html.escape(ex_text)}"</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.write("")
    c_left, c_right = st.columns([1.35, 1.0])

    with c_left:
        st.subheader("Weekly Complaint Trajectory (All 4 Weeks)")
        trend_records = []
        for lbl in week_labels:
            w_rows = [r for r in all_rows if r["week"] == lbl and r["sentiment"] == "negative" and r["theme"] in PROBLEMS]
            cnt = Counter(r["theme"] for r in w_rows)
            for t in PROBLEMS:
                trend_records.append({"Week": lbl, "Theme": THEME_LABELS[t], "Complaints": cnt[t]})

        if _HAS_CHARTS and trend_records:
            df_trend = pd.DataFrame(trend_records)
            chart = (
                alt.Chart(df_trend)
                .mark_line(point=True, strokeWidth=3)
                .encode(
                    x=alt.X("Week:N", sort=week_labels, title=None),
                    y=alt.Y("Complaints:Q", title="Negative Reviews"),
                    color=alt.Color("Theme:N", legend=alt.Legend(orient="bottom", columns=3)),
                    tooltip=["Week", "Theme", "Complaints"],
                )
                .properties(height=320)
            )
            st.altair_chart(chart, width="stretch")
        elif trend_records:
            st.bar_chart({t: sum(x["Complaints"] for x in trend_records if x["Theme"] == THEME_LABELS[t]) for t in PROBLEMS})

    with c_right:
        st.subheader("Sentiment Split (Current View)")
        sent_cnt = Counter(r["sentiment"] for r in filtered_rows)
        sent_records = [{"Sentiment": s.title(), "Count": sent_cnt[s]} for s in SENTIMENTS]
        if _HAS_CHARTS and filtered_rows:
            df_sent = pd.DataFrame(sent_records)
            bar = (
                alt.Chart(df_sent)
                .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6)
                .encode(
                    y=alt.Y("Sentiment:N", sort=["Negative", "Positive", "Neutral"], title=None),
                    x=alt.X("Count:Q", title="Reviews"),
                    color=alt.Color(
                        "Sentiment:N",
                        scale=alt.Scale(
                            domain=["Negative", "Neutral", "Positive"],
                            range=["#ef4444", "#64748b", "#10b981"],
                        ),
                        legend=None,
                    ),
                    tooltip=["Sentiment", "Count"],
                )
                .properties(height=165)
            )
            st.altair_chart(bar, width="stretch")

        st.subheader("Top Urgent Escalations (Severity >= 4)")
        urgent = sorted(
            [r for r in filtered_rows if r["sentiment"] == "negative" and r["severity"] >= 4],
            key=lambda r: (-r["severity"], r["date"]),
        )[:3]
        if not urgent:
            st.caption("No Severity 4–5 escalations in the selected view.")
        for u in urgent:
            txt = u["masked_text"] if use_pii_mask else u["text"]
            st.markdown(
                f'<div class="tr-card" style="margin-bottom:0.5rem; padding:0.7rem 0.9rem;">'
                f'<span class="tr-pill tr-sev-{u["severity"]}">Severity {u["severity"]}</span>'
                f'<strong>{html.escape(THEME_LABELS.get(u["theme"], u["theme"]))}</strong> · '
                f'<span style="opacity:0.75;font-size:0.82rem;">{html.escape(u["date"])}</span><br/>'
                f'<span style="font-size:0.9rem;">"{html.escape(txt)}"</span>'
                f'</div>',
                unsafe_allow_html=True,
            )


def _render_live_analyzer_tab(conf_threshold: float) -> None:
    st.subheader("Live Review Playground")
    st.caption("Click a preset or type any English, Hinglish, Devanagari, emoji, or sarcastic review.")

    if "live_input" not in st.session_state:
        st.session_state["live_input"] = PRESET_REVIEWS["Sarcasm (Late + Emoji)"]

    p_cols = st.columns(3)
    for idx, (label, sample) in enumerate(PRESET_REVIEWS.items()):
        if p_cols[idx % 3].button(label, width="stretch", key=f"preset_{idx}"):
            st.session_state["live_input"] = sample

    user_text = st.text_area("Review text", key="live_input", height=100)
    batch_mode = st.checkbox("Batch mode (classify each line separately)", value=False)

    if batch_mode:
        lines = [ln.strip() for ln in user_text.splitlines() if ln.strip()]
        if lines:
            preds = classify_detailed(lines, include_explain=True)
            rows_out = [
                {
                    "Review (PII Masked)": mask_pii(t),
                    "Theme": p["theme"],
                    "Secondary": p["secondary_theme"] or "-",
                    "Sentiment": p["sentiment"],
                    "Confidence": p["confidence"],
                    "Needs Review": p["confidence"] < conf_threshold,
                    "Severity": p["severity"],
                    "Explanation": p["explanation"]["summary"],
                }
                for t, p in zip(lines, preds)
            ]
            st.dataframe(rows_out, width="stretch")
        return

    if not user_text.strip():
        st.warning("Enter a review above to analyze it.")
        return

    pred = classify_detailed([user_text], include_explain=True)[0]
    needs_review = pred["confidence"] < conf_threshold
    sent_color = SENTIMENT_COLORS.get(pred["sentiment"], "#64748b")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Primary Theme", THEME_LABELS.get(pred["theme"], pred["theme"]))
    m2.metric("Sentiment", pred["sentiment"].title())
    m3.metric("Confidence", f"{pred['confidence']:.0%}", "Needs review" if needs_review else "Auto-approved")
    m4.metric("Severity (1–5)", f"{pred['severity']} / 5", pred["severity_level"].title())

    st.progress(min(max(pred["confidence"], 0.0), 1.0))

    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown(
            f"""
            <div class="tr-card">
                <h4 style="margin-top:0;">Decision & Guardrails</h4>
                <p><strong>Sentiment:</strong> <span style="color:{sent_color};font-weight:700;">{html.escape(pred['sentiment'].upper())}</span></p>
                <p><strong>Secondary Theme:</strong> {html.escape(str(pred['secondary_theme'] or 'None'))}</p>
                <p><strong>Sarcasm Detected:</strong> {'Yes (routed to negative)' if pred['explanation']['sarcasm'] else 'No'}</p>
                <p><strong>Script Detected:</strong> <code>{html.escape(pred['explanation']['script'])}</code></p>
                <p><strong>PII-Masked Text (safe for LLM/logs):</strong><br/><code>{html.escape(mask_pii(user_text))}</code></p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_right:
        st.markdown(
            f"""
            <div class="tr-card">
                <h4 style="margin-top:0;">Explainability Breakdown</h4>
                <p><strong>Why this label:</strong> {html.escape(pred['explanation']['summary'])}</p>
                <p><strong>Emojis Found:</strong> {html.escape(' '.join(pred['explanation']['emojis']) or 'None')}</p>
                <p><strong>Model Theme Features:</strong> <code>{html.escape(', '.join(pred['explanation']['ml_theme_features']) or 'Rule-driven')}</code></p>
                <p><strong>Severity Triggers:</strong> {html.escape(', '.join(pred['severity_reasons']) or 'Baseline')}</p>
                <p><strong>Decision Source:</strong> <code>{html.escape(pred['source'])}</code></p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_explorer_tab(filtered_rows: list[dict], conf_threshold: float, use_pii_mask: bool) -> None:
    st.subheader("Interactive Review Explorer & Human Review Queue")
    f1, f2 = st.columns([2, 1.3])
    query = f1.text_input("Search reviews (e.g., biryani, thanda, refund, rider)", "")
    queue_mode = f2.radio(
        "Queue Focus",
        ["All Matching", "Needs Human Review (Low Conf)", "Urgent Only (Severity >= 4)", "Sarcasm Detected"],
        horizontal=False,
    )

    rows_view = filtered_rows
    if query.strip():
        q = query.strip().lower()
        rows_view = [r for r in rows_view if q in r["text"].lower() or q in r["explanation"].lower()]
    if queue_mode == "Needs Human Review (Low Conf)":
        rows_view = [r for r in rows_view if r["confidence"] < conf_threshold]
    elif queue_mode == "Urgent Only (Severity >= 4)":
        rows_view = [r for r in rows_view if r["severity"] >= 4 and r["sentiment"] == "negative"]
    elif queue_mode == "Sarcasm Detected":
        rows_view = [r for r in rows_view if r["sarcasm"]]

    st.caption(f"Showing **{len(rows_view)}** reviews")

    display_rows = [
        {
            "ID": r["review_id"],
            "Date": r["date"],
            "Review": r["masked_text"] if use_pii_mask else r["text"],
            "Theme": r["theme"],
            "Sentiment": r["sentiment"],
            "Confidence": r["confidence"],
            "Severity": r["severity"],
            "Script": r["script"],
            "Source": r["label_source"],
            "Why": r["explanation"],
        }
        for r in rows_view
    ]
    st.dataframe(display_rows, width="stretch", height=420)

    if display_rows:
        st.download_button(
            "Download Filtered Reviews (CSV)",
            data=_rows_to_csv_bytes(display_rows),
            file_name="tiffinrocket_filtered_reviews.csv",
            mime="text/csv",
        )


def _render_benchmarks_tab() -> None:
    st.subheader("Model Evaluation & Engineering Benchmarks")
    if not BENCHMARK_JSON.exists():
        st.info("Run `python tools/evaluate.py` to generate `reports/benchmark_results.json`.")
        return

    data = json.loads(BENCHMARK_JSON.read_text(encoding="utf-8"))
    comp_rows = [
        {
            "Approach": r["name"],
            "Theme Acc (5-fold)": f"{r['theme_mean']:.3f} ± {r['theme_std']:.3f}",
            "Sentiment Acc (5-fold)": f"{r['sent_mean']:.3f} ± {r['sent_std']:.3f}",
            "Speed (sec/1k)": round(r["sec_per_1k"], 2),
            "Cost (Rs/1k)": f"Rs {r['rs_per_1k']:.2f}",
        }
        for r in data.get("cv_comparison", [])
    ]
    if data.get("cleaned_cv"):
        r = data["cleaned_cv"]
        comp_rows.append({
            "Approach": r["name"],
            "Theme Acc (5-fold)": f"{r['theme_mean']:.3f} ± {r['theme_std']:.3f}",
            "Sentiment Acc (5-fold)": f"{r['sent_mean']:.3f} ± {r['sent_std']:.3f}",
            "Speed (sec/1k)": round(r["sec_per_1k"], 2),
            "Cost (Rs/1k)": f"Rs {r['rs_per_1k']:.2f}",
        })
    st.dataframe(comp_rows, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Confidence vs. Coverage Trade-Off**")
        conf_rows = [
            {
                "Threshold": f">= {c['threshold']:.2f}",
                "Auto-Tagged Coverage": f"{c['coverage']*100:.1f}%",
                "Theme Acc": c["theme_acc"],
                "Sentiment Acc": c["sentiment_acc"],
            }
            for c in data.get("confidence_coverage", [])
        ]
        st.dataframe(conf_rows, width="stretch")

    with c2:
        st.markdown("**Slice Accuracy (English, Hinglish, Emoji, Length, Sarcasm)**")
        slice_rows = [
            {
                "Slice": name,
                "Count": vals["count"],
                "Theme Acc": vals["theme_acc"],
                "Sentiment Acc": vals["sentiment_acc"],
            }
            for name, vals in data.get("slice_metrics", {}).items()
        ]
        st.dataframe(slice_rows, width="stretch")


def main() -> None:
    st.set_page_config(page_title="TiffinRocket Review Intelligence", page_icon="🍽️", layout="wide")
    _inject_styles()

    st.markdown(
        """
        <div class="tr-hero">
            <span class="tr-hero-badge">HYBRID MULTILINGUAL NLP · ZERO-COST LOCAL INFERENCE</span>
            <h1>🍽️ TiffinRocket Review Intelligence</h1>
            <p>English · Hinglish · Devanagari · Emoji &amp; Sarcasm Detection · Weekly Ops Triage &amp; Human-in-the-Loop Confidence Queue</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    all_rows, week_starts = _load_enriched_dataset()
    week_options = ["All 4 Weeks"] + [f"W{i+1} ({ws})" for i, ws in enumerate(week_starts)]

    with st.sidebar:
        st.header("Ops Filters")
        selected_week = st.selectbox("Time Window", week_options, index=len(week_options) - 1)
        selected_themes = st.multiselect(
            "Themes",
            options=list(THEMES),
            default=list(THEMES),
            format_func=lambda t: THEME_LABELS.get(t, t),
        )
        selected_sents = st.multiselect(
            "Sentiments",
            options=list(SENTIMENTS),
            default=list(SENTIMENTS),
            format_func=lambda s: s.title(),
        )
        conf_threshold = st.slider(
            "Human Review Confidence Cutoff",
            min_value=0.30,
            max_value=0.85,
            value=0.55,
            step=0.05,
            help="Reviews with confidence below this threshold are flagged for human review.",
        )
        use_pii_mask = st.toggle("Mask PII (phones, emails, order IDs)", value=True)
        st.divider()
        st.caption(f"Loaded **{len(all_rows):,}** total reviews across **{len(week_starts)}** weeks.")

    filtered = [
        r for r in all_rows
        if (selected_week == "All 4 Weeks" or r["week"] == selected_week)
        and r["theme"] in selected_themes
        and r["sentiment"] in selected_sents
    ]

    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Weekly Ops Overview",
        "🧪 Live Review Analyzer",
        "🔍 Review Explorer & Queue",
        "📈 Model Benchmarks",
    ])

    with tab1:
        _render_overview_tab(all_rows, filtered, week_starts, selected_week, conf_threshold, use_pii_mask)
    with tab2:
        _render_live_analyzer_tab(conf_threshold)
    with tab3:
        _render_explorer_tab(filtered, conf_threshold, use_pii_mask)
    with tab4:
        _render_benchmarks_tab()


if __name__ == "__main__":
    main()
