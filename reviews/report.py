"""Weekly trend reporting, week-over-week comparison, and visual chart generation."""
from __future__ import annotations

from collections import Counter
from datetime import date, timedelta
from pathlib import Path

from .classifier import THEMES, classify_detailed, load_reviews, weekly_report
from .text_utils import mask_pii

PROBLEMS = [t for t in THEMES if t != "other"]

ACTION_RECOMMENDATIONS = {
    "late_delivery": "Audit rider dispatch radius and peak-hour batching in affected zones.",
    "cold_food": "Enforce thermal-bag checks at pickup and prioritize shorter delivery hops.",
    "wrong_item": "Add mandatory bag-item checklist scan before rider handoff.",
    "rude_staff": "Run coaching review on flagged partner IDs and escalate repeat support complaints.",
    "price": "Review surge-fee caps and surface combo/coupon savings clearly at checkout.",
    "app_issue": "Triage checkout/payment error 500 logs and coupon validation latency immediately.",
}


def get_week_starts(reviews: list[dict]) -> list[str]:
    """Infer sequential 7-day week start dates from sorted review dates."""
    valid_dates: list[date] = []
    for r in reviews:
        try:
            valid_dates.append(date.fromisoformat((r.get("date") or "").strip()))
        except ValueError:
            continue
    if not valid_dates:
        return []
    first = min(valid_dates)
    last = max(valid_dates)
    starts: list[str] = []
    cur = first
    while cur <= last:
        starts.append(cur.isoformat())
        cur += timedelta(days=7)
    return starts


def _count_negative_by_theme(reviews: list[dict], week_start: str) -> tuple[Counter, list[dict]]:
    """Count negative problem reviews in a 7-day window and return detailed enriched rows."""
    start_d = date.fromisoformat(week_start)
    end_d = start_d + timedelta(days=6)

    in_week: list[dict] = []
    unlabelled_idx: list[int] = []
    unlabelled_texts: list[str] = []

    for rev in reviews:
        try:
            d = date.fromisoformat((rev.get("date") or "").strip())
        except ValueError:
            continue
        if not (start_d <= d <= end_d):
            continue
        item = dict(rev)
        in_week.append(item)
        if not (item.get("theme") and item.get("sentiment")):
            unlabelled_idx.append(len(in_week) - 1)
            unlabelled_texts.append(item.get("text", ""))

    # Run detailed scoring on all in-week reviews for severity/confidence, while respecting pre-labelled theme/sentiment
    all_texts = [r.get("text", "") for r in in_week]
    detailed = classify_detailed(all_texts, include_explain=False) if all_texts else []

    counts: Counter = Counter()
    enriched: list[dict] = []
    for idx, item in enumerate(in_week):
        det = detailed[idx] if idx < len(detailed) else {}
        if item.get("theme") and item.get("sentiment"):
            theme = item["theme"]
            sentiment = item["sentiment"]
            conf = det.get("confidence", 1.0)
        else:
            theme = det.get("theme", "other")
            sentiment = det.get("sentiment", "neutral")
            conf = det.get("confidence", 0.5)

        if sentiment == "negative" and theme in PROBLEMS:
            counts[theme] += 1

        enriched.append({
            "date": item.get("date", ""),
            "text": item.get("text", ""),
            "masked_text": mask_pii(item.get("text", "")),
            "theme": theme,
            "sentiment": sentiment,
            "confidence": conf,
            "needs_human_review": det.get("needs_human_review", False),
            "severity": det.get("severity", 1),
            "severity_reasons": det.get("severity_reasons", []),
        })
    return counts, enriched


def build_weekly_trend_report(
    reviews: list[dict],
    week_start: str,
    prev_week_start: str | None = None,
) -> dict:
    """Build a complete operational report with top 3 problems, WoW deltas, and urgent alerts."""
    top3 = weekly_report(reviews, week_start)
    cur_counts, enriched = _count_negative_by_theme(reviews, week_start)
    prev_counts: Counter = Counter()
    if prev_week_start:
        prev_counts, _ = _count_negative_by_theme(reviews, prev_week_start)

    trends: list[dict] = []
    for t in sorted(PROBLEMS, key=lambda k: (-cur_counts[k], k)):
        c = cur_counts[t]
        p = prev_counts[t] if prev_week_start else None
        delta = (c - p) if p is not None else None
        if delta is None:
            direction = "baseline"
        elif p == 0 and c > 0:
            direction = "new"
        elif delta >= 3:
            direction = "rising"
        elif delta <= -3:
            direction = "falling"
        else:
            direction = "steady"
        trends.append({
            "theme": t,
            "count": c,
            "prev_count": p,
            "delta": delta,
            "trend": direction,
        })

    urgent = sorted(
        [r for r in enriched if r["sentiment"] == "negative" and r["severity"] >= 4],
        key=lambda r: (-r["severity"], r["date"]),
    )[:5]

    flagged_count = sum(1 for r in enriched if r["needs_human_review"])
    total_in_week = len(enriched)

    top_theme = top3[0]["theme"] if top3 else "none"
    recommendation = ACTION_RECOMMENDATIONS.get(top_theme, "No critical theme spikes detected.")

    return {
        "week_start": week_start,
        "prev_week_start": prev_week_start,
        "total_reviews": total_in_week,
        "negative_problem_reviews": sum(cur_counts.values()),
        "needs_human_review_count": flagged_count,
        "needs_human_review_pct": round((100.0 * flagged_count / total_in_week), 1) if total_in_week else 0.0,
        "top_3": top3,
        "theme_trends": trends,
        "urgent_reviews": urgent,
        "ops_recommendation": recommendation,
    }


def format_report_text(report_data: dict) -> str:
    """Format a weekly trend report as crisp terminal text."""
    lines = [
        f"=== TiffinRocket Weekly Ops Report (Week starting {report_data['week_start']}) ===",
        f"Reviews in week: {report_data['total_reviews']} | "
        f"Negative problem reviews: {report_data['negative_problem_reviews']} | "
        f"Low-confidence flagged: {report_data['needs_human_review_count']} ({report_data['needs_human_review_pct']}%)",
        "",
        "Top 3 Problems:",
    ]
    if not report_data["top_3"]:
        lines.append("  (No negative problem reviews in this week)")
    for i, item in enumerate(report_data["top_3"], 1):
        lines.append(f"  {i}. {item['theme']} ({item['count']} reviews) — e.g. \"{item['example']}\"")

    lines.append("")
    lines.append("All Problem Themes (Week-over-Week):")
    for row in report_data["theme_trends"]:
        if row["delta"] is not None:
            sign = "+" if row["delta"] > 0 else ""
            wow = f" (prev {row['prev_count']}, {sign}{row['delta']} {row['trend']})"
        else:
            wow = ""
        lines.append(f"  - {row['theme']:<14}: {row['count']:>3}{wow}")

    if report_data["urgent_reviews"]:
        lines.append("")
        lines.append("Top Urgent Reviews (Severity >= 4):")
        for u in report_data["urgent_reviews"][:3]:
            reasons = f" [{', '.join(u['severity_reasons'])}]" if u["severity_reasons"] else ""
            lines.append(f"  * [S{u['severity']}] ({u['theme']}) {u['date']}: \"{u['masked_text']}\"{reasons}")

    lines.append("")
    lines.append(f"Recommended First Action: {report_data['ops_recommendation']}")
    return "\n".join(lines)


def generate_weekly_chart(reviews: list[dict], out_path: str | Path) -> Path:
    """Generate a weekly top-problems grouped bar chart (PNG via matplotlib, or pure-Python SVG fallback)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    week_starts = get_week_starts(reviews)
    weekly_counts = {ws: _count_negative_by_theme(reviews, ws)[0] for ws in week_starts}

    if out.suffix.lower() != ".svg":
        try:
            import matplotlib  # type: ignore
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt  # type: ignore

            fig, ax = plt.subplots(figsize=(10, 5.5))
            x = list(range(len(week_starts)))
            width = 0.12
            colors = ["#d62728", "#1f77b4", "#ff7f0e", "#9467bd", "#2ca02c", "#8c564b"]

            for idx, theme in enumerate(PROBLEMS):
                offsets = [xi + (idx - 2.5) * width for xi in x]
                vals = [weekly_counts[ws][theme] for ws in week_starts]
                ax.bar(offsets, vals, width=width, label=theme, color=colors[idx % len(colors)])

            max_val = max((weekly_counts[ws][t] for ws in week_starts for t in PROBLEMS), default=1) or 1
            ax.set_xticks(x)
            ax.set_xticklabels([f"W{i+1}\n({ws})" for i, ws in enumerate(week_starts)])
            ax.set_ylim(0, max_val * 1.22)
            ax.set_ylabel("Negative Reviews")
            ax.set_title("TiffinRocket: Negative Customer Complaints by Week & Theme", pad=22)
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=True)
            ax.grid(axis="y", linestyle="--", alpha=0.4)
            fig.tight_layout()
            fig.savefig(out, dpi=150)
            plt.close(fig)
            return out
        except ImportError:
            out = out.with_suffix(".svg")

    # Pure-Python SVG fallback
    w_px, h_px = 860, 420
    margin_l, margin_r, margin_t, margin_b = 60, 30, 50, 70
    plot_w = w_px - margin_l - margin_r
    plot_h = h_px - margin_t - margin_b
    max_val = max((weekly_counts[ws][t] for ws in week_starts for t in PROBLEMS), default=1) or 1
    colors = ["#d62728", "#1f77b4", "#ff7f0e", "#9467bd", "#2ca02c", "#8c564b"]

    svg_parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_px}" height="{h_px}" viewBox="0 0 {w_px} {h_px}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{w_px//2}" y="28" text-anchor="middle" font-family="sans-serif" font-size="16" font-weight="bold">TiffinRocket Weekly Problems</text>',
    ]
    n_weeks = max(len(week_starts), 1)
    group_w = plot_w / n_weeks
    bar_w = (group_w * 0.78) / len(PROBLEMS)
    for wi, ws in enumerate(week_starts):
        gx = margin_l + wi * group_w + group_w * 0.11
        for ti, theme in enumerate(PROBLEMS):
            val = weekly_counts[ws][theme]
            bh = (val / max_val) * plot_h
            bx = gx + ti * bar_w
            by = margin_t + plot_h - bh
            svg_parts.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w-2:.1f}" height="{bh:.1f}" fill="{colors[ti]}"/>'
            )
        svg_parts.append(
            f'<text x="{margin_l + (wi + 0.5)*group_w:.1f}" y="{h_px - 35}" text-anchor="middle" font-family="sans-serif" font-size="11">W{wi+1} ({ws})</text>'
        )
    for ti, theme in enumerate(PROBLEMS):
        lx = margin_l + ti * 125
        svg_parts.append(f'<rect x="{lx}" y="{h_px - 20}" width="12" height="12" fill="{colors[ti]}"/>')
        svg_parts.append(f'<text x="{lx + 16}" y="{h_px - 10}" font-family="sans-serif" font-size="10">{theme}</text>')
    svg_parts.append("</svg>")
    out.write_text("\n".join(svg_parts), encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint supporting `python -m reviews report --week 3` and `classify`."""
    import argparse
    import json
    import sys

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(prog="python -m reviews", description="TiffinRocket Review Intelligence CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    rep_p = sub.add_parser("report", help="Print weekly operations report(s)")
    rep_p.add_argument("--week", type=int, default=None, help="1-based week index (e.g. 1..4)")
    rep_p.add_argument("--week-start", type=str, default=None, help="Explicit YYYY-MM-DD week start")
    rep_p.add_argument("--data", type=str, default=None, help="Optional path to reviews CSV")
    rep_p.add_argument("--chart", type=str, default=None, help="Optional path to save weekly trend chart (.png or .svg)")
    rep_p.add_argument("--json", action="store_true", help="Output JSON instead of formatted text")

    clf_p = sub.add_parser("classify", help="Classify a single review with confidence, severity, and explanation")
    clf_p.add_argument("text", type=str, help="Review text to classify")

    args = parser.parse_args(argv)
    if args.command == "classify":
        res = classify_detailed([args.text])[0]
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    rows = load_reviews(args.data) if args.data else load_reviews()
    # Strip pre-existing labels only if user wants to see full model behavior? Keep as-is per docstring,
    # noting data/reviews.csv has 600 labelled and ~980 unlabelled rows.
    week_starts = get_week_starts(rows)
    if not week_starts:
        print("No valid dated reviews found.")
        return 1

    if args.week_start:
        idx = week_starts.index(args.week_start) if args.week_start in week_starts else None
        prev = week_starts[idx - 1] if idx and idx > 0 else None
        selected = [(args.week_start, prev)]
    elif args.week is not None:
        if args.week < 1 or args.week > len(week_starts):
            print(f"Invalid --week {args.week}. Available weeks: 1..{len(week_starts)}")
            return 1
        idx = args.week - 1
        prev = week_starts[idx - 1] if idx > 0 else None
        selected = [(week_starts[idx], prev)]
    else:
        selected = [(ws, week_starts[i - 1] if i > 0 else None) for i, ws in enumerate(week_starts)]

    reports = [build_weekly_trend_report(rows, ws, prev) for ws, prev in selected]
    if args.json:
        print(json.dumps(reports[0] if len(reports) == 1 else reports, indent=2, ensure_ascii=False))
    else:
        for i, rep in enumerate(reports):
            if i > 0:
                print("\n" + "-" * 72 + "\n")
            print(format_report_text(rep))

    if args.chart:
        saved = generate_weekly_chart(rows, args.chart)
        print(f"\nSaved weekly chart to: {saved}")
    return 0
