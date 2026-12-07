"""Generate weekly ops reports for all 4 weeks and save the weekly problems chart."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reviews.classifier import load_reviews  # noqa: E402
from reviews.report import (  # noqa: E402
    build_weekly_trend_report,
    format_report_text,
    generate_weekly_chart,
    get_week_starts,
)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    rows = load_reviews()
    week_starts = get_week_starts(rows)
    for i, ws in enumerate(week_starts):
        prev = week_starts[i - 1] if i > 0 else None
        rep = build_weekly_trend_report(rows, ws, prev_week_start=prev)
        if i > 0:
            print("\n" + "=" * 72 + "\n")
        print(format_report_text(rep))

    png_path = generate_weekly_chart(rows, ROOT / "reports" / "weekly_problems.png")
    svg_path = generate_weekly_chart(rows, ROOT / "reports" / "weekly_problems.svg")
    print(f"\nCharts saved to:\n  - {png_path}\n  - {svg_path}")


if __name__ == "__main__":
    main()
