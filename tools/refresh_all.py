"""One-command refresh pipeline for your invitation email.

Usage:
    python tools/refresh_all.py --me your.email@example.com
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_step(cmd: list[str], label: str) -> None:
    print(f"\n>>> {label}: {' '.join(cmd)}")
    res = subprocess.run(cmd, cwd=ROOT)
    if res.returncode != 0:
        raise SystemExit(res.returncode)


def main() -> None:
    ap = argparse.ArgumentParser(description="Regenerate data and refresh all audits, benchmarks, reports, and tests.")
    ap.add_argument("--me", required=True, help="The invitation email to pass to data/generate.py")
    args = ap.parse_args()

    py = sys.executable
    run_step([py, "data/generate.py", "--me", args.me], "1. Generate data/reviews.csv")
    run_step([py, "tools/label_audit.py"], "2. Audit intern labels")
    run_step([py, "tools/evaluate.py"], "3. Run 5-fold CV & self-training benchmark")
    run_step([py, "tools/run_weekly_reports.py"], "4. Generate weekly reports & charts")
    run_step([py, "-m", "pytest", "-v"], "5. Run test suite")
    print("\nAll steps completed successfully! Check reports/benchmark_results.json and update RESEARCH.md if your email changed.")


if __name__ == "__main__":
    main()
