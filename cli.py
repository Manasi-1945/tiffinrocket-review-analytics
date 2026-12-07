"""Top-level CLI wrapper forwarding to `reviews.report.main`."""
from __future__ import annotations

import sys

from reviews.report import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
