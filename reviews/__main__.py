"""Allow running `python -m reviews report --week 3`."""
from __future__ import annotations

import sys

from .report import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
