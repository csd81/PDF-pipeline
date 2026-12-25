"""Allow ``python -m core`` to run the pipeline CLI."""
from __future__ import annotations

import sys

from core.cli import main

if __name__ == "__main__":
    sys.exit(main(prog="python -m core"))
