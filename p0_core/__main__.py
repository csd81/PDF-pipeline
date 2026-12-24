"""Allow ``python -m p0_core`` to run the pipeline CLI."""
from __future__ import annotations

import sys

from p0_core.cli import main

if __name__ == "__main__":
    sys.exit(main(prog="python -m p0_core"))
