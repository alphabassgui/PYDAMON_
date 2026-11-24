"""Enable ``python -m pydamon`` as an alias for ``python -m pydamon.main``."""

from __future__ import annotations

import sys

from pydamon.main import main

if __name__ == "__main__":
    sys.exit(main())
