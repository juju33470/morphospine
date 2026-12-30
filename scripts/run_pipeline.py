#!/usr/bin/env python
"""Run MorphoSpine without installing the package."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from spine_seg.pipeline import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
