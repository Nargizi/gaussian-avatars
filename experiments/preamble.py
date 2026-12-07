"""Shared project paths and source imports for experiment notebooks."""

from pathlib import Path
import sys


EXPERIMENTS_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENTS_ROOT.parent
SRC_ROOT = PROJECT_ROOT / "src"

# Allow imports from the local source tree without an editable installation.
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
