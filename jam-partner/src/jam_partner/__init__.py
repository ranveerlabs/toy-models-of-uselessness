"""Command line entry point for jam-partner."""

from pathlib import Path
import sys


# The application currently lives in the project-root model.py file.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from model import main

__all__ = ["main"]
