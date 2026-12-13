"""Interview Scope analysis pipeline."""

from pathlib import Path

__version__ = "0.0.1"

# pipeline/scope/__init__.py -> repo root is two levels above this package.
REPO_ROOT = Path(__file__).resolve().parents[2]
