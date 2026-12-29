"""Data paths shared by both training entry points and the smoke tests."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("PD_DATA_ROOT", ROOT)).resolve()


def alias_file():
    """Accept the original environment variable as a fallback."""
    explicit = os.environ.get("PD_ITALIAN_ALIASES")
    if explicit is None:
        explicit = os.environ.get("PD_ALIAS_FILE", DATA_ROOT / "private" / "aliases.json")
    return Path(explicit) if explicit else None
