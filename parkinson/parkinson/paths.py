"""Data paths shared by both training entry points and the smoke tests."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("PD_DATA_ROOT", ROOT))
ALIAS_FILE = Path(os.environ.get("PD_ALIAS_FILE", DATA_ROOT / "private" / "aliases.json"))
