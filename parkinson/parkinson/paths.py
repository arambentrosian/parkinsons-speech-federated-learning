"""Resolve the thesis archive and the original flat dataset layout."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("PD_DATA_ROOT", ROOT)).resolve()


def _archive_path(base):
    if (base / "Italian").is_dir() or (base / "Spanish_NeuroVoz").is_dir():
        return base
    if (base / "dataset" / "test").is_dir() or (base / "neurovoz_v3").is_dir():
        return None
    if base.parent.name == "02_Source_Code":
        candidate = base.parent.parent / "03_Datasets"
        if candidate.is_dir():
            return candidate
    return None


ARCHIVE = _archive_path(DATA_ROOT)
NEUROVOZ_PATH = str(ARCHIVE / "Spanish_NeuroVoz" if ARCHIVE else DATA_ROOT / "neurovoz_v3")
ITALIAN_ROOT = (ARCHIVE / "Italian" / "Italian Parkinson's Voice and speech") if ARCHIVE else None
ITALIAN_METADATA_DIR = str(ITALIAN_ROOT or DATA_ROOT / "metadata" / "italian")
COHORTS = {
    "15 YHC.xlsx": ("15 Young Healthy Control", "HC"),
    "Tab 3.xlsx": ("22 Elderly Healthy Control", "HC"),
    "TAB 5.xlsx": ("28 People with Parkinson's disease", "PD"),
}


def italian_metadata_path(filename):
    if ITALIAN_ROOT:
        return str(ITALIAN_ROOT / COHORTS[filename][0] / filename)
    return os.path.join(ITALIAN_METADATA_DIR, filename)


def italian_recordings(label):
    """Match the original flat loader's order even across nested cohort folders."""
    if ITALIAN_ROOT:
        folders = [ITALIAN_ROOT / name for name, group in COHORTS.values() if group == label]
    else:
        folders = [DATA_ROOT / "dataset" / "test" / label]
    paths = {}
    for folder in folders:
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        for path in folder.rglob("*"):
            if path.suffix.lower() != ".wav" or not path.is_file():
                continue
            if path.name in paths:
                raise ValueError("Duplicate recording filename within an Italian class")
            paths[path.name] = path
    return [paths[name] for name in sorted(paths)]


def alias_file():
    """Accept the original environment variable as a fallback."""
    explicit = os.environ.get("PD_ITALIAN_ALIASES")
    if explicit is None:
        explicit = os.environ.get("PD_ALIAS_FILE")
    if explicit is not None:
        return Path(explicit) if explicit else None
    if ARCHIVE and ARCHIVE.name == "03_Datasets":
        return ARCHIVE.parent / "02_Source_Code" / "private" / "italian_aliases.json"
    return DATA_ROOT / "private" / "aliases.json"
