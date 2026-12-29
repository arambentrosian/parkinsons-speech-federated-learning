"""Local data locations and private Italian speaker corrections."""
import json
from functools import lru_cache


from parkinson.paths import alias_file


@lru_cache(maxsize=1)
def load_aliases():
    """Load verified corrections before assigning Italian speakers to splits."""
    path = alias_file()
    if not path or not path.is_file():
        raise RuntimeError("Set PD_ITALIAN_ALIASES to the private JSON mapping. See docs/setup.md.")
    with open(path, encoding="utf-8") as stream:
        mapping = json.load(stream)
    if not isinstance(mapping, dict) or len(mapping) != 7 or not all(
        isinstance(k, str) and k and isinstance(v, str) and v and v not in mapping
        for k, v in mapping.items()
    ):
        raise ValueError("Expected seven direct speaker corrections for the thesis cohort.")
    return mapping
