"""Export only aggregate test metrics from the two experiment directories."""
import csv
import json
from pathlib import Path
import sys

KEYS = ("dataset", "model_name", "environment", "strategy", "n_clients", "experiment", "seed")
METRICS = ("n", "accuracy", "balanced_accuracy", "sensitivity", "specificity", "f1")


def export(root, out):
    rows = []
    for project in ("parkinson", "parkinson_centralized"):
        for path in (root / project / "results").rglob("metrics.json"):
            run = json.loads(path.read_bytes())
            if run["cohort"] != "complete_metadata_only":
                raise ValueError("Unexpected cohort. Review before comparing runs.")
            for level in ("speaker", "recording"):
                scores = run["test"][level]
                values = [scores[k] for k in METRICS]
                if not all(0 <= v <= 1 for v in values[1:]):
                    raise ValueError("Invalid metric")
                rows.append([run[k] for k in KEYS] + [level] + values)
    if not rows:
        raise ValueError("No experiment metrics found")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow([*KEYS, "level", *METRICS])
    writer.writerows(sorted(rows, key=lambda row: tuple(map(str, row))))


if __name__ == "__main__":
    export(Path(sys.argv[1]), sys.stdout)
