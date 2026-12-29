"""Speaker demographic metadata (Age + Sex) for metadata-aware classification.

Only age and sex are ever used as model inputs. The diagnosis label and any
disease-specific clinical field (UPDRS, H-Y stage, disease duration,
medication, ...) are deliberately never read into the feature vector - they
would leak the target or confound the comparison against the audio-only
baseline.

Metadata is joined to recordings by the dataset's own `speaker_id` column
(the same id the speaker-grouped splits/partitions are built from). A
recording whose speaker has no metadata record keeps age/sex = missing - it
is never imputed or guessed - and is counted in the matching report.

Encoding (identical for every dataset, environment and client) - see
METADATA_SPEC / encode_metadata():

    [age_z, age_missing, sex_female, sex_male, sex_missing]

age_z uses a FIXED public scaling rule, (age - 60) / 15 clipped to [-3, 3],
rather than statistics fitted on any data. That keeps preprocessing identical
between centralized and federated training and lets every federated client
encode its own data without sharing anything about its age distribution.
Train-split age mean/std are still computed (describe_splits), just not used
for scaling.
"""

import math
import os
import re

import numpy as np
import pandas as pd
import torch

from parkinson.paths import DATA_ROOT

NEUROVOZ_METADATA_DIR = os.path.join(DATA_ROOT, "neurovoz_v3", "data", "metadata")
ITALIAN_METADATA_DIR = os.path.join(DATA_ROOT, "metadata", "italian")

METADATA_FEATURES = ["age_z", "age_missing", "sex_female", "sex_male", "sex_missing"]
METADATA_INPUT_DIM = len(METADATA_FEATURES)
METADATA_EMBED_DIM = 16

# Stored in every metadata-aware checkpoint/results file so inference can be
# checked against the exact preprocessing the model was trained with.
METADATA_SPEC = {
    "version": 1,
    "features": METADATA_FEATURES,
    "age_center": 60.0,
    "age_scale": 15.0,
    "age_clip": 3.0,
    "age_valid_range": [18.0, 110.0],
    "sex_categories": ["F", "M"],
    "missing_policy": "explicit indicator; age_z=0 and one-hot=0 when missing; never imputed",
    "embed_dim": METADATA_EMBED_DIM,
}

# ---------------------------------------------------------------------------
# Per-dataset source configuration.
# ---------------------------------------------------------------------------

# NeuroVoz: one row per recording, with the same speaker's demographics
# repeated on each of their rows. "ID" is only unique within its own HC/PD
# csv, hence speaker_id = "<Group>_<ID>" (same as task._load_neurovoz_dataset).
# Sex coding confirmed by the dataset owner: 1 = male, 0 = female.
NEUROVOZ_SOURCE = {
    "files": ["metadata_hc.csv", "metadata_pd.csv"],
    "group_column": "Group",
    "id_column": "ID",
    "age_column": "Age",
    "sex_column": "Sex",
    "sex_map": {1: "M", 0: "F"},
}

# ItalianPVS: one table per cohort, header on the 2nd row, columns
# name / surname (initial only) / sex (F|M) / age. There is no speaker id
# column, so recordings are linked through the filename key (see
# task._italian_speaker_id): "<8-char block><2-digit birth year><M|F>", where
# the block interleaves the first 4 letters of the first name with the first
# 4 letters of the surname (name first, or - in some 2016-session files -
# surname first). A recording's speaker is matched to a table row only when
# ALL of these agree (see _match_italian_speaker):
#   cohort  : HC recordings -> YHC/EHC tables, PD recordings -> PD table
#   sex     : table sex == filename sex letter
#   surname : table surname initial == decoded surname initial
#   name    : table first name starts with the decoded name letters
#   age     : table age == AGE_REFERENCE_YEAR - birth year (exact)
# The tables' ages are referenced to 2017 (every matched row satisfies
# age == 2017 - birth year, including speakers recorded in 2016). Anything
# that doesn't resolve to exactly one person stays unmatched, with the near
# misses listed in the matching report.
ITALIAN_SOURCE = {
    "files": [
        {"file": "15 YHC.xlsx", "cohort": "young_HC", "label": 0},
        {"file": "Tab 3.xlsx", "cohort": "elderly_HC", "label": 0},
        {"file": "TAB 5.xlsx", "cohort": "PD", "label": 1},
    ],
    "header_row": 1,
    "name_column": "name",
    "surname_column": "surname",
    "age_column": "age",
    "sex_column": "sex",
    "sex_map": {"F": "F", "M": "M"},
    "age_reference_year": 2017,
}


class MetadataUnavailableError(RuntimeError):
    """Raised when metadata-aware mode is requested but metadata can't be loaded."""


# ---------------------------------------------------------------------------
# Value cleaning
# ---------------------------------------------------------------------------


def _clean_age(value, issues: list, context: str):
    """Return a float age, or NaN if missing/malformed/out of range."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return float("nan")
    try:
        age = float(str(value).strip().replace(",", "."))
    except ValueError:
        issues.append(f"{context}: unparseable age {value!r} -> treated as missing")
        return float("nan")
    lo, hi = METADATA_SPEC["age_valid_range"]
    if not lo <= age <= hi:
        issues.append(f"{context}: age {age} outside {lo}-{hi} -> treated as missing")
        return float("nan")
    return age


def _clean_sex(value, sex_map: dict, issues: list, context: str):
    """Map a raw sex code through the dataset's own sex_map to "F"/"M", or
    None if missing/unknown. Codes are matched as-is, then as int (so 1.0 in
    a float column matches key 1), then as upper-cased string."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    candidates = [value]
    try:
        f = float(value)
        if f.is_integer():
            candidates.append(int(f))
    except (TypeError, ValueError):
        pass
    candidates.append(str(value).strip().upper())
    for c in candidates:
        if c in sex_map:
            return sex_map[c]
    issues.append(f"{context}: unknown sex code {value!r} -> treated as missing")
    return None


def _collapse_per_speaker(rows: pd.DataFrame, issues: list) -> tuple:
    """Collapse a (speaker_id, age, sex) row table to one record per speaker.

    A speaker whose rows disagree on a value (two different non-missing ages
    or sexes) is AMBIGUOUS: that value is set to missing and reported, never
    resolved by picking one. Rows that are merely missing a value don't
    conflict with rows that have it.
    """
    table = {}
    ambiguous = []
    for spk, grp in rows.groupby("speaker_id", sort=True):
        ages = sorted(set(a for a in grp["age"] if not math.isnan(a)))
        # pandas may turn None into NaN in an object column; only "F"/"M" count
        sexes = sorted(set(s for s in grp["sex"] if isinstance(s, str)))
        age = ages[0] if len(ages) == 1 else float("nan")
        sex = sexes[0] if len(sexes) == 1 else None
        if len(ages) > 1:
            ambiguous.append(spk)
            issues.append(f"speaker {spk}: conflicting ages {ages} -> age treated as missing")
        if len(sexes) > 1:
            ambiguous.append(spk)
            issues.append(f"speaker {spk}: conflicting sexes {sexes} -> sex treated as missing")
        table[spk] = {"age": age, "sex": sex, "n_metadata_rows": int(len(grp))}
    return table, sorted(set(ambiguous))


# ---------------------------------------------------------------------------
# Per-dataset loaders. Each returns (table, ambiguous, issues, extra) where
# table maps speaker_id -> {"age", "sex", "n_metadata_rows"}.
# ---------------------------------------------------------------------------


def _load_neurovoz_metadata() -> tuple:
    src = NEUROVOZ_SOURCE
    issues: list = []
    frames = []
    for name in src["files"]:
        path = os.path.join(NEUROVOZ_METADATA_DIR, name)
        if not os.path.exists(path):
            raise MetadataUnavailableError(f"NeuroVoz metadata file not found: {path}")
        frames.append(pd.read_csv(path))
    raw = pd.concat(frames, ignore_index=True)
    raw.columns = [c.strip() for c in raw.columns]

    for col in (src["group_column"], src["id_column"], src["age_column"], src["sex_column"]):
        if col not in raw.columns:
            raise MetadataUnavailableError(
                f"NeuroVoz metadata is missing column {col!r}; found {list(raw.columns)}"
            )

    rows = pd.DataFrame(
        {
            "speaker_id": raw[src["group_column"]].astype(str) + "_" + raw[src["id_column"]].astype(str),
            "age": [
                _clean_age(v, issues, f"row {i}") for i, v in enumerate(raw[src["age_column"]])
            ],
            "sex": [
                _clean_sex(v, src["sex_map"], issues, f"row {i}")
                for i, v in enumerate(raw[src["sex_column"]])
            ],
        }
    )
    if "Audio" in raw.columns:
        dup = raw["Audio"].duplicated(keep=False)
        if dup.any():
            issues.append(f"{int(dup.sum())} metadata rows share an Audio path with another row")
    table, ambiguous = _collapse_per_speaker(rows, issues)
    return table, ambiguous, issues, {"source_files": src["files"], "source_dir": NEUROVOZ_METADATA_DIR}


_ITALIAN_KEY_RE = re.compile(r"^([a-z _]{8})(\d{2})([mf])$")
_PAD = (" ", "_")


def _letters(value) -> str:
    return re.sub(r"[^A-Z]", "", str(value).upper())


def _name_matches(decoded: str, name_letters: str) -> bool:
    """decoded = 4 chars from the filename block (space/underscore = padding
    or a corrupted character); name_letters = the table's first name."""
    if not name_letters:
        return False
    for j, ch in enumerate(decoded.upper()):
        if j < len(name_letters):
            if ch not in _PAD and ch != name_letters[j]:
                return False
        elif ch not in _PAD:  # table name shorter than 4 letters: rest must be padding
            return False
    return True


def _read_italian_persons(issues: list) -> list:
    """One entry per distinct person (duplicate rows - e.g. the same person
    listed for two recording sessions - are collapsed, keeping every row
    reference)."""
    src = ITALIAN_SOURCE
    persons = {}
    for spec in src["files"]:
        path = os.path.join(ITALIAN_METADATA_DIR, spec["file"])
        if not os.path.exists(path):
            raise MetadataUnavailableError(
                f"Italian metadata file not found: {path} (see metadata/italian/README.md)"
            )
        raw = pd.read_excel(path, sheet_name=0, header=src["header_row"])
        raw.columns = [str(c).strip() for c in raw.columns]
        for col in (src["name_column"], src["surname_column"], src["age_column"], src["sex_column"]):
            if col not in raw.columns:
                raise MetadataUnavailableError(f"{spec['file']}: missing column {col!r}; found {list(raw.columns)}")
        for i, r in raw.iterrows():
            excel_row = int(i) + src["header_row"] + 2  # 1-based row number as shown in Excel
            context = f"{spec['file']} row {excel_row}"
            name, surname = r[src["name_column"]], r[src["surname_column"]]
            if pd.isna(name) and pd.isna(r[src["age_column"]]) and pd.isna(r[src["sex_column"]]):
                continue  # blank / footnote / summary row
            age = _clean_age(r[src["age_column"]], issues, context)
            sex = _clean_sex(r[src["sex_column"]], src["sex_map"], issues, context)
            if pd.isna(name) or pd.isna(surname):
                issues.append(f"{context}: missing name/surname -> row not linkable, skipped")
                continue
            name_s, surname_s = str(name).strip(), str(surname).strip()
            key = (spec["label"], _letters(name_s), _letters(surname_s)[:1], sex, age)
            person = persons.setdefault(
                key,
                {
                    "cohort": spec["cohort"],
                    "label": spec["label"],
                    "name": name_s,
                    "surname": surname_s,
                    "name_letters": _letters(name_s),
                    "surname_initial": _letters(surname_s)[:1],
                    "sex": sex,
                    "age": age,
                    "flagged_with_asterisk": "*" in name_s or "*" in surname_s,
                    "rows": [],
                },
            )
            person["rows"].append(f"{spec['file']}:{excel_row}")
    return list(persons.values())


def _match_italian_speaker(speaker_id: str, label: int, persons: list) -> dict:
    """Resolve one filename speaker key to at most one table person."""
    m = _ITALIAN_KEY_RE.match(speaker_id)
    if not m:
        return {"status": "unmatched", "reason": "speaker id is not a decodable filename key"}
    block, yy, sex = m.group(1), int(m.group(2)), m.group(3).upper()
    expected_age = ITALIAN_SOURCE["age_reference_year"] - (1900 + yy)
    exact, near = [], []
    for order, name_part, sur_part in (("name-first", block[0::2], block[1::2]), ("surname-first", block[1::2], block[0::2])):
        for p in persons:
            if p["label"] != label or p["sex"] != sex or p["surname_initial"] != sur_part[0].upper():
                if (p["label"] == label and p["sex"] == sex and _name_matches(name_part, p["name_letters"])
                        and not math.isnan(p["age"]) and p["age"] == expected_age):
                    near.append(f"{p['name']} {p['surname']} ({p['cohort']}, {p['sex']}, {p['age']:.0f}): surname initial differs")
                continue
            if not _name_matches(name_part, p["name_letters"]):
                continue
            if not math.isnan(p["age"]) and p["age"] == expected_age:
                if p not in exact:
                    exact.append(p)
            else:
                near.append(f"{p['name']} {p['surname']} ({p['cohort']}, age {p['age']}): age != {expected_age}")
    decoded = {"block": block, "birth_year": 1900 + yy, "sex": sex, "expected_age": expected_age}
    if len(exact) == 1:
        return {"status": "matched", "person": exact[0], "decoded": decoded}
    if len(exact) > 1:
        return {
            "status": "ambiguous",
            "reason": "several table persons fit",
            "candidates": [f"{p['name']} {p['surname']} {p['rows']}" for p in exact],
            "decoded": decoded,
        }
    return {"status": "unmatched", "reason": "no table person fits", "near_misses": sorted(set(near)), "decoded": decoded}


def _load_italian_metadata(dataset) -> tuple:
    issues: list = []
    persons = _read_italian_persons(issues)
    speaker_label = {}
    for spk, lbl in zip(dataset["speaker_id"], dataset["label"]):
        speaker_label.setdefault(spk, lbl)

    table, ambiguous, log, used = {}, [], {}, {}
    for spk, lbl in sorted(speaker_label.items()):
        res = _match_italian_speaker(spk, lbl, persons)
        entry = {k: v for k, v in res.items() if k != "person"}
        if res["status"] == "matched":
            p = res["person"]
            entry["person"] = {k: p[k] for k in ("name", "surname", "cohort", "sex", "age", "rows", "flagged_with_asterisk")}
            used.setdefault(id(p), []).append(spk)
            table[spk] = {"age": p["age"], "sex": p["sex"], "n_metadata_rows": len(p["rows"])}
        elif res["status"] == "ambiguous":
            ambiguous.append(spk)
        log[spk] = entry

    # One person must not be claimed by two speaker ids (would mean an
    # unmerged alias or a wrong match) - un-assign all of them if so.
    for spks in used.values():
        if len(spks) > 1:
            issues.append(f"one table person matched several speaker ids {spks} -> all set to missing")
            for spk in spks:
                table.pop(spk, None)
                log[spk]["status"] = "ambiguous"
                ambiguous.append(spk)

    unused = [
        f"{p['name']} {p['surname']} ({p['cohort']}, {p['sex']}, {p['age']}) {p['rows']}"
        for p in persons
        if id(p) not in used
    ]
    extra = {
        "source_files": [f["file"] for f in ITALIAN_SOURCE["files"]],
        "source_dir": ITALIAN_METADATA_DIR,
        "matching_rule": "cohort+sex+surname initial+first-name letters from filename block; "
        f"age == {ITALIAN_SOURCE['age_reference_year']} - filename birth year (exact)",
        "speaker_matches": log,
        "table_persons_without_recordings": unused,
    }
    return table, sorted(set(ambiguous)), issues, extra


def _load_neurovoz_metadata_for(dataset) -> tuple:
    return _load_neurovoz_metadata()


_LOADERS = {
    "italian": _load_italian_metadata,
    "spanish": _load_neurovoz_metadata_for,
    "neurovoz": _load_neurovoz_metadata_for,
}


# ---------------------------------------------------------------------------
# Joining metadata onto a Dataset, and reporting
# ---------------------------------------------------------------------------


def _demographics(ages: list, sexes: list) -> dict:
    valid = [a for a in ages if not math.isnan(a)]
    return {
        "n": len(ages),
        "age_n": len(valid),
        "age_mean": float(np.mean(valid)) if valid else None,
        "age_std": float(np.std(valid, ddof=1)) if len(valid) > 1 else None,
        "age_min": float(min(valid)) if valid else None,
        "age_max": float(max(valid)) if valid else None,
        "age_missing": len(ages) - len(valid),
        "sex_F": sum(1 for s in sexes if s == "F"),
        "sex_M": sum(1 for s in sexes if s == "M"),
        "sex_missing": sum(1 for s in sexes if s is None),
    }


def attach_metadata(dataset, dataset_name: str):
    """Return (dataset + "age"/"sex" columns, matching report).

    Row order is untouched (columns are only appended), so every
    speaker-grouped split/partition computed afterwards is identical to the
    one computed on the audio-only dataset.
    """
    loader = _LOADERS.get(dataset_name)
    if loader is None:
        raise MetadataUnavailableError(f"No metadata source configured for dataset {dataset_name!r}")
    table, ambiguous, issues, extra = loader(dataset)

    speaker_ids = list(dataset["speaker_id"])
    labels = list(dataset["label"])
    ages, sexes, matched = [], [], []
    for spk in speaker_ids:
        rec = table.get(spk)
        matched.append(rec is not None)
        ages.append(rec["age"] if rec is not None else float("nan"))
        sexes.append(rec["sex"] if rec is not None else None)

    dataset = dataset.add_column("age", ages).add_column("sex", sexes)

    # ---- report ----
    class_names = {0: "HC", 1: "PD"}
    per_class = {}
    for lbl, name in class_names.items():
        idx = [i for i, l in enumerate(labels) if l == lbl]
        spk_first = {}
        for i in idx:
            spk_first.setdefault(speaker_ids[i], i)
        spk_idx = list(spk_first.values())
        per_class[name] = {
            "recordings": len(idx),
            "recordings_matched": sum(matched[i] for i in idx),
            "recordings_unmatched": sum(not matched[i] for i in idx),
            "recordings_age_missing": sum(math.isnan(ages[i]) for i in idx),
            "recordings_sex_missing": sum(sexes[i] is None for i in idx),
            "speakers": len(spk_idx),
            "speakers_matched": sum(matched[i] for i in spk_idx),
            "speakers_unmatched": sum(not matched[i] for i in spk_idx),
            "speakers_ambiguous": sum(speaker_ids[i] in ambiguous for i in spk_idx),
            "speaker_demographics": _demographics([ages[i] for i in spk_idx], [sexes[i] for i in spk_idx]),
        }

    dataset_speakers = set(speaker_ids)
    report = {
        "dataset": dataset_name,
        **extra,
        "metadata_spec": METADATA_SPEC,
        "metadata_speakers": len(table),
        "metadata_speakers_without_recordings": sorted(set(table) - dataset_speakers),
        "unmatched_speakers": sorted(s for s in dataset_speakers if s not in table),
        "ambiguous_speakers": ambiguous,
        "per_class": per_class,
        "issues": issues,
    }
    n_unmatched = sum(not m for m in matched)
    print(
        f"[metadata] {dataset_name}: {len(speaker_ids) - n_unmatched}/{len(speaker_ids)} recordings matched, "
        f"{n_unmatched} unmatched (kept, age/sex flagged missing), {len(ambiguous)} ambiguous speakers, "
        f"{len(issues)} issues"
    )
    if n_unmatched:
        print(f"[metadata] WARNING: unmatched speakers: {report['unmatched_speakers'][:20]}")
    return dataset, report


def complete_metadata_indices(dataset, dataset_name: str) -> list:
    """Row indices whose speaker has BOTH age and sex (dataset must carry the
    age/sex columns from attach_metadata). Speakers with incomplete metadata
    are excluded from both E0 and E3 so the two experiments see identical
    data and a missing-value indicator can't act as a class shortcut (all
    missingness in these datasets is concentrated in one class)."""
    ages, sexes = list(dataset["age"]), list(dataset["sex"])
    speaker_ids, labels = list(dataset["speaker_id"]), list(dataset["label"])
    keep, excluded = [], {}
    for i, (a, s) in enumerate(zip(ages, sexes)):
        if not math.isnan(a) and s is not None:
            keep.append(i)
            continue
        e = excluded.setdefault(
            speaker_ids[i],
            {"class": "PD" if labels[i] == 1 else "HC", "recordings": 0,
             "age_missing": math.isnan(a), "sex_missing": s is None},
        )
        e["recordings"] += 1
    print(
        f"[metadata] {dataset_name}: excluding {len(excluded)} speakers / {len(ages) - len(keep)} recordings "
        f"with incomplete metadata from E0 and E3: {sorted(excluded)}"
    )
    return keep


def describe_splits(splits: dict, with_metadata: bool) -> dict:
    """Speakers/recordings per class for each split (plus age/sex missingness
    and train-split age statistics when metadata is attached). `splits` maps
    split name -> Dataset (None entries are skipped)."""
    out = {}
    for split_name, ds in splits.items():
        if ds is None:
            continue
        spk = list(ds["speaker_id"])
        lbl = list(ds["label"])
        ages = list(ds["age"]) if with_metadata else None
        sexes = list(ds["sex"]) if with_metadata else None
        entry = {}
        for c, cname in ((0, "HC"), (1, "PD")):
            idx = [i for i, l in enumerate(lbl) if l == c]
            first = {}
            for i in idx:
                first.setdefault(spk[i], i)
            row = {"recordings": len(idx), "speakers": len(first)}
            if with_metadata:
                row["recordings_age_missing"] = sum(math.isnan(ages[i]) for i in idx)
                row["recordings_sex_missing"] = sum(sexes[i] is None for i in idx)
                row["speaker_demographics"] = _demographics(
                    [ages[i] for i in first.values()], [sexes[i] for i in first.values()]
                )
            entry[cname] = row
        if with_metadata and split_name == "train":
            rec_ages = [a for a in ages if not math.isnan(a)]
            entry["train_age_stats_recording_level"] = {
                "mean": float(np.mean(rec_ages)) if rec_ages else None,
                "std": float(np.std(rec_ages, ddof=1)) if len(rec_ages) > 1 else None,
                "note": "reported only; scaling uses the fixed METADATA_SPEC rule",
            }
        out[split_name] = entry

    all_spk = [set(ds["speaker_id"]) for ds in splits.values() if ds is not None]
    overlap = set()
    for i in range(len(all_spk)):
        for j in range(i + 1, len(all_spk)):
            overlap |= all_spk[i] & all_spk[j]
    out["speaker_overlap_between_splits"] = sorted(overlap)
    return out


# ---------------------------------------------------------------------------
# Feature encoding
# ---------------------------------------------------------------------------


def encode_metadata(ages, sexes) -> torch.Tensor:
    """Encode per-recording age/sex into a (N, METADATA_INPUT_DIM) float tensor
    using the fixed METADATA_SPEC rule. Missing values get explicit indicator
    features and zeroed value features - a missing sex is never encoded as
    either F or M."""
    center, scale, clip = METADATA_SPEC["age_center"], METADATA_SPEC["age_scale"], METADATA_SPEC["age_clip"]
    rows = []
    for age, sex in zip(ages, sexes):
        age_missing = age is None or (isinstance(age, float) and math.isnan(age))
        age_z = 0.0 if age_missing else float(np.clip((float(age) - center) / scale, -clip, clip))
        if sex not in ("F", "M", None):
            raise ValueError(f"encode_metadata expects canonical sex 'F'/'M'/None, got {sex!r}")
        rows.append(
            [
                age_z,
                1.0 if age_missing else 0.0,
                1.0 if sex == "F" else 0.0,
                1.0 if sex == "M" else 0.0,
                1.0 if sex is None else 0.0,
            ]
        )
    return torch.tensor(rows, dtype=torch.float32).reshape(-1, METADATA_INPUT_DIM)


def metadata_for_split(split) -> list:
    """Per-row encoded metadata vectors for a Dataset split carrying age/sex
    columns, in the split's row order (= cached-embedding order)."""
    return list(encode_metadata(list(split["age"]), list(split["sex"])))
