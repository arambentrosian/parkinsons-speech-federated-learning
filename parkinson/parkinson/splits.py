"""Label-stratified speaker partitions shared by centralized and federated runs."""
from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from datasets import Dataset


def group_train_test_split(dataset: Dataset, test_size: float = 0.2, seed: int = 42):
    """Stratify by label while keeping all recordings from each speaker together."""
    speaker_ids = dataset["speaker_id"]
    labels = dataset["label"]

    speaker_to_label = {}
    for spk, lbl in zip(speaker_ids, labels):
        speaker_to_label.setdefault(spk, lbl)

    rng = np.random.RandomState(seed)

    test_speakers = set()
    for lbl in set(speaker_to_label.values()):
        speakers = [s for s, l in speaker_to_label.items() if l == lbl]
        rng.shuffle(speakers)
        n_test = max(1, round(len(speakers) * test_size))
        test_speakers.update(speakers[:n_test])

    train_idx = [i for i, s in enumerate(speaker_ids) if s not in test_speakers]
    test_idx = [i for i, s in enumerate(speaker_ids) if s in test_speakers]

    return dataset.select(train_idx), dataset.select(test_idx)


def get_speaker_partitions(dataset: Dataset, num_partitions: int, seed: int = 42) -> list:
    """Assign each speaker to one client, balancing the classes across clients."""
    speaker_ids = dataset["speaker_id"]
    labels = dataset["label"]

    speaker_to_label = {}
    speaker_to_indices = defaultdict(list)
    for idx, (spk, lbl) in enumerate(zip(speaker_ids, labels)):
        speaker_to_label.setdefault(spk, lbl)
        speaker_to_indices[spk].append(idx)

    rng = np.random.RandomState(seed)

    # Assign whole speakers round-robin within each class.
    partition_indices: list = [[] for _ in range(num_partitions)]
    for lbl in sorted(set(speaker_to_label.values())):
        speakers = [s for s, l in speaker_to_label.items() if l == lbl]
        rng.shuffle(speakers)
        for i, spk in enumerate(speakers):
            partition_indices[i % num_partitions].extend(speaker_to_indices[spk])

    return partition_indices


def make_splits(dataset: Dataset, val_size: float = 0.0, test_size: float = 0.2, split_seed: int = 42) -> dict:
    """Reserve test speakers first, then draw validation speakers from the remaining training set."""
    train_data, test_data = group_train_test_split(dataset, test_size=test_size, seed=split_seed)
    val_data = None
    if val_size > 0:
        train_data, val_data = group_train_test_split(train_data, test_size=val_size, seed=split_seed + 1)
    return {"train": train_data, "val": val_data, "test": test_data}


def get_client_partition(dataset: Dataset, partition_id: int, num_partitions: int) -> Dataset:
    """Return a reproducible speaker partition with a client-specific shuffle."""
    partition_indices = get_speaker_partitions(dataset, num_partitions, seed=42)
    partition = dataset.select(partition_indices[partition_id])
    return partition.shuffle(seed=42 + partition_id)


def client_splits(dataset: Dataset, partition_id: int, num_partitions: int, val_size: float = 0.0) -> dict:
    """Split one client's recordings by speaker."""
    partition = get_client_partition(dataset, partition_id, num_partitions)
    return make_splits(partition, val_size=val_size, test_size=0.2, split_seed=42)


def pooled_client_splits(dataset: Dataset, num_partitions: int, val_size: float = 0.0) -> dict:
    """Pool corresponding client splits to preserve the same test speakers in centralized training."""
    from datasets import concatenate_datasets

    per_client = [client_splits(dataset, pid, num_partitions, val_size) for pid in range(num_partitions)]
    return {
        name: None if per_client[0][name] is None else concatenate_datasets([c[name] for c in per_client])
        for name in ("train", "val", "test")
    }


# Redistribute the two-client reference splits for scaling experiments.
PROTOCOL_CLIENTS = 2


def deal_speakers(dataset: Dataset, num_partitions: int, seed: int = 42) -> list:
    """Distribute speakers round-robin across groups, carrying the offset between classes."""
    speaker_to_label = {}
    speaker_to_indices = defaultdict(list)
    for idx, (spk, lbl) in enumerate(zip(dataset["speaker_id"], dataset["label"])):
        speaker_to_label.setdefault(spk, lbl)
        speaker_to_indices[spk].append(idx)
    rng = np.random.RandomState(seed)
    groups: list = [[] for _ in range(num_partitions)]
    pos = 0
    for lbl in sorted(set(speaker_to_label.values())):
        speakers = sorted(s for s, l in speaker_to_label.items() if l == lbl)
        rng.shuffle(speakers)
        for spk in speakers:
            groups[pos % num_partitions].extend(speaker_to_indices[spk])
            pos += 1
    return groups


def regrouped_client_splits(dataset: Dataset, partition_id: int, num_partitions: int, val_size: float) -> dict:
    """Redistribute each reference split independently to preserve its speakers across client counts."""
    pooled = pooled_client_splits(dataset, PROTOCOL_CLIENTS, val_size)
    return {
        name: split.select(deal_speakers(split, num_partitions)[partition_id])
        for name, split in pooled.items()
    }
