"""Label-stratified speaker partitions shared by centralized and federated runs."""
from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from datasets import Dataset


def group_train_test_split(dataset: Dataset, test_size: float = 0.2, seed: int = 42):
    """Split a dataset into train/test by speaker, stratified by label.

    A given speaker's recordings all end up on the same side of the split,
    so the model can't learn to recognise a speaker's voice during training
    and then get credit for it at eval time (speaker leakage). For datasets
    with no real speaker grouping (every clip its own "speaker"), this is
    equivalent to a plain stratified row-level split.
    """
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
    """Assign every speaker's recordings to exactly one partition (client).

    Partitioning at the row level (e.g. a plain IID/row-based partitioner)
    can split one speaker's recordings across multiple clients. Since the FL
    global model aggregates every client's update each round, that lets the
    model learn a speaker's voice via one client and then get undeserved
    credit for it when a different client evaluates on that same speaker's
    held-out recordings, defeating the point of the speaker-grouped
    train/test split in group_train_test_split(). Splitting by speaker here
    guarantees a speaker is only ever visible to a single client.
    """
    speaker_ids = dataset["speaker_id"]
    labels = dataset["label"]

    speaker_to_label = {}
    speaker_to_indices = defaultdict(list)
    for idx, (spk, lbl) in enumerate(zip(speaker_ids, labels)):
        speaker_to_label.setdefault(spk, lbl)
        speaker_to_indices[spk].append(idx)

    rng = np.random.RandomState(seed)

    # Round-robin speakers across partitions, stratified by label, so every
    # client ends up with a similar number of speakers and class balance.
    partition_indices: list = [[] for _ in range(num_partitions)]
    for lbl in sorted(set(speaker_to_label.values())):
        speakers = [s for s, l in speaker_to_label.items() if l == lbl]
        rng.shuffle(speakers)
        for i, spk in enumerate(speakers):
            partition_indices[i % num_partitions].extend(speaker_to_indices[spk])

    return partition_indices


def make_splits(dataset: Dataset, val_size: float = 0.0, test_size: float = 0.2, split_seed: int = 42) -> dict:
    """Speaker-grouped, label-stratified {"train", "val", "test"} splits.

    The test split is exactly group_train_test_split(dataset, test_size,
    split_seed) - the same test speakers the audio-only baseline has always
    used. With val_size > 0, a validation set (fraction of the TRAIN
    speakers, again speaker-grouped and stratified) is carved out of train
    for early stopping / model selection; with val_size == 0 there is no
    validation split ("val" is None), i.e. the legacy protocol.
    """
    train_data, test_data = group_train_test_split(dataset, test_size=test_size, seed=split_seed)
    val_data = None
    if val_size > 0:
        train_data, val_data = group_train_test_split(train_data, test_size=val_size, seed=split_seed + 1)
    return {"train": train_data, "val": val_data, "test": test_data}


def get_client_partition(dataset: Dataset, partition_id: int, num_partitions: int) -> Dataset:
    """This client's speaker-level partition (fixed seed => same assignment
    every round), shuffled per client exactly as before."""
    partition_indices = get_speaker_partitions(dataset, num_partitions, seed=42)
    partition = dataset.select(partition_indices[partition_id])
    # Per-client shuffle so different clients see their records in different orders
    return partition.shuffle(seed=42 + partition_id)


def client_splits(dataset: Dataset, partition_id: int, num_partitions: int, val_size: float = 0.0) -> dict:
    """{"train", "val", "test"} splits of one client's speaker partition of `dataset`."""
    partition = get_client_partition(dataset, partition_id, num_partitions)
    # 80/20 split by speaker (stratified by label) so no speaker's recordings
    # appear in both train and test for this client (+ optional val carve-out)
    return make_splits(partition, val_size=val_size, test_size=0.2, split_seed=42)


def pooled_client_splits(dataset: Dataset, num_partitions: int, val_size: float = 0.0) -> dict:
    """Union of every client's client_splits(): the centralized E0/E3 splits.

    Centralized and federated runs then train, select and test on exactly the
    same speakers - the only difference is whether the data is pooled. (A
    plain make_splits() on the whole dataset would pick different test
    speakers than the per-client splits do.)
    """
    from datasets import concatenate_datasets

    per_client = [client_splits(dataset, pid, num_partitions, val_size) for pid in range(num_partitions)]
    return {
        name: None if per_client[0][name] is None else concatenate_datasets([c[name] for c in per_client])
        for name in ("train", "val", "test")
    }


# The E0/E3 protocol's speakers are those of the 2-client split (centralized =
# their union). Runs with another number of clients keep exactly these
# train / val / test speakers and only regroup them (regrouped_client_splits).
PROTOCOL_CLIENTS = 2


def deal_speakers(dataset: Dataset, num_partitions: int, seed: int = 42) -> list:
    """Row indices of `dataset` for each of `num_partitions` groups, dealing
    whole speakers label-stratified round robin. Unlike get_speaker_partitions,
    the deal continues across labels instead of restarting at group 0, so a
    split with fewer speakers per class than groups (e.g. Italian validation:
    2 HC + 2 PD over 4 clients) still gives every group a speaker."""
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
    """Client splits for an E0/E3 run with num_partitions != PROTOCOL_CLIENTS.

    Takes the protocol's train / val / test speakers (pooled_client_splits
    over PROTOCOL_CLIENTS clients, = the centralized splits) and deals each
    split's speakers across the num_partitions clients (deal_speakers), so
    the union of the clients' test (and val) sets is exactly the centralized
    and 2-client test (and val) set and results stay directly comparable."""
    pooled = pooled_client_splits(dataset, PROTOCOL_CLIENTS, val_size)
    return {
        name: split.select(deal_speakers(split, num_partitions)[partition_id])
        for name, split in pooled.items()
    }
