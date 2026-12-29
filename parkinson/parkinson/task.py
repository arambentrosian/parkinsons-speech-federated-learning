"""Shared audio preprocessing, speaker splits and classification for HC vs PD."""

import os
import random
import re
from collections import OrderedDict

import librosa
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import Audio, ClassLabel, Dataset
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoFeatureExtractor, AutoModel

from parkinson.paths import DATA_ROOT
from parkinson.speaker_aliases import load_aliases
from parkinson.splits import (
    PROTOCOL_CLIENTS,
    group_train_test_split,
    get_speaker_partitions,
    make_splits,
    get_client_partition,
    client_splits,
    pooled_client_splits,
    deal_speakers,
    regrouped_client_splits,
)
from parkinson.evaluation import unpack_batch
from parkinson.metadata import (
    METADATA_EMBED_DIM,
    METADATA_INPUT_DIM,
    attach_metadata,
    complete_metadata_indices,
    metadata_for_split,
)

LOCAL_FILES_ONLY = False

ITALIAN_DATASET_PATH = os.path.join(DATA_ROOT, "dataset", "test")
NEUROVOZ_PATH = os.path.join(DATA_ROOT, "neurovoz_v3")

EMBEDDING_TARGET_SR = 16000
EMBEDDING_MAX_SAMPLES = 160000  # 10s cap, bounds per-sample compute/memory

# Use an intermediate rate distinct from the native rates and the encoder input rate.
RESAMPLE_BOTTLENECK_SR = 12000

LOUDNESS_TARGET_RMS = 0.05
LOUDNESS_MAX_GAIN = 10.0


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch for reproducible training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _normalize_loudness(array: np.ndarray, target_rms: float = LOUDNESS_TARGET_RMS) -> np.ndarray:
    """Normalize waveform RMS with capped gain to limit noise amplification in quiet clips."""
    rms = float(np.sqrt(np.mean(array.astype(np.float64) ** 2)))
    if rms < 1e-8:
        return array
    gain = min(target_rms / rms, LOUDNESS_MAX_GAIN)
    return (array * gain).astype(array.dtype)


def _resample_uniform(array: np.ndarray, native_sr: int) -> np.ndarray:
    """Resample through 12 kHz so all recordings undergo the same final conversion to 16 kHz."""
    array = librosa.resample(array, orig_sr=native_sr, target_sr=RESAMPLE_BOTTLENECK_SR)
    return librosa.resample(array, orig_sr=RESAMPLE_BOTTLENECK_SR, target_sr=EMBEDDING_TARGET_SR)


# Both loaders expose audio, label and speaker_id for the same splitting code.

_raw_datasets: dict = {}


# Ignore the recording task prefix when grouping clips by speaker.
_ITALIAN_SPEAKER_ID_RE = re.compile(r"([A-Za-z _]{8}\d{2}[MF])\d+\.wav$", re.IGNORECASE)


def _italian_speaker_id(filename: str) -> str:
    """Resolve speaker aliases using the parsed ID or the full filename for malformed names."""
    match = _ITALIAN_SPEAKER_ID_RE.search(filename)
    speaker_id = match.group(1).lower() if match else filename
    return load_aliases().get(speaker_id, speaker_id)


def _load_italian_dataset() -> Dataset:
    file_paths, labels, speaker_ids = [], [], []
    for label_name, label in (("HC", 0), ("PD", 1)):
        class_dir = os.path.join(ITALIAN_DATASET_PATH, label_name)
        for filename in sorted(os.listdir(class_dir)):
            if not filename.lower().endswith(".wav"):
                continue
            file_paths.append(os.path.join(class_dir, filename))
            labels.append(label)
            speaker_ids.append(_italian_speaker_id(filename))

    dataset = Dataset.from_dict(
        {"audio": file_paths, "label": labels, "speaker_id": speaker_ids}
    )
    dataset = dataset.cast_column("audio", Audio())
    dataset = dataset.cast_column("label", ClassLabel(names=["HC", "PD"]))
    return dataset


def _load_neurovoz_dataset() -> Dataset:
    meta_dir = os.path.join(NEUROVOZ_PATH, "data", "metadata")
    hc_meta = pd.read_csv(os.path.join(meta_dir, "metadata_hc.csv"))
    pd_meta = pd.read_csv(os.path.join(meta_dir, "metadata_pd.csv"))

    hc_meta["label"] = 0  # HC = Healthy Control
    pd_meta["label"] = 1  # PD = Parkinson's Disease
    meta = pd.concat([hc_meta, pd_meta], ignore_index=True)

    meta["file_path"] = meta["Audio"].apply(lambda x: os.path.join(NEUROVOZ_PATH, x))
    meta = meta[meta["file_path"].apply(os.path.exists)].reset_index(drop=True)

    # NeuroVoz IDs are unique only within each diagnostic group.
    meta["speaker_id"] = meta["Group"] + "_" + meta["ID"].astype(str)

    dataset = Dataset.from_dict(
        {
            "audio": meta["file_path"].tolist(),
            "label": meta["label"].tolist(),
            "speaker_id": meta["speaker_id"].tolist(),
        }
    )
    dataset = dataset.cast_column("audio", Audio())
    dataset = dataset.cast_column("label", ClassLabel(names=["HC", "PD"]))
    return dataset


DATASET_LOADERS = {
    "italian": _load_italian_dataset,
    "spanish": _load_neurovoz_dataset,
    "neurovoz": _load_neurovoz_dataset,
}


def get_dataset(dataset_name: str, use_metadata: bool = False, complete_metadata_only: bool = False) -> Dataset:
    """Cache recordings by dataset. The complete-metadata filter keeps E0 and E3 on the same cohort."""
    if dataset_name not in _raw_datasets:
        loader = DATASET_LOADERS.get(dataset_name)
        if loader is None:
            raise ValueError(
                f"Unknown dataset '{dataset_name}'. Choose one of: {', '.join(DATASET_LOADERS)}"
            )
        print(f"Loading '{dataset_name}' dataset...")
        _raw_datasets[dataset_name] = loader()
    if not use_metadata and not complete_metadata_only:
        return _raw_datasets[dataset_name]
    key = (dataset_name, "metadata")
    if key not in _raw_datasets:
        _raw_datasets[key], _ = attach_metadata(_raw_datasets[dataset_name], dataset_name)
    if not complete_metadata_only:
        return _raw_datasets[key]
    ckey = (dataset_name, "complete", use_metadata)
    if ckey not in _raw_datasets:
        full = _raw_datasets[key]
        cohort = full.select(complete_metadata_indices(full, dataset_name))
        _raw_datasets[ckey] = cohort if use_metadata else cohort.remove_columns(["age", "sex"])
    return _raw_datasets[ckey]


def experiment_cohort(use_metadata: bool, val_size: float) -> bool:
    """Use the complete-metadata cohort for validation or metadata runs."""
    return bool(use_metadata) or val_size > 0


# Cache feature extractors, encoders and dimensions by checkpoint.

_feature_extractors: dict = {}
_base_models: dict = {}
_model_dims: dict = {}


def _backbone_family(model_name: str) -> str:
    """Select the encoder family for the requested checkpoint."""
    return "whisper" if "whisper" in model_name.lower() else "wav2vec2"


def get_processor(model_name: str):
    """Cache the audio feature extractor without loading a tokenizer."""
    if model_name not in _feature_extractors:
        print(f"Loading feature extractor for {model_name}...")
        _feature_extractors[model_name] = AutoFeatureExtractor.from_pretrained(
            model_name, local_files_only=LOCAL_FILES_ONLY
        )
    return _feature_extractors[model_name]


def get_base_model(model_name: str):
    """Cache the frozen speech encoder. Whisper uses only the encoder half of the model."""
    if model_name not in _base_models:
        print(f"Loading base model {model_name}...")
        model = AutoModel.from_pretrained(model_name, local_files_only=LOCAL_FILES_ONLY)
        if _backbone_family(model_name) == "whisper":
            model = model.get_encoder()
        for param in model.parameters():
            param.requires_grad = False
        model.eval()
        _base_models[model_name] = model
    return _base_models[model_name]


def get_model_dims(model_name: str) -> tuple:
    """Return the hidden size and number of hidden states, including the embedding layer."""
    if model_name not in _model_dims:
        config = AutoConfig.from_pretrained(model_name, local_files_only=LOCAL_FILES_ONLY)
        if _backbone_family(model_name) == "whisper":
            _model_dims[model_name] = (config.d_model, config.encoder_layers + 1)
        else:
            _model_dims[model_name] = (config.hidden_size, config.num_hidden_layers + 1)
    return _model_dims[model_name]


class AttentionPooling(nn.Module):
    """Pool valid frames with learned attention weights."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.Tanh(),
            nn.Linear(256, 1),
        )

    def forward(self, hidden_states, mask=None):
        # hidden_states: (batch, seq_len, hidden_size); mask: (batch, seq_len), True = real frame
        attention_weights = self.attention(hidden_states)  # (batch, seq_len, 1)
        if mask is not None:
            attention_weights = attention_weights.masked_fill(~mask.unsqueeze(-1), float("-inf"))
        attention_weights = F.softmax(attention_weights, dim=1)
        pooled = torch.sum(hidden_states * attention_weights, dim=1)  # (batch, hidden_size)
        return pooled


class Net(nn.Module):
    """Combine encoder layers and pool over time. E3 adds age and sex before the first dense layer."""

    def __init__(
        self,
        hidden_size: int,
        num_hidden_states: int,
        use_metadata: bool = False,
        metadata_input_dim: int = METADATA_INPUT_DIM,
        metadata_embed_dim: int = METADATA_EMBED_DIM,
    ):
        super().__init__()
        self.hidden_size = hidden_size

        # Zero logits give every encoder layer equal weight at initialization.
        self.layer_weights = nn.Parameter(torch.zeros(num_hidden_states))

        self.attention_pool = AttentionPooling(hidden_size=hidden_size)

        # Normalize the concatenated attention, mean and standard deviation features before fc1.
        self.audio_norm = nn.LayerNorm(hidden_size * 3)
        self.fc1 = nn.Linear(hidden_size * 3, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 64)
        self.fc4 = nn.Linear(64, 2)  # 2 classes: HC and PD
        self.dropout = nn.Dropout(0.5)

        # Initialize the audio path first so E0 and E3 share initial audio weights at a fixed seed.
        self.use_metadata = use_metadata
        if use_metadata:
            self.metadata_encoder = nn.Sequential(
                nn.Linear(metadata_input_dim, metadata_embed_dim),
                nn.ReLU(),
                nn.Dropout(0.1),
            )
            audio_fc1 = self.fc1
            self.fc1 = nn.Linear(hidden_size * 3 + metadata_embed_dim, 512)
            with torch.no_grad():
                self.fc1.weight[:, : hidden_size * 3].copy_(audio_fc1.weight)
                self.fc1.bias.copy_(audio_fc1.bias)

    def forward(self, x, mask=None, metadata=None):
        # Cached states have shape (batch, layers, frames, hidden size).
        if x.dim() == 4:
            layer_weights = F.softmax(self.layer_weights, dim=0)
            x = torch.einsum("l,blsh->bsh", layer_weights, x)  # (batch, seq_len, hidden_size)

        # Exclude padding from all three pooling operations.
        attn_pooled = self.attention_pool(x, mask)
        if mask is not None:
            mask_f = mask.unsqueeze(-1).to(x.dtype)
            counts = mask_f.sum(dim=1).clamp(min=1)
            mean_pooled = (x * mask_f).sum(dim=1) / counts
            var = ((x - mean_pooled.unsqueeze(1)) ** 2 * mask_f).sum(dim=1) / counts
            std_pooled = torch.sqrt(var.clamp(min=1e-6))
        else:
            mean_pooled = x.mean(dim=1)
            std_pooled = x.std(dim=1)
        x = self.audio_norm(torch.cat([attn_pooled, mean_pooled, std_pooled], dim=1))

        if self.use_metadata:
            if metadata is None:
                raise ValueError("Net(use_metadata=True) needs a metadata tensor")
            x = torch.cat([x, self.metadata_encoder(metadata)], dim=1)
        elif metadata is not None:
            raise ValueError("Net(use_metadata=False) was given metadata - refusing to ignore it silently")

        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = F.relu(self.fc3(x))
        x = self.dropout(x)
        return self.fc4(x)


# Frozen encoder outputs can be reused across epochs and rounds.
_embedding_cache: dict = {}


def _forward_batch_wav2vec2(arrays, processor, base_model, device):
    """Return stacked XLS-R hidden states and a mask of valid encoder frames."""
    processed = processor(
        arrays,
        sampling_rate=EMBEDDING_TARGET_SR,
        return_tensors="pt",
        padding=True,
        return_attention_mask=True,
    )
    input_values = processed.input_values.to(device)
    attention_mask = processed.attention_mask.to(device)

    outputs = base_model(input_values, attention_mask=attention_mask, output_hidden_states=True)
    all_layers = torch.stack(outputs.hidden_states, dim=0)
    # Convert the sample mask to encoder frame resolution.
    feature_mask = base_model._get_feature_vector_attention_mask(all_layers.shape[2], attention_mask)
    return all_layers, feature_mask


def _forward_batch_whisper(arrays, processor, base_model, device):
    """Return Whisper encoder states and mask frames beyond the original clip duration."""
    processed = processor(
        arrays,
        sampling_rate=EMBEDDING_TARGET_SR,
        return_tensors="pt",
        return_attention_mask=True,
    )
    input_features = processed.input_features.to(device)
    mel_mask = processed.attention_mask.to(device)  # (batch, 3000), mel-frame resolution

    outputs = base_model(input_features, attention_mask=mel_mask, output_hidden_states=True)
    all_layers = torch.stack(outputs.hidden_states, dim=0)
    # Whisper's stride-2 convolution halves the number of frames.
    feature_mask = mel_mask[:, ::2][:, : all_layers.shape[2]].bool()
    return all_layers, feature_mask


_BATCH_FORWARD_FNS = {
    "whisper": _forward_batch_whisper,
    "wav2vec2": _forward_batch_wav2vec2,
}


def _extract_embeddings(dataset: Dataset, model_name: str, device, batch_size: int = 8):
    """Cache unpadded hidden states from all encoder layers in float16 to reduce memory use."""
    processor = get_processor(model_name)
    base_model = get_base_model(model_name)
    base_model.to(device)
    forward_batch = _BATCH_FORWARD_FNS[_backbone_family(model_name)]

    embeddings: list = []
    labels = list(dataset["label"])

    with torch.no_grad():
        for start in range(0, len(dataset), batch_size):
            chunk = dataset[start : start + batch_size]
            arrays = []
            for audio in chunk["audio"]:
                array = _resample_uniform(audio["array"], audio["sampling_rate"])
                array = _normalize_loudness(array)
                arrays.append(array[:EMBEDDING_MAX_SAMPLES])

            all_layers, feature_mask = forward_batch(arrays, processor, base_model, device)
            # all_layers: (num_hidden_states, batch, seq_len, hidden_size)

            for i in range(all_layers.shape[1]):
                true_len = int(feature_mask[i].sum().item())
                embeddings.append(all_layers[:, i, :true_len].to(torch.float16).cpu())

    return embeddings, labels


def get_cached_embeddings(dataset_split: Dataset, model_name: str, device, cache_key):
    """Return (and lazily compute) the cached embeddings for a partition/split."""
    if cache_key not in _embedding_cache:
        print(f"Computing {model_name} embeddings for cache key {cache_key}...")
        _embedding_cache[cache_key] = _extract_embeddings(dataset_split, model_name, device)
    return _embedding_cache[cache_key]


class EmbeddingDataset(torch.utils.data.Dataset):
    """Keep labels and optional metadata aligned with embeddings. Speaker IDs are for evaluation only."""

    def __init__(self, embeddings: list, labels: list, metadata: list = None, speaker_ids: list = None):
        if metadata is not None and len(metadata) != len(labels):
            raise ValueError("metadata must be aligned with embeddings/labels")
        self.embeddings = embeddings
        self.labels = labels
        self.metadata = metadata
        self.speaker_ids = speaker_ids

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        metadata = self.metadata[idx] if self.metadata is not None else None
        return self.embeddings[idx], self.labels[idx], metadata


def embedding_collate_fn(batch):
    """Pad cached sequences and return float32 embeddings with a valid-frame mask."""
    embeddings, labels, metadata = zip(*batch)
    num_hidden_states, _, hidden_size = embeddings[0].shape
    max_len = max(e.shape[1] for e in embeddings)

    padded = torch.zeros(len(embeddings), num_hidden_states, max_len, hidden_size)
    mask = torch.zeros(len(embeddings), max_len, dtype=torch.bool)
    for i, e in enumerate(embeddings):
        seq_len = e.shape[1]
        padded[i, :, :seq_len] = e.float()
        mask[i, :seq_len] = True

    metadata = torch.stack(metadata) if metadata[0] is not None else None
    return padded, mask, torch.tensor(labels), metadata


def build_loader(split: Dataset, model_name: str, device, cache_key, use_metadata: bool, batch_size: int, shuffle: bool):
    """Build a loader over cached embeddings and optional metadata."""
    embeddings, labels = get_cached_embeddings(split, model_name, device, cache_key=cache_key)
    metadata = metadata_for_split(split) if use_metadata else None
    return DataLoader(
        EmbeddingDataset(embeddings, labels, metadata=metadata, speaker_ids=list(split["speaker_id"])),
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=embedding_collate_fn,
    )


def parse_sites(dataset_name: str) -> list:
    """Parse a comma-separated list of dataset names."""
    return [name.strip() for name in dataset_name.split(",")]


def load_site_splits(site: str, use_metadata: bool = False, val_size: float = 0.125) -> dict:
    """Reuse the site's pooled single-dataset splits for cross-site evaluation."""
    dataset = get_dataset(site, use_metadata=use_metadata, complete_metadata_only=True)
    return pooled_client_splits(dataset, 2, val_size=val_size)


def load_client_splits(dataset_name: str, partition_id: int, num_partitions: int, use_metadata: bool = False, val_size: float = 0.0) -> dict:
    """Assign one site per client in cross-site runs, or partition a single dataset by speaker."""
    sites = parse_sites(dataset_name)
    if len(sites) > 1:
        if num_partitions != len(sites):
            raise ValueError(f"Cross-site run over {sites} needs {len(sites)} clients, got {num_partitions}")
        if val_size <= 0:
            raise ValueError("Cross-site runs use the E0/E3 protocol and need val-size > 0")
        return load_site_splits(sites[partition_id], use_metadata, val_size)
    dataset = get_dataset(
        dataset_name, use_metadata=use_metadata, complete_metadata_only=experiment_cohort(use_metadata, val_size)
    )
    if val_size > 0 and num_partitions != PROTOCOL_CLIENTS:
        return regrouped_client_splits(dataset, partition_id, num_partitions, val_size)
    return client_splits(dataset, partition_id, num_partitions, val_size)


def load_data(
    dataset_name: str,
    model_name: str,
    partition_id: int,
    num_partitions: int,
    device,
    use_metadata: bool = False,
    val_size: float = 0.0,
):
    """Return train, validation and test loaders. With no validation split, selection uses the test loader."""
    splits = load_client_splits(dataset_name, partition_id, num_partitions, use_metadata, val_size)

    # Distinguish the full dataset from the complete-metadata cohort in the cache.
    cache_prefix = (dataset_name, model_name, partition_id, num_partitions)
    if experiment_cohort(use_metadata, val_size):
        cache_prefix += ("complete_metadata",)
    train_key = cache_prefix + (("train",) if val_size == 0 else ("train", "val_size", val_size))
    trainloader = build_loader(splits["train"], model_name, device, train_key, use_metadata, 2, shuffle=True)
    testloader = build_loader(splits["test"], model_name, device, cache_prefix + ("test",), use_metadata, 2, shuffle=False)
    if splits["val"] is None:
        return trainloader, testloader, testloader
    valloader = build_loader(
        splits["val"], model_name, device, cache_prefix + ("val", val_size), use_metadata, 2, shuffle=False
    )
    return trainloader, valloader, testloader


def train(model, trainloader, epochs, lr, device, proximal_mu=0.0):
    """Train the classifier on cached embeddings."""
    model.to(device)

    # Keep the initial global weights fixed for the FedProx penalty.
    global_params = [p.detach().clone() for p in model.parameters()] if proximal_mu > 0 else None

    criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * len(trainloader))

    model.train()
    # Weight batch losses by recording count.
    running_loss = 0.0
    num_samples = 0

    for epoch in range(epochs):
        for batch in trainloader:
            embeddings, mask, labels, metadata = unpack_batch(batch, device)

            outputs = model(embeddings, mask=mask, metadata=metadata)
            ce_loss = criterion(outputs, labels)
            loss = ce_loss

            # FedProx proximal term (Li et al., 2020): (mu/2) * ||w - w_global||^2,
            # squared as in the paper (Flower's example code omits the square).
            if proximal_mu > 0:
                proximal_term = 0.0
                for local_weights, global_weights in zip(model.parameters(), global_params):
                    proximal_term += (local_weights - global_weights).pow(2).sum()
                loss = loss + (proximal_mu / 2) * proximal_term

            optimizer.zero_grad()
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            scheduler.step()
            # Exclude the proximal penalty when comparing training loss across strategies.
            running_loss += ce_loss.item() * labels.size(0)
            num_samples += labels.size(0)

    avg_trainloss = running_loss / num_samples if num_samples > 0 else 0.0
    return avg_trainloss


def compute_gradients(model, trainloader, device):
    """Average local loss gradients over the training set for the FedOcw weight optimization."""
    model.to(device)
    model.eval()  # gradient at the final weights, without dropout noise
    criterion = torch.nn.CrossEntropyLoss()

    model.zero_grad()
    num_batches = 0

    for batch in trainloader:
        embeddings, mask, labels, metadata = unpack_batch(batch, device)

        outputs = model(embeddings, mask=mask, metadata=metadata)
        loss = criterion(outputs, labels)
        loss.backward()
        num_batches += 1

    divisor = max(num_batches, 1)
    gradients = OrderedDict(
        (name, (param.grad / divisor).detach().cpu().clone() if param.grad is not None else torch.zeros_like(param).cpu())
        for name, param in model.named_parameters()
    )
    model.zero_grad()
    return gradients


def test(net, testloader, device):
    """Evaluate the classifier on cached embeddings."""
    net.to(device)
    net.eval()  # Switch to eval mode (disables dropout)
    # Weight local losses by recording count for aggregation.
    criterion = torch.nn.CrossEntropyLoss(reduction="sum")
    correct, loss = 0, 0.0
    total = 0

    with torch.no_grad():
        for batch in testloader:
            embeddings, mask, labels, metadata = unpack_batch(batch, device)

            outputs = net(embeddings, mask=mask, metadata=metadata)
            loss += criterion(outputs, labels).item()
            correct += (torch.max(outputs.data, 1)[1] == labels).sum().item()
            total += labels.size(0)

    accuracy = correct / total if total > 0 else 0.0
    loss = loss / total if total > 0 else 0.0
    return loss, accuracy
