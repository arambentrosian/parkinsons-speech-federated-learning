"""parkinson: A Flower / PyTorch app."""

import json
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

from parkinson.evaluation import unpack_batch
from parkinson.metadata import (
    METADATA_EMBED_DIM,
    METADATA_INPUT_DIM,
    attach_metadata,
    complete_metadata_indices,
    metadata_for_split,
)

from parkinson.paths import DATA_ROOT, ALIAS_FILE
from parkinson.splits import (
    PROTOCOL_CLIENTS, group_train_test_split,
    get_speaker_partitions,
    make_splits,
    get_client_partition,
    client_splits,
    pooled_client_splits,
    deal_speakers,
    regrouped_client_splits,
)

LOCAL_FILES_ONLY = False
ITALIAN_DATASET_PATH = os.path.join(DATA_ROOT, "dataset", "test")
NEUROVOZ_PATH = os.path.join(DATA_ROOT, "neurovoz_v3")

EMBEDDING_TARGET_SR = 16000
EMBEDDING_MAX_SAMPLES = 160000  # 10s cap, bounds per-sample compute/memory

# Bottleneck rate used to homogenize every clip's resampling history (see
# _resample_uniform). Deliberately not equal to EMBEDDING_TARGET_SR or to any
# native rate in these datasets (16000, 44100), so the down/up-sample through
# it is never a no-op for any clip.
RESAMPLE_BOTTLENECK_SR = 12000

# Target RMS for per-clip loudness normalization (see _normalize_loudness).
# Roughly the mean RMS observed across both classes in the italian corpus.
LOUDNESS_TARGET_RMS = 0.05
LOUDNESS_MAX_GAIN = 10.0


def set_seed(seed: int) -> None:
    """Fix random/numpy/torch RNGs for reproducible runs.

    Nothing seeded this before, so model init (server) and DataLoader
    shuffling/dropout (client) differed every run - on the italian dataset
    this alone swung best eval_acc by ~20 points between otherwise-identical
    runs, on top of the recording-condition confound (see _normalize_loudness).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _normalize_loudness(array: np.ndarray, target_rms: float = LOUDNESS_TARGET_RMS) -> np.ndarray:
    """RMS-normalize a waveform so per-recording loudness can't act as a
    classification shortcut.

    The italian dataset's HC and PD clips were captured under different
    recording conditions (a trivial classifier fed only sample-rate/loudness/
    duration/peak - no audio understanding at all - hits ~81% test accuracy
    on the same split used for training). Normalizing loudness removes the
    RMS/peak part of that confound. Gain is capped so near-silent clips
    don't get amplified into pure noise.
    """
    rms = float(np.sqrt(np.mean(array.astype(np.float64) ** 2)))
    if rms < 1e-8:
        return array
    gain = min(target_rms / rms, LOUDNESS_MAX_GAIN)
    return (array * gain).astype(array.dtype)


def _resample_uniform(array: np.ndarray, native_sr: int) -> np.ndarray:
    """Resample to EMBEDDING_TARGET_SR via a fixed bottleneck rate, so every
    clip goes through the exact same two real (non-no-op) resampling filters
    regardless of its native sample rate.

    Naively resampling "only if native_sr != EMBEDDING_TARGET_SR" is itself a
    confound here: clips natively at 16kHz would pass through untouched while
    clips natively at 44.1kHz would carry librosa's anti-aliasing filter
    fingerprint - and in the italian dataset that native-rate split correlates
    strongly with the label (HC is ~all 16kHz; a third of PD is 44.1kHz), so a
    model can trivially key on "was this clip filtered" instead of pathology.
    Routing everything through the same non-trivial bottleneck resample
    removes that shortcut by making the filtering history identical for all
    clips (native_sr != RESAMPLE_BOTTLENECK_SR != EMBEDDING_TARGET_SR always,
    for every native rate seen in these datasets).
    """
    array = librosa.resample(array, orig_sr=native_sr, target_sr=RESAMPLE_BOTTLENECK_SR)
    return librosa.resample(array, orig_sr=RESAMPLE_BOTTLENECK_SR, target_sr=EMBEDDING_TARGET_SR)


# ---------------------------------------------------------------------------
# Dataset loading. Each loader returns a Dataset with "audio", "label"
# (ClassLabel: HC/PD) and "speaker_id" columns, so the partitioning/splitting
# code below is the same regardless of which dataset is selected.
# ---------------------------------------------------------------------------

_raw_datasets: dict = {}


# Matches the patient identifier embedded in every italian-dataset filename:
# <task-code><8-char anonymized name><2-digit birth year><gender letter><date><time>.wav,
# (the 2 digits are the birth year, not the age: checked against the ItalianPVS
# metadata tables, where age == recording year - (1900 + these digits) +-1 for
# every matched speaker - see metadata._load_italian_metadata),
# The task-code prefix (B1, B2, PR1, VU2, ...) varies per recording and is
# excluded from the match on purpose, so recordings of the same patient
# collapse to the same id regardless of which task produced them. The 8-char
# name block is occasionally corrupted with a literal space or underscore in
# place of a letter in the source data - that's still matched (and stays
# consistent per patient) since it's the fixed-width name/age/gender shape
# that's being anchored on, not the exact characters.
_ITALIAN_SPEAKER_ID_RE = re.compile(r"([A-Za-z _]{8}\d{2}[MF])\d+\.wav$", re.IGNORECASE)


# Same person, different ids: the 2016 session spelled some names with the
# name/surname interleave reversed, and a few files carry typos (a wrong birth
# year, a corrupted name block, a broken pattern falling back to the raw
# filename). Each alias was confirmed against the ItalianPVS metadata (same
# name, surname initial, sex, cohort and age). Without this, one person's
# recordings could land in both train and test, or on two FL clients.
def load_aliases(path):
    """Keep the original corrections private. Never silently split a known speaker."""
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as file:
        mapping = json.load(file)
    if not isinstance(mapping, dict) or not mapping or not all(
        isinstance(k, str) and isinstance(v, str) and k and v for k, v in mapping.items()
    ):
        raise ValueError("Expected a non-empty speaker alias mapping")
    return mapping


_ITALIAN_SPEAKER_ALIASES = load_aliases(ALIAS_FILE)


def _italian_speaker_id(filename: str) -> str:
    """Return the patient id parsed out of an italian-dataset filename, or
    the filename itself if it doesn't match the expected format (a couple of
    files in this dataset have typos breaking the pattern - falling back to
    the filename just means that one clip is treated as its own speaker,
    same as every clip was before this parsing existed). Known aliases of
    the same person are then collapsed (_ITALIAN_SPEAKER_ALIASES)."""
    if _ITALIAN_SPEAKER_ALIASES is None:
        raise FileNotFoundError("Italian data requires a private alias map. See docs/setup.md")
    match = _ITALIAN_SPEAKER_ID_RE.search(filename)
    speaker_id = match.group(1).lower() if match else filename
    return _ITALIAN_SPEAKER_ALIASES.get(speaker_id, speaker_id)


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

    # Same patient can contribute multiple recordings. "ID" is only unique
    # within its own HC/PD csv, so prefix with the group for a dataset-wide
    # unique speaker id (keeps a speaker's recordings on one side of any
    # train/test split, avoiding speaker leakage).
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
    """Lazily load and cache the dataset selected by `dataset_name`.

    With use_metadata=True the same dataset is returned with "age"/"sex"
    columns appended (see metadata.attach_metadata) - row order, and so every
    split/partition derived from it, is identical to the audio-only one.

    complete_metadata_only=True (the E0/E3 experiment cohort, see
    experiment_cohort) drops speakers lacking age or sex - for E0 as well as
    E3, so both experiments use exactly the same speakers and splits. E0
    still gets no age/sex columns.
    """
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
    """Whether a run belongs to the E0/E3 experiment protocol (validation
    split and/or metadata), which uses the complete-metadata cohort. The
    legacy protocol (no metadata, no validation split) keeps the full dataset."""
    return bool(use_metadata) or val_size > 0


# ---------------------------------------------------------------------------
# Audio backbone. Two families are supported - wav2vec2 (raw-waveform SSL/ASR
# checkpoints) and whisper (log-mel encoder-decoder checkpoints, encoder only
# used here) - selected by `model_name` via _backbone_family(). Feature
# extractor / model / dims are cached per `model_name` so a process only ever
# loads a given checkpoint once, even though `dataset`+`model-name`
# combinations are selected at run time.
# ---------------------------------------------------------------------------

_feature_extractors: dict = {}
_base_models: dict = {}
_model_dims: dict = {}


def _backbone_family(model_name: str) -> str:
    """Return "whisper" or "wav2vec2" depending on which architecture-specific
    handling `model_name` needs (config field names, encoder extraction,
    feature-extractor output format - see get_model_dims/get_base_model/
    _extract_embeddings)."""
    return "whisper" if "whisper" in model_name.lower() else "wav2vec2"


def get_processor(model_name: str):
    """Lazily load and cache the feature extractor for `model_name`.

    AutoFeatureExtractor (not AutoProcessor) is used deliberately: it works
    for an ASR checkpoint like whisper-small (which also ships a tokenizer)
    and for a plain SSL checkpoint like wav2vec2-xls-r-300m (which has no
    tokenizer at all, so AutoProcessor.from_pretrained would fail on it)
    alike - it resolves to the right feature-extractor class (Wav2Vec2FeatureExtractor,
    WhisperFeatureExtractor, ...) either way.
    """
    if model_name not in _feature_extractors:
        print(f"Loading feature extractor for {model_name}...")
        _feature_extractors[model_name] = AutoFeatureExtractor.from_pretrained(
            model_name, local_files_only=LOCAL_FILES_ONLY
        )
    return _feature_extractors[model_name]


def get_base_model(model_name: str):
    """Lazily load and cache the frozen base backbone model for `model_name`.

    wav2vec2 checkpoints load as encoder-only models directly. Whisper
    checkpoints load as a full encoder-decoder WhisperModel; only the encoder
    is ever used for embedding extraction here, so `.get_encoder()` discards
    the (unused) decoder.
    """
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
    """Return (hidden_size, num_hidden_states) for `model_name`.

    num_hidden_states = encoder layers + 1 (the embedding-layer output), i.e.
    len(outputs.hidden_states) with output_hidden_states=True. Net's learned
    layer-weighting needs exactly this many weights, and it varies by
    backbone (13 for whisper-small, 25 for wav2vec2-xls-r-300m). wav2vec2's
    config exposes this as `hidden_size`/`num_hidden_layers`; whisper's
    config uses `d_model`/`encoder_layers` instead (it also has separate
    decoder_* fields, which are irrelevant since only the encoder is used).
    """
    if model_name not in _model_dims:
        config = AutoConfig.from_pretrained(model_name, local_files_only=LOCAL_FILES_ONLY)
        if _backbone_family(model_name) == "whisper":
            _model_dims[model_name] = (config.d_model, config.encoder_layers + 1)
        else:
            _model_dims[model_name] = (config.hidden_size, config.num_hidden_layers + 1)
    return _model_dims[model_name]


class AttentionPooling(nn.Module):
    """Attention-based pooling to capture important temporal patterns."""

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
    """Model for Parkinson's disease classification using audio (HC vs PD).

    Sized for whichever backbone is selected via `hidden_size` /
    `num_hidden_states` (see get_model_dims), so the same architecture works
    for whisper-small (768-dim, 13 hidden states) and wav2vec2-xls-r-300m
    (1024-dim, 25 hidden states) alike.

    use_metadata=False is the audio-only baseline (E0), unchanged. With
    use_metadata=True (E3) a small metadata encoder embeds the encoded
    age/sex vector (metadata.encode_metadata) and its output is concatenated
    to the pooled audio embedding before fc1 (late fusion); fc1 is the only
    existing layer that changes, and only in input width.
    """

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

        # Learned softmax weighting over the backbone's hidden-state layers
        # (embedding output + every transformer block). Both wav2vec2 (masked
        # speech prediction) and whisper (ASR) are trained on tasks whose
        # final layers tend to specialize toward increasingly linguistic/
        # phonetic content, discarding paralinguistic detail - pitch,
        # breathiness, tremor - that voice-pathology signal actually lives
        # in. Zero-init gives a
        # uniform starting blend across layers; backprop then learns which
        # layers matter for this task instead of hardcoding "last layer".
        self.layer_weights = nn.Parameter(torch.zeros(num_hidden_states))

        self.attention_pool = AttentionPooling(hidden_size=hidden_size)

        # attention + mean + std pooling, concatenated, then normalized. The
        # pooled backbone features are unnormalized with a few large outlier
        # dimensions; feeding them raw into fc1 let AdamW push 92-100% of
        # fc1's ReLU units permanently negative ("dead") within epoch 1 - and
        # all of them in centralized Spanish Whisper E0, which then predicted
        # one class for everything. LayerNorm keeps fc1's inputs on a stable
        # scale. It consumes no RNG, so every other layer's init is unchanged.
        self.audio_norm = nn.LayerNorm(hidden_size * 3)
        self.fc1 = nn.Linear(hidden_size * 3, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 64)
        self.fc4 = nn.Linear(64, 2)  # 2 classes: HC and PD
        self.dropout = nn.Dropout(0.5)

        # Built only after every baseline layer, so the baseline layers'
        # initial weights (and the RNG they consume) are identical between
        # E0 and E3 at the same seed. fc1's audio columns are copied from the
        # baseline-initialized fc1, so E3 starts from exactly E0's audio
        # pathway plus freshly initialized metadata columns.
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
        # x: (batch, num_hidden_states, seq_len, hidden_size) cached
        #    multi-layer embeddings, or (batch, seq_len, hidden_size)
        # mask: (batch, seq_len), True = real (non-padded) frame
        if x.dim() == 4:
            layer_weights = F.softmax(self.layer_weights, dim=0)
            x = torch.einsum("l,blsh->bsh", layer_weights, x)  # (batch, seq_len, hidden_size)

        # Compute multiple pooling strategies, excluding padded frames so
        # batch-induced padding doesn't leak into the pooled representation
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


# In-memory cache of precomputed backbone embeddings, keyed by
# (dataset_name, model_name, partition_id, num_partitions, split). The
# backbone is fully frozen, so its output for a given clip never changes -
# recomputing it every epoch/round is pure waste. This cache makes that
# forward pass run exactly once per sample for the lifetime of the process.
_embedding_cache: dict = {}


def _forward_batch_wav2vec2(arrays, processor, base_model, device):
    """Run one batch through a frozen wav2vec2 encoder.

    Returns (all_layers, feature_mask): all_layers is
    (num_hidden_states, batch, seq_len, hidden_size); feature_mask is
    (batch, seq_len), True = real (non-padded) frame.
    """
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
    # wav2vec2's conv feature extractor downsamples raw samples to frames at
    # a rate that depends on the model, so the raw-sample attention_mask has
    # to be projected into that same downsampled frame space.
    feature_mask = base_model._get_feature_vector_attention_mask(all_layers.shape[2], attention_mask)
    return all_layers, feature_mask


def _forward_batch_whisper(arrays, processor, base_model, device):
    """Run one batch through a frozen whisper encoder.

    WhisperFeatureExtractor pads/truncates every clip to a fixed 30s
    (3000 mel-frame) window regardless of actual length, unlike wav2vec2's
    variable-length raw-waveform padding. Clips here are already capped at
    EMBEDDING_MAX_SAMPLES (10s), so most of that window is padding, and the
    padding fraction varies by clip duration - since this codebase already
    goes out of its way to remove duration/loudness confounds (see
    _normalize_loudness/_resample_uniform), that padding is excluded from
    pooling via feature_mask below rather than left to dilute the pooled
    embedding by a duration-dependent amount.

    Returns (all_layers, feature_mask) in the same shapes as
    _forward_batch_wav2vec2.
    """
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
    # Whisper's encoder halves the time dimension via a fixed stride-2 conv
    # (3000 mel frames -> 1500 encoder states, true for every whisper
    # checkpoint size) - downsample the mel-frame mask the same way so it
    # lines up with all_layers' seq_len.
    feature_mask = mel_mask[:, ::2][:, : all_layers.shape[2]].bool()
    return all_layers, feature_mask


_BATCH_FORWARD_FNS = {
    "whisper": _forward_batch_whisper,
    "wav2vec2": _forward_batch_wav2vec2,
}


def _extract_embeddings(dataset: Dataset, model_name: str, device, batch_size: int = 8):
    """Run the frozen backbone once per sample in `dataset`.

    Samples are mini-batched purely for GPU throughput during extraction; the
    per-batch padding used to run that batch is trimmed away immediately
    afterward using the model's real feature-level attention mask, so each
    cached embedding holds only genuine (non-padded) frames and is safe to
    reuse in any future batch grouping.

    Every hidden-state layer (not just the last) is cached - stacked as
    (num_hidden_states, seq_len, hidden_size) - so Net's learned per-layer
    weighting has all of them available without re-running the backbone.
    Cached in float16 purely to bound cache memory (num_hidden_states is a
    ~13x-25x multiplier over caching a single layer); it's upcast to float32
    before any compute happens, in embedding_collate_fn.
    """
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
    """Wraps precomputed (embedding, label[, metadata]) items for a DataLoader.

    `metadata` (optional) is a list of encoded age/sex vectors aligned
    index-for-index with `embeddings` (both come from the same split rows in
    order), so each item carries its own metadata through any shuffling.
    `speaker_ids` is kept for speaker-level evaluation only - it is never
    returned as a model input.
    """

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
    """Pad variable-length cached embeddings into a batch, with a real mask.

    Each cached embedding is (num_hidden_states, seq_len, hidden_size),
    float16. Padded/batched here as float32 - the precision compute actually
    runs in - so the float16 cache never leaks into the classifier's math.
    """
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
    """DataLoader over cached backbone embeddings for `split` (+ encoded
    age/sex when use_metadata)."""
    embeddings, labels = get_cached_embeddings(split, model_name, device, cache_key=cache_key)
    metadata = metadata_for_split(split) if use_metadata else None
    return DataLoader(
        EmbeddingDataset(embeddings, labels, metadata=metadata, speaker_ids=list(split["speaker_id"])),
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=embedding_collate_fn,
    )


def parse_sites(dataset_name: str) -> list:
    """Datasets named by `dataset_name`: one name for a single-dataset run, or
    a comma-separated list (e.g. "italian,spanish") for a cross-site run,
    where each dataset is one hospital."""
    return [name.strip() for name in dataset_name.split(",")]


def load_site_splits(site: str, use_metadata: bool = False, val_size: float = 0.125) -> dict:
    """One hospital's {"train", "val", "test"} splits in a cross-site run:
    its whole complete-metadata cohort, split exactly as in the
    single-dataset E0/E3 runs (the union of its 2 federated clients' splits),
    so cross-site results are evaluated on the same speakers."""
    dataset = get_dataset(site, use_metadata=use_metadata, complete_metadata_only=True)
    return pooled_client_splits(dataset, 2, val_size=val_size)


def load_client_splits(dataset_name: str, partition_id: int, num_partitions: int, use_metadata: bool = False, val_size: float = 0.0) -> dict:
    """This client's {"train", "val", "test"} Dataset splits.

    Cross-site runs (dataset_name lists several datasets) give client i the
    whole of dataset i (see load_site_splits); otherwise the dataset is
    partitioned across the clients by speaker. E0/E3 runs (val_size > 0) with
    a number of clients other than PROTOCOL_CLIENTS regroup the protocol's
    speakers (regrouped_client_splits); the legacy protocol is unchanged."""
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
    """Load a client's partition of `dataset_name`, as cached `model_name` embeddings.

    Returns (trainloader, valloader, testloader). With val_size == 0 (legacy
    protocol) there is no validation split and valloader is the testloader.
    """
    splits = load_client_splits(dataset_name, partition_id, num_partitions, use_metadata, val_size)

    # Cache keys are unchanged for the legacy protocol; the val protocol's
    # train split is smaller, so it gets its own key.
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
    """Train the model on the training set (precomputed, cached backbone embeddings)."""
    model.to(device)

    # Snapshot of the global weights just received from the server, used
    # below for the FedProx proximal term (mu/2) * ||w - w_global||^2.
    global_params = [p.detach().clone() for p in model.parameters()] if proximal_mu > 0 else None

    # Use label smoothing to prevent overconfidence
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    # Learning rate scheduler for better convergence
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * len(trainloader))

    model.train()
    # Reported train_loss = mean loss per training recording (not per batch),
    # so it is defined exactly as in centralized training.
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

            # Gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            scheduler.step()
            # Reported loss excludes the proximal penalty, so train_loss means
            # the same thing for every strategy and for centralized training.
            running_loss += ce_loss.item() * labels.size(0)
            num_samples += labels.size(0)

    avg_trainloss = running_loss / num_samples if num_samples > 0 else 0.0
    return avg_trainloss


def compute_gradients(model, trainloader, device):
    """Compute the gradient of the local loss at the current model weights
    (pre-cached backbone embeddings).

    Required by the FedOcw strategy, which needs ∇l_m(θ_m) — the gradient of
    each client's local loss evaluated at its final local model — to solve
    its per-client aggregation-weight QP. Averaged over the full trainloader
    so it approximates the gradient of the client's true local loss.
    """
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
    """Validate the model on the test set (pre-cached backbone embeddings)."""
    net.to(device)
    net.eval()  # Switch to eval mode (disables dropout)
    # Loss = mean per recording (summed, then / total), so the server's
    # num-examples-weighted average equals the loss over all clients' data.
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
