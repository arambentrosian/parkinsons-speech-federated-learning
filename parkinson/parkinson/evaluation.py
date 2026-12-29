"""Recording and speaker metrics for HC (0) and PD (1).

Each speaker's score is the mean PD probability across their recordings.
Sensitivity measures PD recall and specificity measures HC recall."""

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import SequentialSampler

# Keep existing imports of the report writers working.
from parkinson.metrics import confusion_counts, metrics_from_counts, speaker_level
from parkinson.reporting import (
    write_main_result as write_main_result,
    write_main_result_per_site as write_main_result_per_site,
)

COUNT_KEYS = ("tp", "tn", "fp", "fn")


def unpack_batch(batch, device):
    """(embeddings, mask, labels, metadata-or-None) moved to `device`."""
    embeddings, mask, labels, metadata = batch
    metadata = metadata.to(device) if metadata is not None else None
    return embeddings.to(device), mask.to(device), labels.to(device), metadata


def predict(model, loader, device) -> dict:
    """Predict in dataset order to align scores with speaker IDs. Loss is averaged per recording."""
    if not isinstance(loader.sampler, SequentialSampler):
        raise ValueError("predict() needs an unshuffled loader to keep speaker alignment")
    model.to(device)
    model.eval()
    criterion = torch.nn.CrossEntropyLoss(reduction="sum")
    total_loss, probs, labels = 0.0, [], []
    with torch.no_grad():
        for batch in loader:
            embeddings, mask, y, metadata = unpack_batch(batch, device)
            logits = model(embeddings, mask=mask, metadata=metadata)
            total_loss += criterion(logits, y).item()
            probs.extend(torch.softmax(logits, dim=1)[:, 1].cpu().tolist())
            labels.extend(y.cpu().tolist())
    return {
        "loss": total_loss / len(labels) if labels else 0.0,
        "probs": np.asarray(probs, dtype=np.float64),
        "labels": np.asarray(labels, dtype=np.int64),
    }


def binary_metrics(labels, probs) -> dict:
    labels, probs = np.asarray(labels), np.asarray(probs)
    preds = (probs > 0.5).astype(np.int64)
    out = metrics_from_counts(**confusion_counts(labels, preds))
    out["roc_auc"] = float(roc_auc_score(labels, probs)) if len(set(labels.tolist())) == 2 else None
    return out


def evaluate_loader(model, loader, device) -> dict:
    """Compute loss and both levels of metrics from an unshuffled loader."""
    out = predict(model, loader, device)
    speaker_ids = loader.dataset.speaker_ids
    if speaker_ids is None or len(speaker_ids) != len(out["labels"]):
        raise ValueError("loader.dataset.speaker_ids missing or misaligned")
    spk_labels, spk_probs, _ = speaker_level(out["labels"], out["probs"], speaker_ids)
    return {
        "loss": out["loss"],
        "recording": binary_metrics(out["labels"], out["probs"]),
        "speaker": binary_metrics(spk_labels, spk_probs),
        "_raw": {
            "labels": out["labels"].tolist(),
            "probs": out["probs"].tolist(),
            "speaker_ids": list(speaker_ids),
        },
    }


def count_metrics(result: dict) -> dict:
    """Flatten confusion counts for server aggregation without transmitting individual predictions."""
    flat = {}
    for level, prefix in (("recording", "rec"), ("speaker", "spk")):
        (tn, fp), (fn, tp) = result[level]["confusion_matrix"]
        for key, value in zip(COUNT_KEYS, (tp, tn, fp, fn)):
            flat[f"{prefix}_{key}"] = int(value)
    return flat


def main_result(step: str, best: int, train_loss: float, eval_loss: float, eval_acc: float, test: dict | None) -> dict:
    """Summarize the selected epoch or round and its held-out recording accuracy."""
    rec = (test or {}).get("recording")
    return {
        f"best_{step}": best,
        "train_loss": train_loss,
        "eval_loss": eval_loss,
        "eval_acc": eval_acc,
        "test_acc": rec["accuracy"] if rec else None,
        "test_loss": (test or {}).get("loss"),
        "test_recordings": rec["n"] if rec else None,
    }


def main_result_per_site(step: str, best: int, train_loss: float, site_eval: dict, site_test: dict) -> dict:
    """Report the selected step and each site's validation and test results."""
    per_site = {}
    for site, ev in site_eval.items():
        rec = (site_test.get(site) or {}).get("recording")
        per_site[site] = {
            "eval_loss": ev["eval_loss"],
            "eval_acc": ev["eval_acc"],
            "test_acc": rec["accuracy"] if rec else None,
            "test_loss": (site_test.get(site) or {}).get("loss"),
            "test_recordings": rec["n"] if rec else None,
        }
    return {
        f"best_{step}": best,
        "train_loss": train_loss,
        "eval_loss": sum(v["eval_loss"] for v in per_site.values()) / len(per_site),
        "eval_acc": sum(v["eval_acc"] for v in per_site.values()) / len(per_site),
        "per_site": per_site,
    }
