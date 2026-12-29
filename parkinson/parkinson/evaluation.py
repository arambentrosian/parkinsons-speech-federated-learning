"""Shared HC/PD evaluation: recording- and speaker-level binary metrics.

Used by centralized training, the federated server (from summed confusion
counts) and the offline federated checkpoint evaluator, so every environment
reports exactly the same metric definitions. PD (label 1) is the positive
class; recall = sensitivity, specificity = HC recall.

Speaker-level predictions average P(PD) over a speaker's recordings and
threshold at 0.5 - the same decision rule as recording level (argmax of the
two logits).
"""

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import SequentialSampler

from parkinson.metrics import confusion_counts, metrics_from_counts, speaker_level, _div

COUNT_KEYS = ("tp", "tn", "fp", "fn")


def unpack_batch(batch, device):
    """(embeddings, mask, labels, metadata-or-None) moved to `device`."""
    embeddings, mask, labels, metadata = batch
    metadata = metadata.to(device) if metadata is not None else None
    return embeddings.to(device), mask.to(device), labels.to(device), metadata


def predict(model, loader, device) -> dict:
    """Run `model` over `loader` (must not be shuffled, so outputs stay
    aligned with loader.dataset.speaker_ids). Loss is the mean CrossEntropy
    per recording, matching task.test()."""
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
    """Loss plus recording- and speaker-level metrics for an unshuffled
    loader whose dataset carries `speaker_ids`."""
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
    """Flat confusion counts (rec_tp, ..., spk_fn) from evaluate_loader()'s
    output - what a federated client reports so the server can sum them into
    exact pooled metrics without seeing any per-sample prediction."""
    flat = {}
    for level, prefix in (("recording", "rec"), ("speaker", "spk")):
        (tn, fp), (fn, tp) = result[level]["confusion_matrix"]
        for key, value in zip(COUNT_KEYS, (tp, tn, fp, fn)):
            flat[f"{prefix}_{key}"] = int(value)
    return flat


def main_result(step: str, best: int, train_loss: float, eval_loss: float, eval_acc: float, test: dict | None) -> dict:
    """A run's headline numbers: training loss, eval loss and eval accuracy
    (validation set) of the selected round/epoch - highest eval accuracy,
    ties -> lowest eval loss - plus that model's accuracy on the held-out
    test set (recording level, like eval_acc). `step` is "round" or "epoch"."""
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


def write_main_result(f, main: dict, step: str) -> None:
    """The main-result block of results.txt."""
    f.write("\n=== Main result ===\n")
    f.write(f"Best {step}: {main[f'best_{step}']} (highest eval_acc, ties -> lowest eval_loss)\n")
    f.write(
        f"  train_loss={main['train_loss']:.4f}, eval_loss={main['eval_loss']:.4f}, "
        f"eval_acc={main['eval_acc']:.4f}\n"
    )
    if main["test_acc"] is None:
        f.write("Test accuracy of the best model: n/a\n")
    else:
        f.write(
            f"Test accuracy of the best model: {main['test_acc']:.4f} "
            f"(n={main['test_recordings']} recordings, test loss {main['test_loss']:.4f})\n"
        )


def main_result_per_site(step: str, best: int, train_loss: float, site_eval: dict, site_test: dict) -> dict:
    """Cross-site headline numbers: the selected round/epoch (highest MEAN
    eval accuracy over the hospitals, ties -> lowest mean eval loss), its
    training loss, and per hospital its eval loss/accuracy and the selected
    model's test accuracy. `site_eval`: {site: {"eval_loss", "eval_acc"}};
    `site_test`: {site: evaluate_loader()-style result}."""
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


def write_main_result_per_site(f, main: dict, step: str) -> None:
    """The main-result block of a cross-site results.txt."""
    f.write("\n=== Main result ===\n")
    f.write(f"Best {step}: {main[f'best_{step}']} (highest mean eval_acc over sites, ties -> lowest mean eval_loss)\n")
    f.write(
        f"  train_loss={main['train_loss']:.4f}, mean eval_loss={main['eval_loss']:.4f}, "
        f"mean eval_acc={main['eval_acc']:.4f}\n"
    )
    for site, m in main["per_site"].items():
        test = "n/a" if m["test_acc"] is None else (
            f"{m['test_acc']:.4f} (n={m['test_recordings']} recordings, test loss {m['test_loss']:.4f})"
        )
        f.write(f"  {site}: eval_loss={m['eval_loss']:.4f}, eval_acc={m['eval_acc']:.4f} | "
                f"test accuracy of the best model: {test}\n")
