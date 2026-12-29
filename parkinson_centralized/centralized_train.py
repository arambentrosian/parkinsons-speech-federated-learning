"""Centralized (non-federated) training baseline for HC vs PD classification.

Reuses the exact model/data pipeline from the federated app (`parkinson.task`):
same frozen backbone + Net classifier head, same speaker-grouped train/test
split, same cached-embedding extraction. The only difference from a federated
client is that here the model trains on the *entire* dataset in one process
instead of a per-client partition, with a single persistent optimizer across
all epochs (federated local training resets the optimizer every round; a
centralized run has no rounds, so it doesn't).

Usage (run from this directory, with its venv active):
    python centralized_train.py --dataset italian --model-name facebook/wav2vec2-xls-r-300m
    python centralized_train.py --dataset spanish --model-name openai/whisper-small

Metadata-aware experiments (E0 = audio only, E3 = audio + age + sex), with a
speaker-grouped validation split for model selection (see run_experiments.sh):
    python centralized_train.py --dataset spanish --model-name openai/whisper-small \
        --val-size 0.125 --seed 42                  # E0
    python centralized_train.py --dataset spanish --model-name openai/whisper-small \
        --val-size 0.125 --seed 42 --use-metadata   # E3
These use the union of the --num-clients federated clients' train/val/test
splits (parkinson.task.pooled_client_splits), so centralized and federated
runs train, select and test on exactly the same speakers.
Without --use-metadata / --val-size the original baseline behaviour and
outputs are unchanged.

Defaults are chosen to match the federated run-config in ../parkinson/pyproject.toml
(lr, early-stopping-patience, batch size, train/test split, seed) so results are
directly comparable - see parse_args() below for the exact mapping.
"""

import argparse
import csv
import json
import os
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support
from torch.utils.data import DataLoader

from parkinson.evaluation import (evaluate_loader, main_result, main_result_per_site, unpack_batch, write_main_result,
                                  write_main_result_per_site)
from parkinson.metadata import METADATA_SPEC, describe_splits
from parkinson.task import (
    EmbeddingDataset,
    Net,
    build_loader,
    embedding_collate_fn,
    get_cached_embeddings,
    get_dataset,
    get_model_dims,
    group_train_test_split,
    load_site_splits,
    parse_sites,
    pooled_client_splits,
    set_seed,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Centralized HC vs PD training")
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="italian, spanish (alias: neurovoz), or a comma-separated list for a cross-site run (e.g. italian,spanish)",
    )
    parser.add_argument(
        "--init-from",
        type=str,
        default=None,
        help="Start from this checkpoint's weights (e.g. a federated cross-site best_model.pt) instead of a fresh "
        "model: local fine-tuning. Same training, selection and early stopping as any other run.",
    )
    parser.add_argument(
        "--results-folder",
        type=str,
        default="Centralized",
        help="E0/E3 protocol outputs go to <out-dir>/experiments/<results-folder>/<run_name>/ "
        "(cross-site runs: CrossSite/<Strategy>)",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        required=True,
        choices=["facebook/wav2vec2-xls-r-300m", "openai/whisper-small"],
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help=(
            "Total training epochs (no per-round resets). Matches federated's "
            "num-server-rounds=50; note federated also runs local-epochs=2 local "
            "passes per round before re-aggregating, which a continuous centralized "
            "run has no equivalent of, so this is the closest single-number parity, "
            "not an exact equivalence."
        ),
    )
    parser.add_argument("--lr", type=float, default=0.0007, help="Matches federated's lr")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="Matches the per-client DataLoader batch size hardcoded in parkinson.task.load_data",
    )
    parser.add_argument(
        "--test-size", type=float, default=0.2, help="Legacy protocol only: speaker-grouped, stratified by label (same default as federated)"
    )
    parser.add_argument("--seed", type=int, default=42, help="Matches federated's set_seed(42)")
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=20,
        help="Stop if eval_acc hasn't improved for this many epochs (0 disables). Matches federated's early-stopping-patience",
    )
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument(
        "--use-metadata",
        action="store_true",
        help="E3: fuse encoded age + sex with the audio embedding (default: E0, audio only)",
    )
    parser.add_argument(
        "--val-size",
        type=float,
        default=0.0,
        help=(
            "Fraction of TRAIN speakers held out (speaker-grouped, stratified) as a validation split "
            "for early stopping / best-epoch selection. 0 = original protocol (selection on test)."
        ),
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        default=None,
        help=(
            "Seed for the legacy train/test speaker split (default: --seed, as before). Not used by the E0/E3 "
            "protocol, whose splits are the federated clients' (fixed seed 42)."
        ),
    )
    parser.add_argument(
        "--num-clients",
        type=int,
        default=2,
        help="E0/E3 protocol: pool the splits of this many federated clients (matches the 2-client federation)",
    )
    return parser.parse_args()


def evaluate(model, loader, device):
    """Loss/accuracy plus per-class precision/recall, matching test_fn's loss/
    accuracy semantics in parkinson.task but also returning predictions so
    per-class metrics can be computed without a second forward pass."""
    model.to(device)
    model.eval()
    # Mean loss per recording, as parkinson.task.test() (federated eval_loss).
    criterion = torch.nn.CrossEntropyLoss(reduction="sum")
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in loader:
            embeddings, mask, labels, metadata = unpack_batch(batch, device)
            outputs = model(embeddings, mask=mask, metadata=metadata)
            total_loss += criterion(outputs, labels).item()
            preds = torch.max(outputs.data, 1)[1]
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    accuracy = correct / total if total > 0 else 0.0
    loss = total_loss / total if total > 0 else 0.0
    precision, recall, _, _ = precision_recall_fscore_support(
        all_labels, all_preds, labels=[0, 1], zero_division=0
    )
    return {
        "eval_loss": loss,
        "eval_acc": accuracy,
        "hc_precision": precision[0],
        "hc_recall": recall[0],
        "pd_precision": precision[1],
        "pd_recall": recall[1],
    }


def evaluate_selection(model, select, device):
    """evaluate() on the selection split. `select` is one loader, or a dict
    {site: loader} for cross-site runs: eval_acc/eval_loss are then the mean
    over sites, so each hospital counts equally in model selection."""
    if not isinstance(select, dict):
        return evaluate(model, select, device)
    per_site = {site: evaluate(model, loader, device) for site, loader in select.items()}
    out = {
        "eval_loss": float(np.mean([m["eval_loss"] for m in per_site.values()])),
        "eval_acc": float(np.mean([m["eval_acc"] for m in per_site.values()])),
    }
    for site, m in per_site.items():
        out[f"{site}_eval_loss"] = m["eval_loss"]
        out[f"{site}_eval_acc"] = m["eval_acc"]
    return out


def concat_loader(loaders: list, batch_size: int, shuffle: bool) -> DataLoader:
    """One DataLoader over several sites' already-cached embeddings."""
    parts = [loader.dataset for loader in loaders]
    speaker_ids = [s for d in parts for s in d.speaker_ids]
    metadata = None if parts[0].metadata is None else [m for d in parts for m in d.metadata]
    return DataLoader(
        EmbeddingDataset(
            [e for d in parts for e in d.embeddings], [l for d in parts for l in d.labels],
            metadata=metadata, speaker_ids=speaker_ids,
        ),
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=embedding_collate_fn,
    )


def train_centralized(model, trainloader, testloader, epochs, lr, device, patience, tie_break_on_loss=False):
    """Train with a single persistent optimizer/scheduler across all epochs
    (unlike parkinson.task.train(), which is designed to be called fresh each
    federated round). Mirrors that function's loss/optimizer/clipping choices
    so per-batch training dynamics match the federated clients exactly.

    `testloader` is whatever split selection runs on - the validation split
    under the val protocol. tie_break_on_loss=True (val protocol) prefers the
    lower eval_loss among epochs with equal eval_acc."""
    model.to(device)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * len(trainloader))

    history = []
    best_acc, best_epoch, best_state, best_key = float("-inf"), 0, None, None
    rounds_without_improvement = 0

    for epoch in range(1, epochs + 1):
        model.train()
        # Mean loss per training recording, as parkinson.task.train().
        running_loss, num_samples = 0.0, 0
        for batch in trainloader:
            embeddings, mask, labels, metadata = unpack_batch(batch, device)

            outputs = model(embeddings, mask=mask, metadata=metadata)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            running_loss += loss.item() * labels.size(0)
            num_samples += labels.size(0)

        train_loss = running_loss / num_samples if num_samples > 0 else 0.0
        eval_metrics = evaluate_selection(model, testloader, device)
        history.append({"epoch": epoch, "train_loss": train_loss, **eval_metrics})

        print(
            f"[epoch {epoch}/{epochs}] train_loss={train_loss:.4f} "
            f"eval_loss={eval_metrics['eval_loss']:.4f} eval_acc={eval_metrics['eval_acc']:.4f}"
        )

        key = (eval_metrics["eval_acc"], -eval_metrics["eval_loss"]) if tie_break_on_loss else (eval_metrics["eval_acc"],)
        if best_state is None or key > best_key:
            best_key = key
            best_acc, best_epoch = eval_metrics["eval_acc"], epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            rounds_without_improvement = 0
        else:
            rounds_without_improvement += 1
            if patience > 0 and rounds_without_improvement >= patience:
                print(
                    f"\nEarly stopping: eval_acc hasn't improved for {rounds_without_improvement} "
                    f"epochs (best={best_acc:.4f} at epoch {best_epoch}). Stopping after epoch {epoch}/{epochs}."
                )
                break

    return history, best_state, best_epoch, best_acc


def write_results(history, args, model_tag, best_epoch, best_acc, filename):
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, "w") as f:
        f.write(f"Dataset: {args.dataset}\n")
        f.write(f"Model: {args.model_name}\n")
        f.write("Strategy: centralized (no partitioning)\n")
        rounds_run = len(history)
        stopped_early = rounds_run < args.epochs
        epochs_desc = f"{rounds_run} (early-stopped, configured max {args.epochs})" if stopped_early else f"{rounds_run}"
        f.write(f"Epochs: {epochs_desc}, batch-size: {args.batch_size}, lr: {args.lr}\n\n")
        for row in history:
            f.write(
                f"Epoch {row['epoch']}: train_loss={row['train_loss']:.4f}, "
                f"eval_loss={row['eval_loss']:.4f}, eval_acc={row['eval_acc']:.4f}, "
                f"hc_precision={row['hc_precision']:.4f}, hc_recall={row['hc_recall']:.4f}, "
                f"pd_precision={row['pd_precision']:.4f}, pd_recall={row['pd_recall']:.4f}\n"
            )
        f.write(f"\nBest eval accuracy: {best_acc:.4f} (epoch {best_epoch})\n")
    print(f"\nResults written to {filename}")


def plot_curves(history, out_dir, tag):
    epochs = [row["epoch"] for row in history]
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, [row["eval_acc"] for row in history], marker="o")
    plt.title("Evaluation Accuracy per Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.grid(True)
    plt.savefig(os.path.join(out_dir, f"{tag}_accuracy_plot.png"))
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, [row["train_loss"] for row in history], marker="o", label="Training Loss", color="blue")
    plt.plot(epochs, [row["eval_loss"] for row in history], marker="s", label="Evaluation Loss", color="red")
    plt.title("Training and Evaluation Loss per Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(out_dir, f"{tag}_loss_plot.png"))
    plt.close()


def _strip_raw(result: dict) -> dict:
    return {k: v for k, v in result.items() if k != "_raw"}


def run_experiment(args, device):
    """E0/E3 under the validation protocol: select on val, report test once.

    Outputs go to <out-dir>/experiments/<results-folder>/<run_name>/<timestamp>/
    so they never mix with the legacy baseline outputs. Cross-site runs
    (--dataset italian,spanish: pooled training) select on the mean of the
    hospitals' val accuracies and report test results per hospital;
    --init-from starts from a checkpoint (local fine-tuning).
    """
    model_tag = args.model_name.split("/")[-1]
    experiment = "E3" if args.use_metadata else "E0"
    sites = parse_sites(args.dataset)
    cross_site = len(sites) > 1
    run_name = (
        f"{'+'.join(sites)}_{model_tag}_{experiment}_central{'_ft' if args.init_from else ''}_seed{args.seed}"
    )
    out_dir = os.path.join(args.out_dir, "experiments", args.results_folder, run_name,
                           datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(out_dir, exist_ok=True)

    site_loaders = {}
    if cross_site:
        # One hospital per dataset, each with exactly its single-dataset
        # splits; training pools the hospitals' train splits.
        site_splits = {site: load_site_splits(site, args.use_metadata, args.val_size) for site in sites}
        split_report = {site: describe_splits(sp, args.use_metadata) for site, sp in site_splits.items()}
        all_speakers = [set(sp[k]["speaker_id"]) for sp in site_splits.values() for k in ("train", "val", "test")]
        assert sum(map(len, all_speakers)) == len(set().union(*all_speakers)), "speaker ids collide across sites"
        for site, sp in site_splits.items():
            prefix = (site, args.model_name, "centralized", "complete_metadata", "client_union", 2, args.val_size)
            site_loaders[site] = {
                name: build_loader(ds, args.model_name, device, prefix + (name,), args.use_metadata,
                                   args.batch_size, shuffle=(name == "train"))
                for name, ds in sp.items()
            }
            print(site, {name: len(ds) for name, ds in sp.items()})
        loaders = {
            name: concat_loader([site_loaders[s][name] for s in sites], args.batch_size, shuffle=(name == "train"))
            for name in ("train", "val", "test")
        }
        select_loader = {site: site_loaders[site]["val"] for site in sites}
    else:
        # Experiment cohort: speakers with complete age/sex metadata only, for E0
        # and E3 alike (E0 still gets no metadata input).
        dataset = get_dataset(args.dataset, use_metadata=args.use_metadata, complete_metadata_only=True)
        splits = pooled_client_splits(dataset, args.num_clients, val_size=args.val_size)
        split_report = describe_splits(splits, args.use_metadata)
        print({name: len(ds) for name, ds in splits.items() if ds is not None})

        cache_prefix = (args.dataset, args.model_name, "centralized", "complete_metadata", "client_union", args.num_clients, args.val_size)
        loaders = {
            name: build_loader(
                ds, args.model_name, device, cache_prefix + (name,), args.use_metadata,
                args.batch_size, shuffle=(name == "train"),
            )
            for name, ds in splits.items()
            if ds is not None
        }
        # Validation protocol selects on val; with --use-metadata but no val
        # split, selection falls back to test exactly like the legacy protocol.
        select_loader = loaders.get("val", loaders["test"])

    hidden_size, num_hidden_states = get_model_dims(args.model_name)
    set_seed(args.seed)
    model = Net(hidden_size=hidden_size, num_hidden_states=num_hidden_states, use_metadata=args.use_metadata)
    if args.init_from:
        checkpoint = torch.load(args.init_from, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint.get("state_dict", checkpoint))
        print(f"Initialized from {args.init_from}")
    # Re-seed after construction: E3's extra metadata layers consume RNG, and
    # this keeps the training data order identical between E0 and E3.
    set_seed(args.seed)

    history, best_state, best_epoch, best_acc = train_centralized(
        model, loaders["train"], select_loader, args.epochs, args.lr, device,
        args.early_stopping_patience, tie_break_on_loss=True,
    )
    model.load_state_dict(best_state)
    test_result = evaluate_loader(model, loaders["test"], device)
    val_result = evaluate_loader(model, loaders["val"], device) if "val" in loaders else None
    test_per_site = {site: _strip_raw(evaluate_loader(model, sl["test"], device)) for site, sl in site_loaders.items()}
    val_per_site = {site: _strip_raw(evaluate_loader(model, sl["val"], device)) for site, sl in site_loaders.items()}

    config = {
        "run_name": run_name,
        "environment": "centralized_cross_site" if cross_site else "centralized",
        "sites": sites if cross_site else None,
        "init_from": os.path.abspath(args.init_from) if args.init_from else None,
        "experiment": experiment,
        "use_metadata": args.use_metadata,
        "cohort": "complete_metadata_only",
        "dataset": args.dataset,
        "model_name": args.model_name,
        "strategy": "centralized",
        "n_clients": None,
        "seed": args.seed,
        "split": f"union of the {args.num_clients} federated clients' speaker-grouped splits",
        "split_seed": 42,
        "test_size": 0.2,
        "val_size": args.val_size,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "epochs_run": len(history),
        "early_stopping_patience": args.early_stopping_patience,
        "selection": (
            "max mean per-site val eval_acc, ties -> min mean per-site val eval_loss" if cross_site
            else "max val eval_acc, ties -> min val eval_loss" if "val" in loaders
            else "max TEST eval_acc (val-size=0: no validation split - optimistic)"
        ),
        "metadata_spec": METADATA_SPEC if args.use_metadata else None,
    }
    best_row = history[best_epoch - 1]
    test = _strip_raw(test_result)
    if cross_site:
        site_eval = {s: {"eval_loss": best_row[f"{s}_eval_loss"], "eval_acc": best_row[f"{s}_eval_acc"]} for s in sites}
        main = main_result_per_site("epoch", best_epoch, best_row["train_loss"], site_eval, test_per_site)
    else:
        main = main_result("epoch", best_epoch, best_row["train_loss"], best_row["eval_loss"], best_row["eval_acc"],
                           test)
    torch.save({"state_dict": best_state, "config": config}, os.path.join(out_dir, "best_model.pt"))
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(
            {
                **config,
                "main": main,
                "best_epoch": best_epoch,
                "best_val": _strip_raw(val_result) if val_result else None,
                "test": test,
                **({"best_val_per_site": val_per_site, "test_per_site": test_per_site} if cross_site else {}),
                "splits": split_report,
                "history": history,
            },
            f,
            indent=2,
        )
    with open(os.path.join(out_dir, "test_predictions.json"), "w") as f:
        json.dump(test_result["_raw"], f)
    with open(os.path.join(out_dir, "history.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    with open(os.path.join(out_dir, "results.txt"), "w") as f:
        for key in ("run_name", "experiment", "dataset", "model_name", "seed", "split_seed", "val_size", "lr", "epochs_run", "selection"):
            f.write(f"{key}: {config[key]}\n")
        if config["init_from"]:
            f.write(f"init_from: {config['init_from']}\n")
        f.write("\nPer epoch (eval = validation set):\n")
        for row in history:
            line = (f"Epoch {row['epoch']}: train_loss={row['train_loss']:.4f}, "
                    f"{'mean ' if cross_site else ''}eval_loss={row['eval_loss']:.4f}, "
                    f"{'mean ' if cross_site else ''}eval_acc={row['eval_acc']:.4f}")
            if cross_site:
                line += " | " + ", ".join(
                    f"{s} eval_loss={row[f'{s}_eval_loss']:.4f} eval_acc={row[f'{s}_eval_acc']:.4f}" for s in sites
                )
            f.write(line + "\n")
        if cross_site:
            write_main_result_per_site(f, main, "epoch")
            f.write("\n--- Secondary metrics (best model, test set, per hospital) ---\n")
            for site, site_test in test_per_site.items():
                for level in ("recording", "speaker"):
                    m = site_test[level]
                    auc = f"{m['roc_auc']:.4f}" if m["roc_auc"] is not None else "n/a"
                    f.write(
                        f"Test {site} [{level}] n={m['n']} acc={m['accuracy']:.4f} "
                        f"bal_acc={m['balanced_accuracy']:.4f} prec={m['precision']:.4f} rec={m['recall']:.4f} "
                        f"spec={m['specificity']:.4f} f1={m['f1']:.4f} auc={auc} cm={m['confusion_matrix']}\n"
                    )
        else:
            write_main_result(f, main, "epoch")
        f.write(f"\n--- Secondary metrics (best model, test set{', both hospitals pooled' if cross_site else ''}) ---\n")
        for level in ("recording", "speaker"):
            m = test_result[level]
            auc = f"{m['roc_auc']:.4f}" if m["roc_auc"] is not None else "n/a"
            f.write(
                f"Test [{level}] n={m['n']} acc={m['accuracy']:.4f} bal_acc={m['balanced_accuracy']:.4f} "
                f"prec={m['precision']:.4f} rec={m['recall']:.4f} spec={m['specificity']:.4f} "
                f"f1={m['f1']:.4f} auc={auc} cm={m['confusion_matrix']}\n"
            )
    if cross_site:
        test_txt = ", ".join(f"{s}={m['test_acc']:.4f}" for s, m in main["per_site"].items())
        print(f"\n[{run_name}] best epoch {best_epoch} (mean eval_acc={main['eval_acc']:.4f}); "
              f"test accuracy of the best model: {test_txt}. Outputs in {out_dir}")
    else:
        print(f"\n[{run_name}] best epoch {best_epoch} (eval_acc={main['eval_acc']:.4f}); "
              f"test accuracy of the best model={main['test_acc']:.4f}. Outputs in {out_dir}")


def main():
    args = parse_args()
    if args.split_seed is None:
        args.split_seed = args.seed
    set_seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    sites = parse_sites(args.dataset)
    unknown = [s for s in sites if s not in ("italian", "spanish", "neurovoz")]
    if unknown:
        raise SystemExit(f"Unknown dataset(s) {unknown}")
    if (len(sites) > 1 or args.init_from) and args.val_size <= 0:
        raise SystemExit("Cross-site and --init-from runs use the E0/E3 protocol: pass --val-size > 0")

    if args.use_metadata or args.val_size > 0:
        run_experiment(args, device)
        return

    model_tag = args.model_name.split("/")[-1]
    tag = f"{args.dataset}_{model_tag}_centralized"

    print(f"Loading '{args.dataset}' dataset...")
    dataset = get_dataset(args.dataset)

    # Same speaker-grouped, label-stratified split used by every federated
    # client (see parkinson.task.group_train_test_split) - no speaker's
    # recordings appear in both train and test.
    train_data, test_data = group_train_test_split(dataset, test_size=args.test_size, seed=args.split_seed)
    print(f"Train: {len(train_data)} clips, Test: {len(test_data)} clips")

    cache_prefix = (args.dataset, args.model_name, "centralized")
    train_embeddings, train_labels = get_cached_embeddings(
        train_data, args.model_name, device, cache_key=cache_prefix + ("train",)
    )
    test_embeddings, test_labels = get_cached_embeddings(
        test_data, args.model_name, device, cache_key=cache_prefix + ("test",)
    )

    trainloader = DataLoader(
        EmbeddingDataset(train_embeddings, train_labels),
        batch_size=args.batch_size, shuffle=True, collate_fn=embedding_collate_fn,
    )
    testloader = DataLoader(
        EmbeddingDataset(test_embeddings, test_labels),
        batch_size=args.batch_size, collate_fn=embedding_collate_fn,
    )

    hidden_size, num_hidden_states = get_model_dims(args.model_name)
    model = Net(hidden_size=hidden_size, num_hidden_states=num_hidden_states)

    history, best_state, best_epoch, best_acc = train_centralized(
        model, trainloader, testloader, args.epochs, args.lr, device, args.early_stopping_patience
    )

    if best_state is not None:
        model_path = f"best_model_{args.dataset}_{model_tag}_centralized.pt"
        torch.save(best_state, model_path)
        print(f"\nSaved best model (eval_acc={best_acc:.4f} at epoch {best_epoch}) to {model_path}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_path = os.path.join(args.out_dir, f"{timestamp}_{tag}.txt")
    write_results(history, args, model_tag, best_epoch, best_acc, results_path)
    # plot_curves(history, args.out_dir, f"{timestamp}_{tag}")  # disabled for now


if __name__ == "__main__":
    main()
