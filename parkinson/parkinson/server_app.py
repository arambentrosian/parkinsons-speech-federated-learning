"""parkinson: A Flower / PyTorch app."""

import csv
import json
import os
from datetime import datetime

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, Message, MessageType, MetricRecord, RecordDict
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import (
    FedAdam,
    FedAvg,
    FedProx,
    Result,
)
from flwr.serverapp.strategy.strategy_utils import aggregate_metricrecords
from parkinson.evaluation import (COUNT_KEYS, main_result, main_result_per_site, metrics_from_counts, write_main_result,
                                  write_main_result_per_site)
from parkinson.fedocw_strategy import FedOcw
from parkinson.metadata import METADATA_SPEC
from parkinson.task import Net, get_model_dims, parse_sites, set_seed

# Per-experiment outputs (val protocol / metadata runs) go under
# results/experiments/ relative to the ServerApp's working directory - the
# same place the legacy results/ and best_model_*.pt files are written. Not
# relative to __file__: Flower runs the ServerApp from an extracted copy of
# the app under ~/.flwr/apps/, so __file__ doesn't point into this project.
EXPERIMENTS_DIR = os.path.join("results", "experiments")
# Experiment outputs are grouped by aggregation strategy:
# results/experiments/<StrategyFolder>/<run_name>/<timestamp>/, and cross-site
# runs under results/experiments/CrossSite/<StrategyFolder>/.
STRATEGY_FOLDERS = {
    "fedavg": "FedAvg", "fedprox": "FedProx", "fedadam": "FedAdam", "fedocw": "FedOcw",
}

COUNT_METRIC_KEYS = [f"{prefix}_{key}" for prefix in ("rec", "spk") for key in COUNT_KEYS]


def aggregate_evaluate_metrics(records: list, weighting_metric_name: str) -> MetricRecord:
    """Flower's default weighted averaging for every metric (so eval_loss /
    eval_acc are exactly what they were before), except the clients'
    confusion counts, which are SUMMED - giving exact pooled
    recording-/speaker-level metrics (speakers never span clients)."""
    aggregated = aggregate_metricrecords(records, weighting_metric_name)
    if "partition-id" in aggregated:
        del aggregated["partition-id"]  # an identifier, not a metric
    for key in COUNT_METRIC_KEYS:
        values = [mr[key] for record in records for mr in record.metric_records.values() if key in mr]
        if values:
            aggregated[key] = int(sum(values))
    return aggregated

# Create ServerApp
app = ServerApp()

# Maps the `strategy` run-config value (see pyproject.toml) to a builder that
# turns the common FedAvg-style kwargs into the concrete strategy instance.
# Add an entry here to make another flwr.serverapp.strategy class selectable
# without touching this file again.
STRATEGIES = {
    "fedavg": lambda common, run_config: FedAvg(**common),
    "fedprox": lambda common, run_config: FedProx(
        **common, proximal_mu=run_config.get("proximal-mu", 0.01)
    ),
    "fedadam": lambda common, run_config: FedAdam(
        **common, eta=run_config.get("server-eta", 0.01)
    ),
    "fedocw": lambda common, run_config: FedOcw(
        **common,
        mu=run_config.get("fedocw-mu", 0.05),
        # Should match the client-side training lr (see FedOcw's docstring)
        eta=run_config.get("fedocw-eta", run_config.get("lr", 0.001)),
    ),
}


def build_strategy(run_config: dict) -> tuple:
    """Build the aggregation strategy selected by the `strategy` run-config key.

    Returns (strategy_name, strategy_instance).
    """
    name = str(run_config.get("strategy", "fedprox")).lower()
    if name not in STRATEGIES:
        raise ValueError(
            f"Unknown strategy '{name}'. Choose one of: {', '.join(STRATEGIES)}"
        )
    common = {
        "fraction_train": run_config["fraction-train"],
        "fraction_evaluate": run_config.get("fraction-evaluate", 1.0),
        "evaluate_metrics_aggr_fn": aggregate_evaluate_metrics,
    }
    return name, STRATEGIES[name](common, run_config)


def find_best_round(eval_metrics: dict) -> tuple:
    """Return (round_number, eval_acc) for the round with the highest eval_acc."""
    best_round, best_acc = None, float("-inf")
    for round_num, metrics in eval_metrics.items():
        acc = metrics.get("eval_acc")
        if acc is not None and acc > best_acc:
            best_round, best_acc = round_num, acc
    return best_round, best_acc


def save_best_model(result, round_arrays: dict, dataset_name: str, model_tag: str) -> None:
    """Save the global model from the highest-eval_acc round as
    best_model_<dataset>_<model_tag>.pt.

    `strategy.start()` only returns the LAST round's arrays on `result.arrays`,
    so accuracy peaking mid-run and drifting down afterwards would otherwise
    never get saved. `round_arrays` is filled in by an `evaluate_fn` hook in
    main() that snapshots the global model each round.
    """
    filename = f"best_model_{dataset_name}_{model_tag}.pt"
    best_round, best_acc = find_best_round(result.evaluate_metrics_clientapp)
    if best_round is None or best_round not in round_arrays:
        print(f"\nNo eval_acc metrics recorded; skipping {filename}")
        return

    state_dict = round_arrays[best_round].to_torch_state_dict()
    torch.save(state_dict, filename)
    print(f"\nSaved best model (eval_acc={best_acc:.4f} at round {best_round}) to {filename}")


def write_results(
    strategy_name: str,
    run_config: dict,
    result,
    run_id: int,
    rounds_run: int,
    dataset_name: str,
    model_tag: str,
) -> None:
    """Write per-round train/eval metrics and the best eval accuracy to a
    dedicated results/<timestamp>_<dataset>_<model_tag>_<strategy>_run<run_id>.txt
    file, so each run gets its own file instead of overwriting the previous one."""
    train_metrics = result.train_metrics_clientapp
    eval_metrics = result.evaluate_metrics_clientapp
    best_round, best_acc = find_best_round(eval_metrics)

    os.makedirs("results", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = os.path.join(
        "results", f"{timestamp}_{dataset_name}_{model_tag}_{strategy_name}_run{run_id}.txt"
    )

    with open(filename, "w") as f:
        f.write(f"Dataset: {dataset_name}\n")
        f.write(f"Model: {run_config['model-name']}\n")
        f.write(f"Strategy: {strategy_name}\n")
        f.write(f"Run ID: {run_id}\n")
        stopped_early = rounds_run < run_config["num-server-rounds"]
        rounds_desc = (
            f"{rounds_run} (early-stopped, configured max {run_config['num-server-rounds']})"
            if stopped_early
            else f"{rounds_run}"
        )
        f.write(
            f"Rounds: {rounds_desc}, "
            f"fraction-train: {run_config['fraction-train']}, lr: {run_config['lr']}\n\n"
        )
        for round_num in sorted(set(train_metrics) | set(eval_metrics)):
            train = train_metrics.get(round_num, {})
            eval_ = eval_metrics.get(round_num, {})
            train_loss = train.get("train_loss", float("nan"))
            eval_loss = eval_.get("eval_loss", float("nan"))
            eval_acc = eval_.get("eval_acc", float("nan"))
            f.write(
                f"Round {round_num}: train_loss={train_loss:.4f}, "
                f"eval_loss={eval_loss:.4f}, eval_acc={eval_acc:.4f}\n"
            )
        f.write("\n")
        if best_round is not None:
            f.write(f"Best eval accuracy: {best_acc:.4f} (round {best_round})\n")
        else:
            f.write("Best eval accuracy: n/a (no eval_acc metrics recorded)\n")

    if best_round is not None:
        print(f"\nResults written to {filename} (best eval accuracy: {best_acc:.4f} at round {best_round})")
    else:
        print(f"\nResults written to {filename}")


def pooled_metrics(agg: MetricRecord) -> dict:
    """Recording- and speaker-level metrics from summed confusion counts.
    ROC-AUC can't be derived from counts, so it is always None."""
    out = {"loss": agg.get("eval_loss")}
    for level, prefix in (("recording", "rec"), ("speaker", "spk")):
        if all(f"{prefix}_{k}" in agg for k in COUNT_KEYS):
            out[level] = {**metrics_from_counts(**{k: int(agg[f"{prefix}_{k}"]) for k in COUNT_KEYS}), "roc_auc": None}
    return out


def site_metrics(replies: list, sites: list) -> dict:
    """Cross-site runs: {site: metrics} from each client's own reply (not
    aggregated), so every hospital's result is visible on its own."""
    out = {}
    for reply in replies:
        if reply.has_error():
            continue
        mr = next(iter(reply.content.metric_records.values()))
        out[sites[int(mr["partition-id"])]] = {
            "eval_loss": mr["eval_loss"], "eval_acc": mr["eval_acc"], **pooled_metrics(mr)
        }
    return out


def evaluate_global_on_test(grid: Grid, arrays: ArrayRecord, server_round: int, client_arrays: dict | None = None) -> tuple:
    """One evaluation of the selected model on every client's local test split.

    Each client gets exactly the model that was validated for it during the
    rounds: the global model (FedAvg & co.) or, for personalized strategies
    (FedOcw), its own personalized model from the selected round
    (`client_arrays`: node_id -> ArrayRecord). Messages are built here rather
    than through the strategy so the strategy's own best-model tracking isn't
    fed test metrics.

    Returns (aggregated MetricRecord or None, {node_id: partition_id}, replies).
    """
    client_arrays = client_arrays or {}
    messages = [
        Message(
            content=RecordDict({
                "arrays": client_arrays.get(node_id, arrays),
                "config": ConfigRecord({"split": "test", "server-round": server_round}),
            }),
            message_type=MessageType.EVALUATE,
            dst_node_id=node_id,
        )
        for node_id in grid.get_node_ids()
    ]
    replies = [r for r in grid.send_and_receive(messages=messages, timeout=3600) if not r.has_error()]
    if len(replies) != len(messages):
        print(f"WARNING: only {len(replies)}/{len(messages)} clients returned test metrics")
    if not replies:
        return None, {}, []
    node_to_partition = {}
    for r in replies:
        mr = next(iter(r.content.metric_records.values()))
        if "partition-id" in mr:
            node_to_partition[r.metadata.src_node_id] = int(mr["partition-id"])
    return aggregate_evaluate_metrics([r.content for r in replies], "num-examples"), node_to_partition, replies


def write_experiment_outputs(run_info: dict, history: list, best_round: int, best_arrays: ArrayRecord, test_agg,
                             client_state_dicts: dict | None = None, test_per_site: dict | None = None) -> None:
    """results.txt + metrics.json + history.csv + best_model.pt (state_dict +
    config) in results/experiments/[CrossSite/]<StrategyFolder>/<run_name>/<timestamp>/."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder = STRATEGY_FOLDERS.get(run_info["strategy"], run_info["strategy"])
    sites = run_info.get("sites")
    if sites:
        folder = os.path.join("CrossSite", folder)
    out_dir = os.path.join(EXPERIMENTS_DIR, folder, run_info["run_name"], timestamp)
    os.makedirs(out_dir, exist_ok=True)

    best_val = next((h for h in history if h["round"] == best_round), None)
    test = pooled_metrics(test_agg) if test_agg is not None else None
    if sites:
        main = main_result_per_site("round", best_round, best_val["train_loss"], best_val["per_site"],
                                    test_per_site or {})
    else:
        main = main_result("round", best_round, best_val["train_loss"], best_val["eval_loss"], best_val["eval_acc"],
                           test)
    payload = {
        **run_info,
        "main": main,
        "best_round": best_round,
        "best_val": best_val,
        "test": test,
        **({"test_per_site": test_per_site} if sites else {}),
        "history": history,
        "notes": "test metrics pooled from summed client confusion counts; "
        "roc_auc=None (not derivable from counts)",
    }
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(payload, f, indent=2)
    checkpoint = {"state_dict": best_arrays.to_torch_state_dict(), "config": run_info}
    if client_state_dicts:
        # partition_id -> that client's personalized model (what was tested)
        checkpoint["client_state_dicts"] = client_state_dicts
    torch.save(checkpoint, os.path.join(out_dir, "best_model.pt"))
    with open(os.path.join(out_dir, "history.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        site_cols = [f"{s}_{k}" for s in sites or [] for k in ("eval_loss", "eval_acc")]
        writer.writerow(["round", "train_loss", "eval_loss", "eval_acc"] + site_cols)
        writer.writerows(
            [h["round"], h["train_loss"], h["eval_loss"], h["eval_acc"]]
            + [h["per_site"].get(s, {}).get(k) for s in sites or [] for k in ("eval_loss", "eval_acc")]
            for h in history
        )
    with open(os.path.join(out_dir, "results.txt"), "w") as f:
        for key in ("run_name", "environment", "experiment", "dataset", "model_name", "strategy", "n_clients",
                    "seed", "val_size", "lr", "local_epochs", "rounds_run", "num_server_rounds"):
            f.write(f"{key}: {run_info[key]}\n")
        if run_info.get("fedocw"):
            f.write(f"fedocw: mu={run_info['fedocw']['mu']:g}, eta={run_info['fedocw']['eta']:g} "
                    "(personalized per-client models)\n")
        if run_info.get("proximal_mu") is not None:
            f.write(f"proximal_mu: {run_info['proximal_mu']:g} (FedProx, (mu/2)*||w - w_global||^2)\n")
        f.write(f"selection: {run_info['selection']}\n")
        f.write(f"evaluated_model: {run_info.get('evaluated_model', 'global model of the selected round')}\n\n")
        f.write("Per round (eval = validation set):\n")
        for h in history:
            if sites:
                f.write(
                    f"Round {h['round']}: train_loss={h['train_loss']:.4f}, mean eval_loss={h['eval_loss']:.4f}, "
                    f"mean eval_acc={h['eval_acc']:.4f} | "
                    + ", ".join(f"{s} eval_loss={m['eval_loss']:.4f} eval_acc={m['eval_acc']:.4f}"
                                for s, m in h["per_site"].items()) + "\n"
                )
            else:
                f.write(
                    f"Round {h['round']}: train_loss={h['train_loss']:.4f}, "
                    f"eval_loss={h['eval_loss']:.4f}, eval_acc={h['eval_acc']:.4f}\n"
                )
        if sites:
            write_main_result_per_site(f, main, "round")
            f.write("\n--- Secondary metrics (best model, test set, per hospital) ---\n")
            for site, site_test in (test_per_site or {}).items():
                for level in ("recording", "speaker"):
                    if site_test.get(level):
                        m = site_test[level]
                        f.write(
                            f"Test {site} [{level}] n={m['n']} acc={m['accuracy']:.4f} "
                            f"bal_acc={m['balanced_accuracy']:.4f} prec={m['precision']:.4f} rec={m['recall']:.4f} "
                            f"spec={m['specificity']:.4f} f1={m['f1']:.4f} cm={m['confusion_matrix']}\n"
                        )
        else:
            write_main_result(f, main, "round")
        if not sites and test is not None:
            f.write("\n--- Secondary metrics (best model, test set) ---\n")
            for level in ("recording", "speaker"):
                if level in test:
                    m = test[level]
                    f.write(
                        f"Test [{level}] n={m['n']} acc={m['accuracy']:.4f} bal_acc={m['balanced_accuracy']:.4f} "
                        f"prec={m['precision']:.4f} rec={m['recall']:.4f} spec={m['specificity']:.4f} "
                        f"f1={m['f1']:.4f} cm={m['confusion_matrix']}\n"
                    )
    print(f"\nExperiment outputs written to {os.path.abspath(out_dir)}")


@app.main()
def main(grid: Grid, context: Context) -> None:
    """Main entry point for the ServerApp."""

    # Read run config
    num_rounds: int = context.run_config["num-server-rounds"]
    lr: float = context.run_config["lr"]
    dataset_name: str = context.run_config["dataset"]
    model_name: str = context.run_config["model-name"]
    model_tag = model_name.split("/")[-1]

    # E0 (audio only) vs E3 (audio + age + sex), and the validation protocol.
    # With use-metadata=false and val-size=0 everything below behaves exactly
    # as the original baseline (legacy outputs, test-based selection).
    use_metadata = bool(context.run_config.get("use-metadata", False))
    val_size = float(context.run_config.get("val-size", 0.0))
    seed = int(context.run_config.get("seed", 42))
    experiment_mode = use_metadata or val_size > 0
    # Cross-site run: `dataset` lists several datasets, one hospital each.
    sites = parse_sites(dataset_name)
    cross_site = len(sites) > 1
    if cross_site and not experiment_mode:
        raise ValueError("Cross-site runs need the validation protocol (val-size > 0)")

    # Load global model, sized for the selected backbone (the backbone itself
    # is loaded on clients during training). Seeded so the initial weights
    # (and downstream training trajectory) are reproducible run to run
    # instead of drifting by chance.
    set_seed(seed)
    hidden_size, num_hidden_states = get_model_dims(model_name)
    global_model = Net(hidden_size=hidden_size, num_hidden_states=num_hidden_states, use_metadata=use_metadata)
    arrays = ArrayRecord.from_torch_state_dict(global_model.state_dict())

    # Build the strategy picked via the `strategy` key in pyproject.toml
    # (override at run time with: flwr run . --run-config strategy="fedadam")
    strategy_name, strategy = build_strategy(context.run_config)

    # Early stopping: rounds to wait for a new best eval_acc before stopping
    # the run short of num_rounds. Set to 0 (or negative) to disable.
    patience: int = context.run_config.get("early-stopping-patience", 5)

    # Run the round loop ourselves (instead of strategy.start(), which always
    # runs exactly num_rounds with no way to stop early) so eval_acc can be
    # checked after every round. round_arrays snapshots the global model each
    # round so the best-performing one can be recovered after the run, since
    # a Result's `arrays` only ever holds the LAST round's weights.
    train_config = ConfigRecord({"lr": lr, "strategy": strategy_name})
    evaluate_config = ConfigRecord({"split": "val"})
    round_arrays: dict[int, ArrayRecord] = {}
    round_client_arrays: dict[int, dict] = {}
    result = Result(arrays=arrays)

    strategy.summary()
    best_acc_so_far = float("-inf")
    best_key_so_far = None
    best_round_so_far = None
    history: list = []
    rounds_without_improvement = 0

    for current_round in range(1, num_rounds + 1):
        print(f"\n[ROUND {current_round}/{num_rounds}]")

        # --- Training (ClientApp-side) ---
        train_replies = grid.send_and_receive(
            messages=strategy.configure_train(current_round, arrays, train_config, grid),
            timeout=3600,
        )
        agg_arrays, agg_train_metrics = strategy.aggregate_train(current_round, train_replies)
        if agg_arrays is not None:
            arrays = agg_arrays
            result.arrays = agg_arrays
        if agg_train_metrics is not None:
            result.train_metrics_clientapp[current_round] = agg_train_metrics
            print(f"  train: {dict(agg_train_metrics)}")

        # --- Evaluation (ClientApp-side) ---
        evaluate_replies = grid.send_and_receive(
            messages=strategy.configure_evaluate(current_round, arrays, evaluate_config, grid),
            timeout=3600,
        )
        agg_evaluate_metrics = strategy.aggregate_evaluate(current_round, evaluate_replies)
        if agg_evaluate_metrics is not None:
            result.evaluate_metrics_clientapp[current_round] = agg_evaluate_metrics
            print(f"  eval:  {dict(agg_evaluate_metrics)}")

        round_arrays[current_round] = arrays
        # Personalized strategies (FedOcw) train/validate a separate model per
        # client; keep that round's per-client models for the final test.
        if getattr(strategy, "client_models", None):
            round_client_arrays[current_round] = dict(strategy.client_models)

        # --- Early stopping check ---
        eval_acc = agg_evaluate_metrics.get("eval_acc") if agg_evaluate_metrics is not None else None
        if eval_acc is not None and experiment_mode:
            eval_loss = agg_evaluate_metrics.get("eval_loss", float("inf"))
            entry = {
                "round": current_round,
                "train_loss": (agg_train_metrics or {}).get("train_loss", float("nan")),
                "eval_loss": eval_loss,
                "eval_acc": eval_acc,
                **pooled_metrics(agg_evaluate_metrics),
            }
            # Validation accuracy, ties broken by lower validation loss (small
            # val sets saturate accuracy quickly).
            key = (eval_acc, -eval_loss)
            if cross_site:
                # Each hospital counts equally: eval_loss / eval_acc become the
                # MEAN over hospitals (the pooled numbers above would be
                # dominated by the site with more recordings).
                per_site = site_metrics(evaluate_replies, sites)
                if len(per_site) != len(sites):
                    print(f"WARNING: round {current_round}: validation metrics from {sorted(per_site)} only")
                entry["pooled_eval_loss"], entry["pooled_eval_acc"] = eval_loss, eval_acc
                entry["eval_loss"] = sum(m["eval_loss"] for m in per_site.values()) / len(per_site)
                entry["eval_acc"] = sum(m["eval_acc"] for m in per_site.values()) / len(per_site)
                entry["per_site"] = per_site
                key = (entry["eval_acc"], -entry["eval_loss"])
            history.append(entry)
            if best_key_so_far is None or key > best_key_so_far:
                best_key_so_far, best_round_so_far = key, current_round
                rounds_without_improvement = 0
            else:
                rounds_without_improvement += 1
                if patience > 0 and rounds_without_improvement >= patience:
                    print(
                        f"\nEarly stopping: validation hasn't improved for {rounds_without_improvement} "
                        f"rounds (best round {best_round_so_far}). Stopping after round {current_round}/{num_rounds}."
                    )
                    break
        elif eval_acc is not None:
            if eval_acc > best_acc_so_far:
                best_acc_so_far = eval_acc
                rounds_without_improvement = 0
            else:
                rounds_without_improvement += 1
                if patience > 0 and rounds_without_improvement >= patience:
                    print(
                        f"\nEarly stopping: eval_acc hasn't improved for "
                        f"{rounds_without_improvement} rounds (best={best_acc_so_far:.4f}). "
                        f"Stopping after round {current_round}/{num_rounds}."
                    )
                    break

    if experiment_mode:
        n_clients = len(list(grid.get_node_ids()))
        experiment = "E3" if use_metadata else "E0"
        # Same default as the fedprox entry in STRATEGIES.
        proximal_mu = float(context.run_config.get("proximal-mu", 0.01)) if strategy_name == "fedprox" else None
        # Same defaults as the fedocw entry in STRATEGIES.
        fedocw = {
            "mu": float(context.run_config.get("fedocw-mu", 0.05)),
            "eta": float(context.run_config.get("fedocw-eta", context.run_config.get("lr", 0.001))),
        } if strategy_name == "fedocw" else None
        run_tag = f"{'+'.join(sites)}_{model_tag}_{experiment}{'_xsite' if cross_site else ''}"
        run_info = {
            "run_name": f"{run_tag}_fl{n_clients}c_{strategy_name}"
            f"{f'_mu{proximal_mu:g}' if proximal_mu is not None else ''}_seed{seed}",
            "environment": "federated_cross_site" if cross_site else "federated",
            "sites": sites if cross_site else None,
            "experiment": experiment,
            "use_metadata": use_metadata,
            "cohort": "complete_metadata_only",
            "dataset": dataset_name,
            "model_name": model_name,
            "strategy": strategy_name,
            "proximal_mu": proximal_mu,
            "fedocw": fedocw,
            "n_clients": n_clients,
            "seed": seed,
            "split_seed": 42,
            "test_size": 0.2,
            "val_size": val_size,
            "lr": lr,
            "local_epochs": context.run_config["local-epochs"],
            "num_server_rounds": num_rounds,
            "rounds_run": current_round,
            "early_stopping_patience": patience,
            "selection": (
                "max mean per-site val eval_acc, ties -> min mean per-site val eval_loss" if cross_site
                else "max val eval_acc, ties -> min val eval_loss" if val_size > 0
                else "max TEST eval_acc (val-size=0: no validation split - optimistic)"
            ),
            "metadata_spec": METADATA_SPEC if use_metadata else None,
        }
        if best_round_so_far is None:
            print("\nNo evaluation metrics recorded; nothing to save.")
            return
        best_arrays = round_arrays[best_round_so_far]
        best_client_arrays = round_client_arrays.get(best_round_so_far)
        run_info["evaluated_model"] = (
            "per-client personalized models of the selected round" if best_client_arrays
            else "global model of the selected round"
        )
        test_agg, node_to_partition, test_replies = evaluate_global_on_test(
            grid, best_arrays, current_round + 1, best_client_arrays
        )
        test_per_site = None
        if cross_site:
            test_per_site = {
                site: {"loss": m["eval_loss"], "recording": m.get("recording"), "speaker": m.get("speaker")}
                for site, m in site_metrics(test_replies, sites).items()
            }
        client_state_dicts = None
        if best_client_arrays:
            client_state_dicts = {
                node_to_partition[nid]: rec.to_torch_state_dict()
                for nid, rec in best_client_arrays.items()
                if nid in node_to_partition
            }
        write_experiment_outputs(
            run_info, history, best_round_so_far, best_arrays, test_agg, client_state_dicts, test_per_site
        )
        return

    # Save the best-performing round's model
    save_best_model(result, round_arrays, dataset_name, model_tag)

    # Save per-round metrics and the best eval accuracy to disk
    write_results(
        strategy_name, context.run_config, result, context.run_id, current_round, dataset_name, model_tag
    )
