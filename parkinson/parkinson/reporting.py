"""Text reports shared by centralized and federated experiments."""

from typing import TextIO


def write_history(stream: TextIO, history: list, step: str, sites=None) -> None:
    """Centralized history uses flat site keys. Flower stores them under per_site."""
    mean = "mean " if sites else ""
    for row in history:
        line = (
            f"{step.title()} {row[step]}: train_loss={row['train_loss']:.4f}, "
            f"{mean}eval_loss={row['eval_loss']:.4f}, {mean}eval_acc={row['eval_acc']:.4f}"
        )
        if sites:
            by_site = row["per_site"] if step == "round" else {
                site: {key: row[f"{site}_{key}"] for key in ("eval_loss", "eval_acc")}
                for site in sites
            }
            line += " | " + ", ".join(
                f"{site} eval_loss={metrics['eval_loss']:.4f} eval_acc={metrics['eval_acc']:.4f}"
                for site, metrics in by_site.items()
            )
        stream.write(line + "\n")


def _write_scores(stream: TextIO, result: dict, include_auc: bool, site=None) -> None:
    prefix = f"Test {site}" if site is not None else "Test"
    for level in ("recording", "speaker"):
        metrics = result.get(level)
        if not metrics:
            continue
        line = (
            f"{prefix} [{level}] n={metrics['n']} acc={metrics['accuracy']:.4f} "
            f"bal_acc={metrics['balanced_accuracy']:.4f} prec={metrics['precision']:.4f} "
            f"rec={metrics['recall']:.4f} spec={metrics['specificity']:.4f} f1={metrics['f1']:.4f}"
        )
        if include_auc:
            auc = metrics["roc_auc"]
            line += f" auc={auc:.4f}" if auc is not None else " auc=n/a"
        stream.write(f"{line} cm={metrics['confusion_matrix']}\n")


def write_summary(stream: TextIO, main: dict, step: str, test, *, per_site=None) -> None:
    """Only centralized evaluation has individual scores for ROC-AUC."""
    centralized = step == "epoch"
    if per_site is not None:
        write_main_result_per_site(stream, main, step)
        stream.write("\n--- Secondary metrics (best model, test set, per hospital) ---\n")
        for site, result in per_site.items():
            _write_scores(stream, result, centralized, site)
        if not centralized:
            return
    else:
        write_main_result(stream, main, step)

    if test is not None:
        suffix = ", both hospitals pooled" if per_site is not None else ""
        stream.write(f"\n--- Secondary metrics (best model, test set{suffix}) ---\n")
        _write_scores(stream, test, centralized)


def write_main_result(f, main: dict, step: str) -> None:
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


def write_main_result_per_site(f, main: dict, step: str) -> None:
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
