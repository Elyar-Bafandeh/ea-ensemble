"""
Step 2: Run and compare multiple EA/GA algorithm variants.
==========================================================

This script now does two things:
  1. Runs the original project GA exactly as the canonical/default algorithm.
  2. Runs a fair EA operator comparison suite so you can show how different
     parent selection, survivor selection, crossover, and mutation operators
     affect speed and efficiency.

Main outputs:
  - results/ea_best_individual.json            canonical/original best solution
  - results/ea_history.json                    canonical/original convergence
  - results/ea_algorithm_comparison.csv        all EA variants, ranked
  - results/ea_algorithm_details.json          masks, weights, configs, histories
  - figures/ea_convergence.png                 canonical convergence
  - figures/ea_algorithm_comparison.png        bar chart of variant performance
  - figures/ea_algorithm_convergence.png       convergence curves for variants
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    log_loss,
    roc_auc_score,
)

from ea_core import GAConfig, ea_algorithm_suite, run_ga

PROJECT_ROOT = Path(__file__).parent
PRED_DIR = PROJECT_ROOT / "predictions"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"


# ------------------------------------------------------------------
# Loading and metrics
# ------------------------------------------------------------------
def load_predictions():
    required = [
        PRED_DIR / "val_preds.npy",
        PRED_DIR / "test_preds.npy",
        PRED_DIR / "y_val.npy",
        PRED_DIR / "y_test.npy",
        PRED_DIR / "model_names.json",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing cached prediction files. Run 01_prepare_data_and_train_models.py first. "
            f"Missing: {missing}"
        )

    val_preds = np.load(PRED_DIR / "val_preds.npy")
    test_preds = np.load(PRED_DIR / "test_preds.npy")
    y_val = np.load(PRED_DIR / "y_val.npy")
    y_test = np.load(PRED_DIR / "y_test.npy")
    with open(PRED_DIR / "model_names.json", encoding="utf-8") as f:
        model_names = json.load(f)
    return val_preds, test_preds, y_val, y_test, model_names


def evaluate_predictions(y_true: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    proba = np.clip(proba, 1e-7, 1 - 1e-7)
    y_pred = (proba >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "log_loss": float(log_loss(y_true, proba)),
    }


def generation_reaching(history, target_fitness: float, tolerance: float = 1e-6) -> int | None:
    """First generation that reaches target_fitness - tolerance; None if never."""
    threshold = target_fitness - tolerance
    for i, fit in enumerate(history.best_fitness, start=1):
        if fit >= threshold:
            return i
    return None


# ------------------------------------------------------------------
# Plotting
# ------------------------------------------------------------------
def plot_convergence(history, save_path: Path, title: str = "EA Convergence Curve"):
    fig, ax = plt.subplots(figsize=(8, 5))
    gens = np.arange(1, len(history.best_fitness) + 1)
    ax.plot(gens, history.best_fitness, label="Best fitness", linewidth=2)
    ax.plot(gens, history.mean_fitness, label="Mean fitness", linewidth=2, alpha=0.7)
    ax.set_xlabel("Generation")
    ax.set_ylabel("Fitness  (AUC - λ·k/M)")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=140)
    plt.close(fig)


def plot_algorithm_bars(df: pd.DataFrame, save_path: Path):
    ordered = df.sort_values(["test_auc", "fitness_val"], ascending=False).head(12)
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.bar(ordered["algorithm"], ordered["test_auc"])
    ax.set_ylabel("Held-out test ROC-AUC")
    ax.set_title("EA Algorithm Variant Comparison")
    ax.set_ylim(max(0.0, ordered["test_auc"].min() - 0.005), ordered["test_auc"].max() + 0.003)
    ax.tick_params(axis="x", rotation=35)
    for label in ax.get_xticklabels():
        label.set_ha("right")
    fig.tight_layout()
    fig.savefig(save_path, dpi=160)
    plt.close(fig)


def plot_algorithm_convergence(details: dict, save_path: Path):
    fig, ax = plt.subplots(figsize=(10, 6))
    for name, rec in details.items():
        hist = rec.get("history_best", [])
        if hist:
            ax.plot(np.arange(1, len(hist) + 1), hist, linewidth=1.5, alpha=0.85, label=name)
    ax.set_xlabel("Generation")
    ax.set_ylabel("Best fitness")
    ax.set_title("Convergence Across EA Algorithm Variants")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(save_path, dpi=160)
    plt.close(fig)


# ------------------------------------------------------------------
# Running variants
# ------------------------------------------------------------------
def summarize_run(
    name: str,
    cfg: GAConfig,
    best,
    history,
    val_preds: np.ndarray,
    test_preds: np.ndarray,
    y_val: np.ndarray,
    y_test: np.ndarray,
    model_names: list[str],
) -> tuple[dict, dict]:
    w_eff = best.effective_weights()
    val_pred = val_preds @ w_eff
    test_pred = test_preds @ w_eff
    val_metrics = evaluate_predictions(y_val, val_pred)
    test_metrics = evaluate_predictions(y_test, test_pred)

    row = {
        "algorithm": name,
        "parent_selection": cfg.parent_selection,
        "survivor_selection": cfg.survivor_selection,
        "crossover_type": cfg.crossover_type,
        "mutation_type": cfg.mutation_type,
        "pop_size": cfg.pop_size,
        "n_generations_requested": cfg.n_generations,
        "generations_run": history.generations_run,
        "n_evaluations": history.n_evaluations,
        "fitness_val": float(best.fitness),
        "val_auc": val_metrics["roc_auc"],
        "test_auc": test_metrics["roc_auc"],
        "test_f1": test_metrics["f1"],
        "test_pr_auc": test_metrics["pr_auc"],
        "test_log_loss": test_metrics["log_loss"],
        "test_acc": test_metrics["accuracy"],
        "k": best.k(),
        "M": len(model_names),
        "selected_models": ", ".join(n for n, s in zip(model_names, best.mask) if s),
    }

    detail = {
        "config": cfg.__dict__,
        "mask": best.mask.tolist(),
        "raw_weights": best.weights.tolist(),
        "effective_weights": w_eff.tolist(),
        "selected_models": [n for n, s in zip(model_names, best.mask) if s],
        "k": best.k(),
        "fitness_val": float(best.fitness),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "n_evaluations": history.n_evaluations,
        "generations_run": history.generations_run,
        "history_best": [float(x) for x in history.best_fitness],
        "history_mean": [float(x) for x in history.mean_fitness],
    }
    return row, detail


def run_algorithm_suite(val_preds, y_val, test_preds, y_test, model_names):
    base_cfg = GAConfig(
        pop_size=50,
        n_generations=60,
        cx_prob=0.9,
        mut_prob=0.2,
        tournament_k=3,
        elitism=2,
        sigma=0.10,
        mask_flip_prob=None,
        lam=0.01,
        early_stop_patience=15,
        seed=42,
        verbose=False,
    )
    suite = ea_algorithm_suite(base_cfg)

    rows: list[dict] = []
    details: dict[str, dict] = {}

    print("\n" + "=" * 80)
    print("EA ALGORITHM OPERATOR COMPARISON")
    print("=" * 80)
    for name, cfg in suite.items():
        print(f"Running {name}...")
        best, history = run_ga(val_preds, y_val, roc_auc_score, cfg)
        row, detail = summarize_run(
            name, cfg, best, history, val_preds, test_preds, y_val, y_test, model_names
        )
        rows.append(row)
        details[name] = detail
        print(
            f"  fitness={row['fitness_val']:.5f}  val_AUC={row['val_auc']:.5f}  "
            f"test_AUC={row['test_auc']:.5f}  k={row['k']}/{row['M']}  "
            f"evals={row['n_evaluations']}"
        )

    df = pd.DataFrame(rows)
    best_fitness = float(df["fitness_val"].max())
    df["generations_to_best_fitness"] = [
        generation_reaching(type("H", (), {"best_fitness": details[a]["history_best"]})(), best_fitness)
        for a in df["algorithm"]
    ]
    df["auc_per_1000_evals"] = df["test_auc"] / (df["n_evaluations"] / 1000.0)
    df = df.sort_values(["fitness_val", "test_auc", "n_evaluations"], ascending=[False, False, True])
    return df, details


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)

    print("Loading cached predictions...")
    val_preds, test_preds, y_val, y_test, model_names = load_predictions()
    M = val_preds.shape[1]
    print(f"  M = {M} base models: {model_names}")
    print(f"  val_preds: {val_preds.shape}, test_preds: {test_preds.shape}")

    df, details = run_algorithm_suite(val_preds, y_val, test_preds, y_test, model_names)

    comparison_path = RESULTS_DIR / "ea_algorithm_comparison.csv"
    details_path = RESULTS_DIR / "ea_algorithm_details.json"
    df.to_csv(comparison_path, index=False)
    with open(details_path, "w", encoding="utf-8") as f:
        json.dump(details, f, indent=2)

    # Preserve the original project's canonical output names for downstream scripts.
    canonical_name = "original_tournament_elitist_uniform_gaussian"
    canonical = details[canonical_name]
    with open(RESULTS_DIR / "ea_best_individual.json", "w", encoding="utf-8") as f:
        json.dump(canonical, f, indent=2)
    with open(RESULTS_DIR / "ea_history.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_fitness": canonical["history_best"],
                "mean_fitness": canonical["history_mean"],
                "n_evaluations": canonical["n_evaluations"],
                "generations_run": canonical["generations_run"],
            },
            f,
            indent=2,
        )

    # Re-run canonical history object only for the existing convergence helper.
    cfg = GAConfig(verbose=False)
    best, history = run_ga(val_preds, y_val, roc_auc_score, cfg)
    plot_convergence(history, FIGURES_DIR / "ea_convergence.png", "Canonical EA Convergence")
    plot_algorithm_bars(df, FIGURES_DIR / "ea_algorithm_comparison.png")
    plot_algorithm_convergence(details, FIGURES_DIR / "ea_algorithm_convergence.png")

    print("\n" + "=" * 100)
    print("EA ALGORITHM COMPARISON — RANKED BY VALIDATION FITNESS")
    print("=" * 100)
    display_cols = [
        "algorithm", "parent_selection", "survivor_selection", "crossover_type",
        "mutation_type", "fitness_val", "test_auc", "k", "n_evaluations",
        "generations_run", "generations_to_best_fitness",
    ]
    pretty = df[display_cols].copy()
    for col in ["fitness_val", "test_auc"]:
        pretty[col] = pretty[col].map(lambda x: f"{x:.5f}")
    print(pretty.to_string(index=False))

    print(f"\nSaved: {comparison_path}")
    print(f"Saved: {details_path}")
    print(f"Saved: {RESULTS_DIR/'ea_best_individual.json'}")
    print(f"Saved: {RESULTS_DIR/'ea_history.json'}")
    print(f"Saved: {FIGURES_DIR/'ea_convergence.png'}")
    print(f"Saved: {FIGURES_DIR/'ea_algorithm_comparison.png'}")
    print(f"Saved: {FIGURES_DIR/'ea_algorithm_convergence.png'}")


if __name__ == "__main__":
    main()
