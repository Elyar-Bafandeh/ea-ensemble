"""
Step 3: Baseline Methods + EA Comparison
=========================================
Run all standard ensemble baselines on the same cached predictions,
plus the EA's stored best result, and produce one comparison table.

Outputs:
  - results/all_methods_comparison.csv   : main results table
  - results/all_methods_weights.json     : weight vectors for each method
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    log_loss,
    roc_auc_score,
)

from baselines import (
    best_single,
    greedy_selection,
    random_search,
    simple_average,
    stacking_lr,
    val_weighted_average,
)
from ea_core import GAConfig, run_ga

PROJECT_ROOT = Path(__file__).parent
PRED = PROJECT_ROOT / "predictions"
RESULTS = PROJECT_ROOT / "results"


def full_test_metrics(weights: np.ndarray, test_preds: np.ndarray, y_test: np.ndarray) -> dict:
    """Compute the full battery of test metrics for one weight vector."""
    pred = test_preds @ weights
    y_hat = (pred >= 0.5).astype(int)
    return {
        "accuracy": accuracy_score(y_test, y_hat),
        "f1":       f1_score(y_test, y_hat),
        "roc_auc":  roc_auc_score(y_test, pred),
        "pr_auc":   average_precision_score(y_test, pred),
        "log_loss": log_loss(y_test, pred),
    }


def main():
    # --- Load data ---------------------------------------------------------
    val_preds  = np.load(PRED / "val_preds.npy")
    test_preds = np.load(PRED / "test_preds.npy")
    y_val      = np.load(PRED / "y_val.npy")
    y_test     = np.load(PRED / "y_test.npy")
    with open(PRED / "model_names.json") as f:
        model_names = json.load(f)
    M = val_preds.shape[1]

    print(f"Loaded predictions: M={M} models, "
          f"val={val_preds.shape}, test={test_preds.shape}")
    print(f"Models: {model_names}\n")

    # --- Run all baselines -------------------------------------------------
    print("Running baselines...")
    methods = []

    methods.append(best_single(val_preds, y_val, test_preds, y_test))
    print(f"  ✓ {methods[-1].name:<22} k={methods[-1].k:2d}  test_AUC={methods[-1].test_auc:.4f}")

    methods.append(simple_average(val_preds, y_val, test_preds, y_test))
    print(f"  ✓ {methods[-1].name:<22} k={methods[-1].k:2d}  test_AUC={methods[-1].test_auc:.4f}")

    methods.append(val_weighted_average(val_preds, y_val, test_preds, y_test))
    print(f"  ✓ {methods[-1].name:<22} k={methods[-1].k:2d}  test_AUC={methods[-1].test_auc:.4f}")

    methods.append(greedy_selection(val_preds, y_val, test_preds, y_test, n_steps=50))
    print(f"  ✓ {methods[-1].name:<22} k={methods[-1].k:2d}  test_AUC={methods[-1].test_auc:.4f}")

    methods.append(stacking_lr(val_preds, y_val, test_preds, y_test))
    print(f"  ✓ {methods[-1].name:<22} k={methods[-1].k:2d}  test_AUC={methods[-1].test_auc:.4f}")

    # Equal-budget random search: pop_size 50 * 60 generations = 3000 evals
    # Use the EA's actual evaluation count for an exact-budget comparison
    methods.append(random_search(val_preds, y_val, test_preds, y_test,
                                 n_trials=2500, lam=0.01, seed=42))
    print(f"  ✓ {methods[-1].name:<22} k={methods[-1].k:2d}  test_AUC={methods[-1].test_auc:.4f}")

    # --- Run EA (canonical lam=0.01 setting) -------------------------------
    print("\nRunning EA (lam=0.01, the canonical setting)...")
    cfg = GAConfig(
        pop_size=50, n_generations=60,
        cx_prob=0.9, mut_prob=0.2,
        tournament_k=3, elitism=2,
        sigma=0.10, lam=0.01,
        early_stop_patience=15, seed=42,
        verbose=False,
    )
    best, history = run_ga(val_preds, y_val, roc_auc_score, cfg)
    w_eff = best.effective_weights()
    val_auc  = roc_auc_score(y_val,  val_preds  @ w_eff)
    test_auc = roc_auc_score(y_test, test_preds @ w_eff)
    from baselines import EnsembleResult
    ea_result = EnsembleResult(
        name="EA (ours)",
        weights=w_eff,
        selected=best.mask.copy(),
        val_auc=val_auc, test_auc=test_auc,
        k=best.k(),
    )
    methods.append(ea_result)
    print(f"  ✓ EA                  k={best.k():2d}  test_AUC={test_auc:.4f}  "
          f"(evaluations: {history.n_evaluations})")

    # --- Build comparison table -------------------------------------------
    print("\nBuilding comparison table...")
    rows = []
    weights_record = {}
    for m in methods:
        metrics = full_test_metrics(m.weights, test_preds, y_test)
        rows.append({
            "method":   m.name,
            "k":        m.k,
            "M":        M,
            "val_auc":  m.val_auc,
            "test_auc": metrics["roc_auc"],
            "test_f1":  metrics["f1"],
            "test_pr_auc":   metrics["pr_auc"],
            "test_log_loss": metrics["log_loss"],
            "test_acc": metrics["accuracy"],
            "selected_models": ", ".join(
                n for n, s in zip(model_names, m.selected) if s
            ),
        })
        weights_record[m.name] = {
            "weights": m.weights.tolist(),
            "selected": m.selected.tolist(),
            "model_names": model_names,
        }

    df = pd.DataFrame(rows)
    df = df[["method", "k", "M",
             "val_auc", "test_auc", "test_f1", "test_pr_auc",
             "test_log_loss", "test_acc", "selected_models"]]
    df.to_csv(RESULTS / "all_methods_comparison.csv", index=False)
    with open(RESULTS / "all_methods_weights.json", "w") as f:
        json.dump(weights_record, f, indent=2)

    # --- Pretty print ------------------------------------------------------
    print("\n" + "=" * 92)
    print("ALL METHODS — TEST SET COMPARISON")
    print("=" * 92)
    summary = df[["method", "k", "test_auc", "test_f1",
                  "test_pr_auc", "test_log_loss"]].copy()
    for col in ["test_auc", "test_f1", "test_pr_auc", "test_log_loss"]:
        summary[col] = summary[col].round(4)
    print(summary.to_string(index=False))

    print("\n" + "=" * 92)
    print("SELECTED MODELS PER METHOD")
    print("=" * 92)
    for _, row in df.iterrows():
        print(f"  {row['method']:<22} (k={row['k']:>2}/{row['M']}): {row['selected_models']}")

    print(f"\nSaved: {RESULTS/'all_methods_comparison.csv'}")
    print(f"Saved: {RESULTS/'all_methods_weights.json'}")


if __name__ == "__main__":
    main()