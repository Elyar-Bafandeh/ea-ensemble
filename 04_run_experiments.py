"""
Step 4: Comprehensive Experiments
==================================
Runs all experiments needed for the IEEE paper:

  Experiment 5 — Ablation Study
    A1: EA without mask (weights only)
    A2: EA without complexity penalty (lambda = 0)
    A3: EA without elitism
    A4: High vs low mutation
    (A5 EA-vs-RandomSearch already in Step 3)

  Experiment 6 — Sensitivity Analysis
    pop_size in {20, 50, 100}
    mutation sigma in {0.05, 0.10, 0.20}
    lambda in {0.000, 0.005, 0.010, 0.020}

  Experiment 7 — Diversity Analysis
    pairwise prediction correlations of selected vs all models
    error correlation between selected models

  Multi-run stability
    Run EA with N_SEEDS different seeds, report mean +/- std

All results -> results/*.csv  and figures/*.png
"""

import json
import warnings
from copy import deepcopy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from baselines import random_search
from ea_core import GAConfig, Individual, evaluate, run_ga, init_population, repair, tournament_select, crossover, mutate

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------
# Paths and constants
# ------------------------------------------------------------------
PROJECT = Path(__file__).parent
PRED = PROJECT / "predictions"
RES = PROJECT / "results"
FIG = PROJECT / "figures"
RES.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

N_SEEDS = 10            # how many seeds for multi-run stability
DEFAULT_LAM = 0.01      # canonical lambda

# Plot styling — clean, paper-ready
plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 11,
    "axes.titleweight": "bold",
})


# ------------------------------------------------------------------
# Load data once
# ------------------------------------------------------------------
def load_predictions():
    val_preds  = np.load(PRED / "val_preds.npy")
    test_preds = np.load(PRED / "test_preds.npy")
    y_val      = np.load(PRED / "y_val.npy")
    y_test     = np.load(PRED / "y_test.npy")
    with open(PRED / "model_names.json") as f:
        names = json.load(f)
    return val_preds, test_preds, y_val, y_test, names


# ------------------------------------------------------------------
# Helper: run EA and return summary dict
# ------------------------------------------------------------------
def run_and_summarize(val_preds, y_val, test_preds, y_test, cfg, label=""):
    best, history = run_ga(val_preds, y_val, roc_auc_score, cfg)
    w = best.effective_weights()
    val_auc  = roc_auc_score(y_val,  val_preds  @ w)
    test_auc = roc_auc_score(y_test, test_preds @ w)
    return {
        "label": label,
        "k": best.k(),
        "val_auc": float(val_auc),
        "test_auc": float(test_auc),
        "fitness": float(best.fitness),
        "n_evaluations": history.n_evaluations,
        "weights": w.tolist(),
        "mask": best.mask.tolist(),
        "history_best": list(history.best_fitness),
        "history_mean": list(history.mean_fitness),
    }


# ==================================================================
# EXPERIMENT 5 — ABLATION STUDY
# ==================================================================
def run_ablation(val_preds, y_val, test_preds, y_test, names):
    """
    Custom EA variants for ablation. We re-implement the loop where
    needed (e.g. mask-locked-on, no elitism) since these aren't standard
    GAConfig switches.
    """
    print("\n" + "=" * 70)
    print("EXPERIMENT 5 — ABLATION STUDY")
    print("=" * 70)
    M = val_preds.shape[1]
    rows = []

    # --- Baseline: full EA (lam=0.01) ---
    print("\n[A0] Full EA (reference)...")
    cfg = GAConfig(pop_size=50, n_generations=60, lam=DEFAULT_LAM,
                   sigma=0.10, elitism=2, seed=42, verbose=False)
    res = run_and_summarize(val_preds, y_val, test_preds, y_test, cfg, "A0_Full_EA")
    rows.append(res)
    print(f"  k={res['k']}  val_AUC={res['val_auc']:.4f}  test_AUC={res['test_auc']:.4f}")

    # --- A1: EA without mask (weights only — mask always all-True) ---
    # We achieve this by running a custom loop where every individual has mask=ones.
    print("\n[A1] EA without mask (weights-only optimization)...")
    res_a1 = run_ea_no_mask(val_preds, y_val, test_preds, y_test,
                            n_gens=60, pop_size=50, lam=DEFAULT_LAM,
                            sigma=0.10, seed=42)
    res_a1["label"] = "A1_no_mask"
    rows.append(res_a1)
    print(f"  k={res_a1['k']}  val_AUC={res_a1['val_auc']:.4f}  test_AUC={res_a1['test_auc']:.4f}")

    # --- A2: EA without complexity penalty (lambda = 0) ---
    print("\n[A2] EA without complexity penalty (lambda=0)...")
    cfg = GAConfig(pop_size=50, n_generations=60, lam=0.0,
                   sigma=0.10, elitism=2, seed=42, verbose=False)
    res = run_and_summarize(val_preds, y_val, test_preds, y_test, cfg, "A2_no_penalty")
    rows.append(res)
    print(f"  k={res['k']}  val_AUC={res['val_auc']:.4f}  test_AUC={res['test_auc']:.4f}")

    # --- A3: EA without elitism ---
    print("\n[A3] EA without elitism...")
    cfg = GAConfig(pop_size=50, n_generations=60, lam=DEFAULT_LAM,
                   sigma=0.10, elitism=0, seed=42, verbose=False)
    res = run_and_summarize(val_preds, y_val, test_preds, y_test, cfg, "A3_no_elitism")
    rows.append(res)
    print(f"  k={res['k']}  val_AUC={res['val_auc']:.4f}  test_AUC={res['test_auc']:.4f}")

    # --- A4a: High mutation ---
    print("\n[A4a] EA with HIGH mutation (sigma=0.20, mask_flip=2/M)...")
    cfg = GAConfig(pop_size=50, n_generations=60, lam=DEFAULT_LAM,
                   sigma=0.20, mask_flip_prob=2.0 / M,
                   elitism=2, seed=42, verbose=False)
    res = run_and_summarize(val_preds, y_val, test_preds, y_test, cfg, "A4a_high_mutation")
    rows.append(res)
    print(f"  k={res['k']}  val_AUC={res['val_auc']:.4f}  test_AUC={res['test_auc']:.4f}")

    # --- A4b: Low mutation ---
    print("\n[A4b] EA with LOW mutation (sigma=0.05, mask_flip=0.5/M)...")
    cfg = GAConfig(pop_size=50, n_generations=60, lam=DEFAULT_LAM,
                   sigma=0.05, mask_flip_prob=0.5 / M,
                   elitism=2, seed=42, verbose=False)
    res = run_and_summarize(val_preds, y_val, test_preds, y_test, cfg, "A4b_low_mutation")
    rows.append(res)
    print(f"  k={res['k']}  val_AUC={res['val_auc']:.4f}  test_AUC={res['test_auc']:.4f}")

    # --- Persist ---
    df = pd.DataFrame([{
        "variant":  r["label"],
        "k":        r["k"],
        "val_auc":  round(r["val_auc"], 5),
        "test_auc": round(r["test_auc"], 5),
        "fitness":  round(r["fitness"], 5),
        "n_evals":  r["n_evaluations"],
        "selected": ", ".join(n for n, m in zip(names, r["mask"]) if m),
    } for r in rows])
    df.to_csv(RES / "ablation_results.csv", index=False)

    print("\nAblation summary:")
    print(df[["variant", "k", "val_auc", "test_auc", "fitness"]].to_string(index=False))

    return rows


# Custom EA variant: mask is always all-True (weights-only optimization)
def run_ea_no_mask(val_preds, y_val, test_preds, y_test,
                   n_gens=60, pop_size=50, lam=0.01,
                   sigma=0.10, seed=42, patience=15):
    rng = np.random.default_rng(seed)
    M = val_preds.shape[1]
    fixed_mask = np.ones(M, dtype=bool)

    def make_random():
        return Individual(mask=fixed_mask.copy(),
                          weights=rng.uniform(0.0, 1.0, size=M))

    pop = [make_random() for _ in range(pop_size)]
    for ind in pop:
        evaluate(ind, val_preds, y_val, roc_auc_score, lam)

    best_hist = []
    mean_hist = []
    n_eval = pop_size
    best_ever = max(pop, key=lambda x: x.fitness)
    no_improve = 0

    for gen in range(n_gens):
        elites = sorted(pop, key=lambda x: x.fitness, reverse=True)[:2]
        elites = [e.copy() for e in elites]

        offspring = []
        while len(offspring) < pop_size - 2:
            p1 = tournament_select(pop, rng, 3)
            p2 = tournament_select(pop, rng, 3)
            if rng.random() < 0.9:
                c1, c2 = crossover(p1, p2, rng)
            else:
                c1, c2 = p1.copy(), p2.copy()
            # Force mask to all-True (key change)
            c1.mask = fixed_mask.copy(); c2.mask = fixed_mask.copy()
            if rng.random() < 0.2: mutate(c1, rng, sigma, mask_flip_prob=0.0)
            if rng.random() < 0.2: mutate(c2, rng, sigma, mask_flip_prob=0.0)
            c1.mask = fixed_mask.copy(); c2.mask = fixed_mask.copy()  # re-lock after mutation
            repair(c1, rng); repair(c2, rng)
            c1.mask = fixed_mask.copy(); c2.mask = fixed_mask.copy()
            offspring.append(c1)
            if len(offspring) < pop_size - 2:
                offspring.append(c2)

        for ind in offspring:
            evaluate(ind, val_preds, y_val, roc_auc_score, lam)
        n_eval += len(offspring)

        pop = elites + offspring
        gen_best = max(pop, key=lambda x: x.fitness)
        best_hist.append(float(max(p.fitness for p in pop)))
        mean_hist.append(float(np.mean([p.fitness for p in pop])))

        if gen_best.fitness > best_ever.fitness:
            best_ever = gen_best.copy()
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= patience:
            break

    w = best_ever.effective_weights()
    return {
        "k": best_ever.k(),
        "val_auc": float(roc_auc_score(y_val,  val_preds  @ w)),
        "test_auc": float(roc_auc_score(y_test, test_preds @ w)),
        "fitness": float(best_ever.fitness),
        "n_evaluations": n_eval,
        "weights": w.tolist(),
        "mask": best_ever.mask.tolist(),
        "history_best": best_hist,
        "history_mean": mean_hist,
    }


# ==================================================================
# EXPERIMENT 6 — SENSITIVITY ANALYSIS
# ==================================================================
def run_sensitivity(val_preds, y_val, test_preds, y_test, names):
    print("\n" + "=" * 70)
    print("EXPERIMENT 6 — SENSITIVITY ANALYSIS")
    print("=" * 70)
    M = val_preds.shape[1]
    rows = []

    # --- Sweep 1: pop_size ---
    print("\n[S1] Population size sensitivity...")
    for pop_size in [20, 50, 100]:
        cfg = GAConfig(pop_size=pop_size, n_generations=60, lam=DEFAULT_LAM,
                       sigma=0.10, elitism=2, seed=42, verbose=False)
        res = run_and_summarize(val_preds, y_val, test_preds, y_test, cfg,
                                f"pop_size={pop_size}")
        rows.append({"sweep": "pop_size", "value": pop_size, **res})
        print(f"  pop={pop_size:3d}  k={res['k']}  val_AUC={res['val_auc']:.4f}  "
              f"test_AUC={res['test_auc']:.4f}")

    # --- Sweep 2: mutation sigma ---
    print("\n[S2] Mutation sigma sensitivity...")
    for sigma in [0.05, 0.10, 0.20]:
        cfg = GAConfig(pop_size=50, n_generations=60, lam=DEFAULT_LAM,
                       sigma=sigma, elitism=2, seed=42, verbose=False)
        res = run_and_summarize(val_preds, y_val, test_preds, y_test, cfg,
                                f"sigma={sigma}")
        rows.append({"sweep": "sigma", "value": sigma, **res})
        print(f"  sigma={sigma:.2f}  k={res['k']}  val_AUC={res['val_auc']:.4f}  "
              f"test_AUC={res['test_auc']:.4f}")

    # --- Sweep 3: lambda (complexity penalty) ---
    print("\n[S3] Lambda (complexity penalty) sensitivity...")
    for lam in [0.000, 0.005, 0.010, 0.020]:
        cfg = GAConfig(pop_size=50, n_generations=60, lam=lam,
                       sigma=0.10, elitism=2, seed=42, verbose=False)
        res = run_and_summarize(val_preds, y_val, test_preds, y_test, cfg,
                                f"lam={lam}")
        rows.append({"sweep": "lambda", "value": lam, **res})
        print(f"  lam={lam:.3f}  k={res['k']}  val_AUC={res['val_auc']:.4f}  "
              f"test_AUC={res['test_auc']:.4f}")

    # --- Persist ---
    df = pd.DataFrame([{
        "sweep":    r["sweep"],
        "value":    r["value"],
        "k":        r["k"],
        "val_auc":  round(r["val_auc"], 5),
        "test_auc": round(r["test_auc"], 5),
        "fitness":  round(r["fitness"], 5),
        "selected": ", ".join(n for n, m in zip(names, r["mask"]) if m),
    } for r in rows])
    df.to_csv(RES / "sensitivity_results.csv", index=False)

    return rows


# ==================================================================
# EXPERIMENT 7 — DIVERSITY ANALYSIS
# ==================================================================
def run_diversity_analysis(val_preds, y_val, names, ea_mask, ea_weights):
    print("\n" + "=" * 70)
    print("EXPERIMENT 7 — DIVERSITY ANALYSIS")
    print("=" * 70)
    M = val_preds.shape[1]

    # 1) Prediction correlation matrix
    corr = np.corrcoef(val_preds.T)
    pd.DataFrame(corr, index=names, columns=names).to_csv(
        RES / "diversity_prediction_correlation.csv")

    selected_idx = [i for i, m in enumerate(ea_mask) if m]
    not_selected_idx = [i for i in range(M) if i not in selected_idx]

    # Mean correlation among selected vs not-selected vs all
    def mean_offdiag(mat):
        n = mat.shape[0]
        if n < 2:
            return float("nan")
        mask = ~np.eye(n, dtype=bool)
        return float(mat[mask].mean())

    corr_selected = corr[np.ix_(selected_idx, selected_idx)]
    corr_all = corr
    print(f"\nMean pairwise correlation among SELECTED ({len(selected_idx)}): "
          f"{mean_offdiag(corr_selected):.4f}")
    print(f"Mean pairwise correlation across ALL ({M}):                 "
          f"{mean_offdiag(corr_all):.4f}")

    # 2) Error correlation (disagreement between models)
    # Convert probabilities to binary predictions; compute Pearson correlation
    bin_preds = (val_preds >= 0.5).astype(int)
    errors = (bin_preds != y_val[:, None]).astype(int)  # 1 = wrong, 0 = right
    err_corr = np.corrcoef(errors.T)
    pd.DataFrame(err_corr, index=names, columns=names).to_csv(
        RES / "diversity_error_correlation.csv")
    print(f"\nMean error-correlation among SELECTED: "
          f"{mean_offdiag(err_corr[np.ix_(selected_idx, selected_idx)]):.4f}")
    print(f"Mean error-correlation across ALL:    "
          f"{mean_offdiag(err_corr):.4f}")

    # 3) Why these models? Their individual val AUCs and weights
    individual_aucs = np.array([roc_auc_score(y_val, val_preds[:, i]) for i in range(M)])
    diversity_table = pd.DataFrame({
        "model":       names,
        "val_auc":     individual_aucs.round(4),
        "selected":    ea_mask,
        "ea_weight":   np.round(ea_weights, 4),
    })
    diversity_table.to_csv(RES / "diversity_selected_models.csv", index=False)
    print("\nSelected models' individual quality + EA weights:")
    print(diversity_table.to_string(index=False))


# ==================================================================
# MULTI-RUN STABILITY
# ==================================================================
def run_multi_seed(val_preds, y_val, test_preds, y_test, names, n_seeds=N_SEEDS):
    print("\n" + "=" * 70)
    print(f"MULTI-RUN STABILITY ({n_seeds} seeds)")
    print("=" * 70)

    runs = []
    histories = []
    for seed in range(n_seeds):
        cfg = GAConfig(pop_size=50, n_generations=60, lam=DEFAULT_LAM,
                       sigma=0.10, elitism=2, seed=seed, verbose=False)
        res = run_and_summarize(val_preds, y_val, test_preds, y_test, cfg,
                                f"seed_{seed}")
        runs.append(res)
        histories.append(res["history_best"])
        print(f"  seed={seed:2d}  k={res['k']}  val_AUC={res['val_auc']:.4f}  "
              f"test_AUC={res['test_auc']:.4f}")

    df = pd.DataFrame([{
        "seed":     i,
        "k":        r["k"],
        "val_auc":  round(r["val_auc"], 5),
        "test_auc": round(r["test_auc"], 5),
        "fitness":  round(r["fitness"], 5),
        "selected": ", ".join(n for n, m in zip(names, r["mask"]) if m),
    } for i, r in enumerate(runs)])
    df.to_csv(RES / "multi_run_results.csv", index=False)

    print("\nAggregate over seeds:")
    print(f"  Test AUC : mean={df['test_auc'].mean():.5f}  "
          f"std={df['test_auc'].std():.5f}  "
          f"min={df['test_auc'].min():.5f}  max={df['test_auc'].max():.5f}")
    print(f"  k        : mean={df['k'].mean():.2f}  "
          f"std={df['k'].std():.2f}  "
          f"min={df['k'].min()}  max={df['k'].max()}")

    return runs, histories


# ==================================================================
# FIGURES
# ==================================================================
def plot_convergence(history_best, history_mean, save_path):
    fig, ax = plt.subplots(figsize=(8, 5))
    gens = np.arange(1, len(history_best) + 1)
    ax.plot(gens, history_best, label="Best fitness",  linewidth=2)
    ax.plot(gens, history_mean, label="Mean fitness",  linewidth=2, alpha=0.75)
    ax.set_xlabel("Generation")
    ax.set_ylabel(r"Fitness  (AUC $-$ $\lambda \cdot k/M$)")
    ax.set_title("EA Convergence Curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path); plt.close(fig)


def plot_performance_vs_k(comparison_csv, save_path):
    df = pd.read_csv(comparison_csv)
    fig, ax = plt.subplots(figsize=(9, 5))
    methods = df["method"]
    ks      = df["k"]
    aucs    = df["test_auc"]
    bars = ax.bar(methods, aucs,
                  color=["#444" if m != "EA (ours)" else "#cc4125" for m in methods])
    for b, k, auc in zip(bars, ks, aucs):
        ax.text(b.get_x() + b.get_width() / 2, auc + 0.0008,
                f"k={k}\n{auc:.4f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Test AUC")
    ax.set_title("Test AUC by Method (annotation: ensemble size $k$)")
    ax.set_ylim(min(aucs) - 0.005, max(aucs) + 0.006)
    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(save_path); plt.close(fig)


def plot_lambda_tradeoff(sensitivity_rows, save_path):
    rows = [r for r in sensitivity_rows if r["sweep"] == "lambda"]
    rows = sorted(rows, key=lambda r: r["value"])
    lams      = [r["value"]    for r in rows]
    test_aucs = [r["test_auc"] for r in rows]
    ks        = [r["k"]        for r in rows]

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(lams, test_aucs, marker="o", color="#1f77b4", label="Test AUC", linewidth=2)
    ax1.set_xlabel(r"Complexity penalty  $\lambda$")
    ax1.set_ylabel("Test AUC", color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(lams, ks, marker="s", color="#d62728",
             label="Number of models  $k$", linewidth=2)
    ax2.set_ylabel("k (selected models)", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")
    ax2.spines["top"].set_visible(False)
    ax2.set_yticks(range(0, max(ks) + 2))

    ax1.set_title(r"Trade-off: complexity penalty $\lambda$ vs (Test AUC, $k$)")
    fig.tight_layout()
    fig.savefig(save_path); plt.close(fig)


def plot_correlation_heatmap(val_preds, names, save_path):
    corr = np.corrcoef(val_preds.T)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr, vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_yticklabels(names)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{corr[i,j]:.2f}", ha="center", va="center",
                    color="white" if corr[i, j] < 0.7 else "black", fontsize=8)
    ax.set_title("Base Model Prediction Correlation (validation)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(save_path); plt.close(fig)


def plot_weight_distribution(weights, names, save_path, title="EA Final Weights"):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    colors = ["#cc4125" if w > 0 else "#cccccc" for w in weights]
    bars = ax.bar(names, weights, color=colors)
    for b, w in zip(bars, weights):
        if w > 0:
            ax.text(b.get_x() + b.get_width() / 2, w + 0.01,
                    f"{w:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Weight")
    ax.set_title(title)
    ax.set_ylim(0, max(weights) * 1.20 if max(weights) > 0 else 1)
    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(save_path); plt.close(fig)


def plot_multi_run(histories, save_path):
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, h in enumerate(histories):
        ax.plot(np.arange(1, len(h) + 1), h, alpha=0.5, linewidth=1.2,
                label=f"seed {i}" if i < 3 else None)
    # mean curve over seeds (truncated to shortest)
    min_len = min(len(h) for h in histories)
    mean_curve = np.mean([h[:min_len] for h in histories], axis=0)
    ax.plot(np.arange(1, min_len + 1), mean_curve,
            color="black", linewidth=2.5, label="Mean across seeds")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Best fitness")
    ax.set_title(f"Multi-run Stability ({len(histories)} seeds)")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(save_path); plt.close(fig)


# ==================================================================
# MAIN
# ==================================================================
def main():
    val_preds, test_preds, y_val, y_test, names = load_predictions()
    M = val_preds.shape[1]
    print(f"Loaded predictions: M={M}, val={val_preds.shape}, test={test_preds.shape}")
    print(f"Models: {names}")

    # Load EA's canonical result for plotting
    with open(RES / "ea_best_individual.json") as f:
        ea_record = json.load(f)
    ea_mask    = np.array(ea_record["mask"], dtype=bool)
    ea_weights = np.array(ea_record["effective_weights"])

    # --- Experiment 5 ---
    ablation_rows = run_ablation(val_preds, y_val, test_preds, y_test, names)

    # --- Experiment 6 ---
    sensitivity_rows = run_sensitivity(val_preds, y_val, test_preds, y_test, names)

    # --- Experiment 7 ---
    run_diversity_analysis(val_preds, y_val, names, ea_mask, ea_weights)

    # --- Multi-run stability ---
    multi_runs, multi_histories = run_multi_seed(val_preds, y_val,
                                                  test_preds, y_test, names,
                                                  n_seeds=N_SEEDS)

    # --- Figures ---
    print("\n" + "=" * 70)
    print("GENERATING FIGURES")
    print("=" * 70)

    # 1. Convergence (already exists, regenerate with paper styling)
    with open(RES / "ea_history.json") as f:
        hist = json.load(f)
    plot_convergence(hist["best_fitness"], hist["mean_fitness"],
                     FIG / "fig_convergence.png")
    print(f"  ✓ {FIG/'fig_convergence.png'}")

    # 2. Performance vs k
    plot_performance_vs_k(RES / "all_methods_comparison.csv",
                          FIG / "fig_performance_vs_k.png")
    print(f"  ✓ {FIG/'fig_performance_vs_k.png'}")

    # 3. Lambda trade-off
    plot_lambda_tradeoff(sensitivity_rows, FIG / "fig_lambda_tradeoff.png")
    print(f"  ✓ {FIG/'fig_lambda_tradeoff.png'}")

    # 4. Correlation heatmap
    plot_correlation_heatmap(val_preds, names, FIG / "fig_correlation_heatmap.png")
    print(f"  ✓ {FIG/'fig_correlation_heatmap.png'}")

    # 5. Weight distribution (EA final)
    plot_weight_distribution(ea_weights, names, FIG / "fig_weight_distribution.png",
                             title="EA Final Weights (canonical run, λ=0.01)")
    print(f"  ✓ {FIG/'fig_weight_distribution.png'}")

    # 6. Multi-run convergence overlay
    plot_multi_run(multi_histories, FIG / "fig_multi_run_stability.png")
    print(f"  ✓ {FIG/'fig_multi_run_stability.png'}")

    print("\nAll experiments complete. Tables in results/, figures in figures/.")


if __name__ == "__main__":
    main()