"""
Quick lambda sensitivity test: run the EA with several lambda values
and see how the selected subset changes.
"""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from ea_core import GAConfig, run_ga

PRED = Path(__file__).parent / "predictions"
val_preds  = np.load(PRED / "val_preds.npy")
test_preds = np.load(PRED / "test_preds.npy")
y_val      = np.load(PRED / "y_val.npy")
y_test     = np.load(PRED / "y_test.npy")
with open(PRED / "model_names.json") as f:
    names = json.load(f)
M = len(names)

results = []
for lam in [0.0, 0.005, 0.01, 0.02]:
    print(f"\n{'='*60}\nRunning EA with lambda = {lam}\n{'='*60}")
    cfg = GAConfig(
        pop_size=50, n_generations=60,
        cx_prob=0.9, mut_prob=0.2,
        tournament_k=3, elitism=2,
        sigma=0.10, lam=lam,
        early_stop_patience=15, seed=42,
        verbose=False,
    )
    best, hist = run_ga(val_preds, y_val, roc_auc_score, cfg)
    w_eff = best.effective_weights()
    val_pred = val_preds @ w_eff
    test_pred = test_preds @ w_eff
    val_auc  = roc_auc_score(y_val,  val_pred)
    test_auc = roc_auc_score(y_test, test_pred)
    selected = [(names[i], float(w_eff[i])) for i in range(M) if best.mask[i]]
    print(f"  k = {best.k()}/{M}  fitness = {best.fitness:.5f}")
    print(f"  val AUC = {val_auc:.5f}  test AUC = {test_auc:.5f}")
    print(f"  Selected:")
    for n, w in selected:
        print(f"    {n:<14} {w:.4f}")
    results.append({
        "lam": lam, "k": best.k(),
        "fitness": float(best.fitness),
        "val_auc": float(val_auc),
        "test_auc": float(test_auc),
        "selected": selected,
    })

print("\n\nSUMMARY:")
print(f"{'lambda':>8} {'k':>3} {'val_AUC':>9} {'test_AUC':>9} {'fitness':>9}  selected")
for r in results:
    sel_names = ", ".join(n for n, _ in r["selected"])
    print(f"{r['lam']:>8.3f} {r['k']:>3d} {r['val_auc']:>9.5f} "
          f"{r['test_auc']:>9.5f} {r['fitness']:>9.5f}  {sel_names}")