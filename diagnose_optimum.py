"""
Diagnostic: try several hand-crafted ensembles to see if EA found
the true global optimum or got stuck at single-XGBoost.
"""
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

PRED = Path(__file__).parent / "predictions"

val_preds  = np.load(PRED / "val_preds.npy")
y_val      = np.load(PRED / "y_val.npy")
test_preds = np.load(PRED / "test_preds.npy")
y_test     = np.load(PRED / "y_test.npy")
with open(PRED / "model_names.json") as f:
    names = json.load(f)
M = len(names)
LAM = 0.01

def fitness(mask, weights, preds=val_preds, y=y_val):
    w = np.asarray(weights, dtype=float) * np.asarray(mask, dtype=float)
    s = w.sum()
    if s == 0:
        return -np.inf, 0.0
    w = w / s
    pred = preds @ w
    auc = roc_auc_score(y, pred)
    k = int(np.sum(mask))
    return auc - LAM * (k / M), auc

print(f"M={M}, models: {names}")
print(f"Lambda penalty: {LAM}")
print()

# 1. Each single model
print("Single-model fitness on val (penalty included):")
print(f"{'Model':<14} {'AUC':>8} {'Fitness':>10}")
for i, n in enumerate(names):
    mask = np.zeros(M); mask[i] = 1
    fit, auc = fitness(mask, np.ones(M))
    print(f"  {n:<12} {auc:8.5f} {fit:10.5f}")

# 2. All-on equal weights
mask = np.ones(M)
fit, auc = fitness(mask, np.ones(M))
print(f"\nAll 8 equal weights:    AUC={auc:.5f}  fit={fit:.5f}  (k=8)")

# 3. Top-3 boostings equal
mask = np.zeros(M)
for n in ["XGBoost", "LightGBM", "GradBoost"]:
    mask[names.index(n)] = 1
fit, auc = fitness(mask, np.ones(M))
print(f"XGB+LGB+GB equal:       AUC={auc:.5f}  fit={fit:.5f}  (k=3)")

# 4. XGBoost + LightGBM equal
mask = np.zeros(M)
for n in ["XGBoost", "LightGBM"]:
    mask[names.index(n)] = 1
fit, auc = fitness(mask, np.ones(M))
print(f"XGB+LGB equal:          AUC={auc:.5f}  fit={fit:.5f}  (k=2)")

# 5. XGBoost + LightGBM + LogReg
mask = np.zeros(M)
for n in ["XGBoost", "LightGBM", "LogReg"]:
    mask[names.index(n)] = 1
fit, auc = fitness(mask, np.ones(M))
print(f"XGB+LGB+LogReg equal:   AUC={auc:.5f}  fit={fit:.5f}  (k=3)")

# 6. EXHAUSTIVE: best subset (equal weights) over all 2^8 - 1 subsets
print(f"\nExhaustive search over all {2**M - 1} non-empty subsets (equal weights):")
best_fit = -np.inf
best_subset = None
best_auc = None
for r in range(1, M+1):
    for combo in combinations(range(M), r):
        mask = np.zeros(M)
        mask[list(combo)] = 1
        fit, auc = fitness(mask, np.ones(M))
        if fit > best_fit:
            best_fit = fit
            best_subset = combo
            best_auc = auc
print(f"  Best subset (equal weights): {[names[i] for i in best_subset]}")
print(f"  k={len(best_subset)}, AUC={best_auc:.5f}, fitness={best_fit:.5f}")