"""
Deeper diagnosis: is the problem with the EA, or with the data/models?
=======================================================================
1. Compute pairwise correlations between base model predictions.
   High correlation -> models make similar errors -> ensembling has
   little to gain.

2. Exhaustive search over all 2^M - 1 non-empty subsets, with equal
   weights. This gives the true global optimum (for equal-weight
   ensembles). If the EA already matches this, the EA is not the bottleneck.

3. For each ensemble size k = 1..M, report the best subset of size k.
   This shows whether more models would actually help.
"""
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

PRED = Path(__file__).parent / "predictions"
RES  = Path(__file__).parent / "results"
RES.mkdir(exist_ok=True)

val_preds  = np.load(PRED / "val_preds.npy")
test_preds = np.load(PRED / "test_preds.npy")
y_val      = np.load(PRED / "y_val.npy")
y_test     = np.load(PRED / "y_test.npy")
with open(PRED / "model_names.json") as f:
    names = json.load(f)
M = len(names)


# ------------------------------------------------------------------
# 1. Correlation matrix of base model predictions
# ------------------------------------------------------------------
print("=" * 70)
print("1.  PAIRWISE CORRELATION OF BASE MODEL PREDICTIONS  (validation)")
print("=" * 70)
corr = np.corrcoef(val_preds.T)  # shape (M, M)
corr_df = pd.DataFrame(corr, index=names, columns=names)
print(corr_df.round(3).to_string())
corr_df.to_csv(RES / "base_model_correlation.csv")

# Average pairwise correlation (off-diagonal)
mask_off = ~np.eye(M, dtype=bool)
print(f"\nMean pairwise correlation: {corr[mask_off].mean():.4f}")
print(f"Min  pairwise correlation: {corr[mask_off].min():.4f}")
print(f"Max  pairwise correlation: {corr[mask_off].max():.4f}")


# ------------------------------------------------------------------
# 2. Exhaustive search over equal-weight subsets
# ------------------------------------------------------------------
print("\n" + "=" * 70)
print("2.  EXHAUSTIVE SEARCH OVER ALL EQUAL-WEIGHT SUBSETS")
print("=" * 70)
print(f"Trying all {2**M - 1} non-empty subsets...")

records = []
for r in range(1, M + 1):
    for combo in combinations(range(M), r):
        mask = np.zeros(M, dtype=bool)
        mask[list(combo)] = True
        w = mask.astype(float) / mask.sum()
        val_auc  = roc_auc_score(y_val,  val_preds  @ w)
        test_auc = roc_auc_score(y_test, test_preds @ w)
        records.append({
            "k": r,
            "subset": tuple(names[i] for i in combo),
            "val_auc":  val_auc,
            "test_auc": test_auc,
        })

df = pd.DataFrame(records)

# 2a. Best subset overall (no penalty)
best_overall = df.sort_values("val_auc", ascending=False).iloc[0]
print(f"\nBest subset OVERALL by val AUC (no penalty):")
print(f"  k = {best_overall['k']}")
print(f"  subset  : {best_overall['subset']}")
print(f"  val AUC : {best_overall['val_auc']:.5f}")
print(f"  test AUC: {best_overall['test_auc']:.5f}")

# 2b. Best subset of each size k
print(f"\nBest subset of each size (validation AUC):")
print(f"{'k':>3} {'val_AUC':>9} {'test_AUC':>9}  models")
print("-" * 70)
for k in range(1, M + 1):
    best_k = df[df["k"] == k].sort_values("val_auc", ascending=False).iloc[0]
    print(f"{k:>3} {best_k['val_auc']:>9.5f} {best_k['test_auc']:>9.5f}  "
          f"{', '.join(best_k['subset'])}")

# 2c. Save full results
df.to_csv(RES / "exhaustive_subset_search.csv", index=False)
print(f"\nFull results saved: results/exhaustive_subset_search.csv")
print(f"({len(df)} subsets total)")


# ------------------------------------------------------------------
# 3. Marginal benefit of ensembling (gain over best single)
# ------------------------------------------------------------------
print("\n" + "=" * 70)
print("3.  MARGINAL BENEFIT OF ENSEMBLING")
print("=" * 70)
best_single_val_auc  = df[df["k"] == 1]["val_auc"].max()
best_single_test_auc = df[df["k"] == 1].sort_values("val_auc", ascending=False).iloc[0]["test_auc"]

print(f"Best single model (val AUC):  {best_single_val_auc:.5f}")
print(f"Best ensemble overall (val AUC): {best_overall['val_auc']:.5f}")
print(f"Gain on validation:  +{best_overall['val_auc']  - best_single_val_auc:.5f}")
print(f"Gain on test:        +{best_overall['test_auc'] - best_single_test_auc:.5f}")