"""
baselines.py — Standard ensemble baselines.

Each baseline takes cached validation/test prediction matrices and returns
an EnsembleResult: the effective weight vector (over all M base models) and
test predictions. They are deliberately simple, side-by-side comparable, and
use ONLY validation predictions for any tuning / model choice.

Baselines:
  - best_single             : pick the single model with highest val AUC
  - simple_average          : equal weights over all M models
  - val_weighted_average    : weights proportional to (val_score - min)
  - greedy_selection        : Caruana et al. 2004 forward selection with replacement
  - stacking                : Logistic Regression meta-learner over base preds
  - random_search           : sample (mask, weights) pairs uniformly,
                              keep the one with highest fitness
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


@dataclass
class EnsembleResult:
    name: str
    weights: np.ndarray            # length M, sum to 1, zero for unused models
    selected: np.ndarray           # bool length M
    val_auc: float
    test_auc: float
    k: int                         # number of selected models

    @property
    def selected_names(self) -> list:
        return None  # filled in by the caller using model_names


def _normalize(w: np.ndarray) -> np.ndarray:
    s = w.sum()
    return w / s if s > 0 else np.ones_like(w) / len(w)


def _evaluate(
    weights: np.ndarray,
    val_preds: np.ndarray, y_val: np.ndarray,
    test_preds: np.ndarray, y_test: np.ndarray,
) -> tuple[float, float]:
    val_auc  = roc_auc_score(y_val,  val_preds  @ weights)
    test_auc = roc_auc_score(y_test, test_preds @ weights)
    return val_auc, test_auc


# ------------------------------------------------------------------
# 1. Best single model
# ------------------------------------------------------------------
def best_single(
    val_preds: np.ndarray, y_val: np.ndarray,
    test_preds: np.ndarray, y_test: np.ndarray,
) -> EnsembleResult:
    M = val_preds.shape[1]
    val_aucs = np.array([roc_auc_score(y_val, val_preds[:, i]) for i in range(M)])
    best_i = int(val_aucs.argmax())
    weights = np.zeros(M); weights[best_i] = 1.0
    selected = np.zeros(M, dtype=bool); selected[best_i] = True
    val_auc, test_auc = _evaluate(weights, val_preds, y_val, test_preds, y_test)
    return EnsembleResult("Best Single", weights, selected, val_auc, test_auc, k=1)


# ------------------------------------------------------------------
# 2. Simple average
# ------------------------------------------------------------------
def simple_average(
    val_preds: np.ndarray, y_val: np.ndarray,
    test_preds: np.ndarray, y_test: np.ndarray,
) -> EnsembleResult:
    M = val_preds.shape[1]
    weights = np.ones(M) / M
    selected = np.ones(M, dtype=bool)
    val_auc, test_auc = _evaluate(weights, val_preds, y_val, test_preds, y_test)
    return EnsembleResult("Simple Average", weights, selected, val_auc, test_auc, k=M)


# ------------------------------------------------------------------
# 3. Validation-score weighted average
# ------------------------------------------------------------------
def val_weighted_average(
    val_preds: np.ndarray, y_val: np.ndarray,
    test_preds: np.ndarray, y_test: np.ndarray,
) -> EnsembleResult:
    """
    Weight model i proportionally to (val_AUC_i - 0.5), so a model that is
    no better than chance gets near-zero weight. This is a stronger baseline
    than simple averaging when models vary in quality.
    """
    M = val_preds.shape[1]
    val_aucs = np.array([roc_auc_score(y_val, val_preds[:, i]) for i in range(M)])
    raw = np.clip(val_aucs - 0.5, 0.0, None)
    weights = _normalize(raw)
    selected = weights > 0
    val_auc, test_auc = _evaluate(weights, val_preds, y_val, test_preds, y_test)
    return EnsembleResult("Val-Weighted Avg", weights, selected, val_auc, test_auc,
                          k=int(selected.sum()))


# ------------------------------------------------------------------
# 4. Greedy ensemble selection (Caruana et al. 2004, with replacement)
# ------------------------------------------------------------------
def greedy_selection(
    val_preds: np.ndarray, y_val: np.ndarray,
    test_preds: np.ndarray, y_test: np.ndarray,
    n_steps: int = 50,
) -> EnsembleResult:
    """
    Forward stepwise selection. At each step add the model whose inclusion
    in the running average maximizes validation AUC. Sampling WITH
    replacement (i.e. a model can be picked multiple times) gives effective
    integer weights. Stops at n_steps total picks.
    """
    M = val_preds.shape[1]
    counts = np.zeros(M, dtype=int)
    current_sum = np.zeros(val_preds.shape[0])
    n_added = 0

    for _ in range(n_steps):
        best_auc = -np.inf
        best_i = None
        for i in range(M):
            trial = (current_sum + val_preds[:, i]) / (n_added + 1)
            auc = roc_auc_score(y_val, trial)
            if auc > best_auc:
                best_auc = auc
                best_i = i
        counts[best_i] += 1
        current_sum = current_sum + val_preds[:, best_i]
        n_added += 1

    weights = counts / counts.sum()
    selected = counts > 0
    val_auc, test_auc = _evaluate(weights, val_preds, y_val, test_preds, y_test)
    return EnsembleResult("Greedy Selection", weights, selected, val_auc, test_auc,
                          k=int(selected.sum()))


# ------------------------------------------------------------------
# 5. Stacking with Logistic Regression meta-learner
# ------------------------------------------------------------------
def stacking_lr(
    val_preds: np.ndarray, y_val: np.ndarray,
    test_preds: np.ndarray, y_test: np.ndarray,
) -> EnsembleResult:
    """
    Train a Logistic Regression meta-model on validation predictions.
    The meta-coefficients (after softmax-style normalization) act as
    effective ensemble weights. This is the standard 'stacking' baseline.

    Note: Logistic Regression coefficients can be negative; we report the
    raw normalized absolute values for compactness comparison, but the
    meta-model itself uses the linear combination directly to predict.
    """
    meta = LogisticRegression(max_iter=2000, C=1.0)
    meta.fit(val_preds, y_val)
    val_pred  = meta.predict_proba(val_preds)[:,  1]
    test_pred = meta.predict_proba(test_preds)[:, 1]
    val_auc  = roc_auc_score(y_val,  val_pred)
    test_auc = roc_auc_score(y_test, test_pred)

    # Effective "weights" for reporting: |coef| normalized
    coefs = meta.coef_.ravel()
    raw = np.abs(coefs)
    weights = _normalize(raw)
    selected = raw > 1e-6   # essentially always all-on for L2-LR
    return EnsembleResult("Stacking (LR)", weights, selected, val_auc, test_auc,
                          k=int(selected.sum()))


# ------------------------------------------------------------------
# 6. Random search (equal-budget comparator)
# ------------------------------------------------------------------
def random_search(
    val_preds: np.ndarray, y_val: np.ndarray,
    test_preds: np.ndarray, y_test: np.ndarray,
    n_trials: int = 2500,
    lam: float = 0.01,
    seed: int = 42,
) -> EnsembleResult:
    """
    Sample n_trials random (mask, weights) pairs uniformly. Use the same
    fitness as the EA (AUC - lambda * k/M) so the comparison is fair.
    Returns the trial with highest fitness; we report its raw val/test AUC
    (without the penalty) for table comparability.
    """
    rng = np.random.default_rng(seed)
    M = val_preds.shape[1]
    best_fit = -np.inf
    best_w = None
    best_mask = None

    for _ in range(n_trials):
        mask = rng.random(M) < 0.5
        if not mask.any():
            mask[rng.integers(0, M)] = True
        raw_w = rng.uniform(0.0, 1.0, size=M)
        w_eff = mask.astype(float) * raw_w
        s = w_eff.sum()
        if s <= 0:
            continue
        w_eff = w_eff / s
        auc = roc_auc_score(y_val, val_preds @ w_eff)
        k = int(mask.sum())
        fit = auc - lam * (k / M)
        if fit > best_fit:
            best_fit = fit
            best_w = w_eff
            best_mask = mask.copy()

    val_auc, test_auc = _evaluate(best_w, val_preds, y_val, test_preds, y_test)
    return EnsembleResult("Random Search", best_w, best_mask, val_auc, test_auc,
                          k=int(best_mask.sum()))