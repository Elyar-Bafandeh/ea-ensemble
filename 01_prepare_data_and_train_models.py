"""
Step 1: Data Preparation and Base Model Training (Forest Cover Type)
=====================================================================
This script:
  1. Loads the Forest Cover Type dataset via sklearn.datasets.fetch_covtype.
  2. Reduces it to a BINARY classification: class 1 (Spruce/Fir) vs class 2
     (Lodgepole Pine), the two most common cover types (~85% of records).
  3. Takes a stratified subsample of N_TOTAL records to keep training and
     prediction tractable for SVM_RBF and kNN.
  4. Splits into train / validation / test (60 / 20 / 20, stratified).
  5. Scales numeric features (binary one-hots already 0/1, but we scale
     numerics like Elevation/Slope which span very different ranges).
  6. Trains M=10 diverse base models on the training set.
  7. Caches their predictions on validation and test sets as numpy arrays.

Outputs (same paths as before, the EA is dataset-agnostic):
  - data/covtype_processed.npz
  - models/<model_name>.pkl
  - predictions/val_preds.npy, test_preds.npy
  - predictions/y_val.npy, y_test.npy
  - predictions/model_names.json
  - results/base_model_scores.csv
"""

import json
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_covtype
from sklearn.ensemble import (
    ExtraTreesClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import lightgbm as lgb
import xgboost as xgb

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
PRED_DIR = PROJECT_ROOT / "predictions"
RESULTS_DIR = PROJECT_ROOT / "results"

RANDOM_STATE = 42
N_TOTAL = 40_000   # subsample size; tune lower if SVM is slow on your machine


# ------------------------------------------------------------------
# 1. Load and preprocess data
# ------------------------------------------------------------------
def load_data() -> tuple[np.ndarray, np.ndarray]:
    """
    Fetch Forest Cover Type, keep only classes 1 and 2 (binary problem),
    take a stratified subsample to speed up training.
    """
    print("[1/5] Loading Forest Cover Type dataset...")
    bunch = fetch_covtype(as_frame=False)
    X_full, y_full = bunch.data, bunch.target  # y in {1, ..., 7}
    print(f"      Full dataset: {X_full.shape}, classes: {np.unique(y_full)}")

    # Keep only classes 1 and 2 (binary task)
    mask = (y_full == 1) | (y_full == 2)
    X = X_full[mask]
    y = (y_full[mask] == 2).astype(int)   # 1 = Lodgepole Pine, 0 = Spruce/Fir
    print(f"      After binary filter (classes 1 vs 2): {X.shape}, "
          f"positive (class 2) ratio: {y.mean():.3f}")

    # Stratified subsample for tractable SVM/kNN training
    if N_TOTAL is not None and N_TOTAL < len(y):
        X, _, y, _ = train_test_split(
            X, y, train_size=N_TOTAL, stratify=y, random_state=RANDOM_STATE
        )
        print(f"      After subsampling to N={N_TOTAL}: {X.shape}, "
              f"positive ratio: {y.mean():.3f}")
    return X, y


# ------------------------------------------------------------------
# 2. Define base models (same diverse 10-model lineup)
# ------------------------------------------------------------------
def get_base_models() -> dict:
    """
    10 diverse base models from very different algorithm families.
    Diversity in family => diversity in errors => ensembling helps.
    """
    return {
        "LogReg":       LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "RandomForest": RandomForestClassifier(n_estimators=200, max_depth=12, n_jobs=-1, random_state=RANDOM_STATE),
        "ExtraTrees":   ExtraTreesClassifier(n_estimators=200, max_depth=12, n_jobs=-1, random_state=RANDOM_STATE),
        "XGBoost":      xgb.XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.1, eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1),
        "LightGBM":     lgb.LGBMClassifier(n_estimators=200, max_depth=5, learning_rate=0.1, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1),
        "SVM_RBF":      SVC(kernel="rbf", C=1.0, probability=True, random_state=RANDOM_STATE),
        "MLP":          MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=200, random_state=RANDOM_STATE),
        "kNN":          KNeighborsClassifier(n_neighbors=15, n_jobs=-1),
        "GaussianNB":   GaussianNB(),
        "DecisionTree": DecisionTreeClassifier(max_depth=6, random_state=RANDOM_STATE),
    }


# ------------------------------------------------------------------
# 3. Train, evaluate, cache
# ------------------------------------------------------------------
def evaluate_model(name: str, y_true: np.ndarray, y_proba: np.ndarray) -> dict:
    y_pred = (y_proba >= 0.5).astype(int)
    return {
        "model": name,
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_proba),
        "pr_auc": average_precision_score(y_true, y_proba),
        "log_loss": log_loss(y_true, y_proba),
    }


def main():
    DATA_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)
    PRED_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    # --- Load data ----------------------------------------------------------
    X, y = load_data()

    # --- Splits -------------------------------------------------------------
    print("[2/5] Splitting into train / val / test (60 / 20 / 20)...")
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE,
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.25,
        stratify=y_trainval, random_state=RANDOM_STATE,
    )
    print(f"      train: {X_train.shape}, val: {X_val.shape}, test: {X_test.shape}")

    # --- Scale features ----------------------------------------------------
    scaler = StandardScaler()
    scaler.fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_val_s   = scaler.transform(X_val)
    X_test_s  = scaler.transform(X_test)

    np.savez(
        DATA_DIR / "covtype_processed.npz",
        X_train=X_train_s, y_train=y_train,
        X_val=X_val_s,     y_val=y_val,
        X_test=X_test_s,   y_test=y_test,
    )

    # --- Train base models -------------------------------------------------
    print("[3/5] Training 10 base models (this may take a few minutes)...")
    models = get_base_models()
    val_preds_list = []
    test_preds_list = []
    model_names = []
    scores = []

    for name, model in models.items():
        print(f"      Training {name}...", end=" ", flush=True)
        model.fit(X_train_s, y_train)
        val_proba  = model.predict_proba(X_val_s)[:,  1]
        test_proba = model.predict_proba(X_test_s)[:, 1]

        val_preds_list.append(val_proba)
        test_preds_list.append(test_proba)
        model_names.append(name)

        val_score  = evaluate_model(name, y_val,  val_proba)
        test_score = evaluate_model(name, y_test, test_proba)
        scores.append({
            **{f"val_{k}":  v for k, v in val_score.items()  if k != "model"},
            **{f"test_{k}": v for k, v in test_score.items() if k != "model"},
            "model": name,
        })
        print(f"val AUC={val_score['roc_auc']:.4f}  test AUC={test_score['roc_auc']:.4f}")

        with open(MODELS_DIR / f"{name}.pkl", "wb") as f:
            pickle.dump(model, f)

    # --- Stack predictions into matrices -----------------------------------
    val_preds  = np.column_stack(val_preds_list)
    test_preds = np.column_stack(test_preds_list)

    print("[4/5] Caching prediction matrices...")
    print(f"      val_preds shape:  {val_preds.shape}")
    print(f"      test_preds shape: {test_preds.shape}")

    np.save(PRED_DIR / "val_preds.npy",  val_preds)
    np.save(PRED_DIR / "test_preds.npy", test_preds)
    np.save(PRED_DIR / "y_val.npy",      y_val)
    np.save(PRED_DIR / "y_test.npy",     y_test)
    with open(PRED_DIR / "model_names.json", "w") as f:
        json.dump(model_names, f, indent=2)

    print("[5/5] Saving base model scores...")
    scores_df = pd.DataFrame(scores)
    cols = ["model"] + [c for c in scores_df.columns if c != "model"]
    scores_df = scores_df[cols]
    scores_df.to_csv(RESULTS_DIR / "base_model_scores.csv", index=False)

    print("\n" + "=" * 70)
    print("BASE MODEL PERFORMANCE (test set)")
    print("=" * 70)
    print(scores_df[["model", "test_roc_auc", "test_f1", "test_log_loss"]]
          .round(4).to_string(index=False))
    print("\nDone. Cached predictions are ready for the EA.")


if __name__ == "__main__":
    main()