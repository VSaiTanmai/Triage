"""
Trains LightGBM on all labeled attack data across 10 log types.
Uses Optuna for hyperparameter tuning with GPU acceleration.
Validates per source type to catch per-source blind spots.
"""
import pandas as pd
import numpy as np
import lightgbm as lgb
import optuna
import joblib
import os
import sys
import subprocess
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (roc_auc_score, classification_report,
                              confusion_matrix, f1_score)

def log(msg):
    print(msg, flush=True)

BASE   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(BASE, "models")
os.makedirs(MODELS, exist_ok=True)


def detect_gpu():
    """Detect GPU and return device config for LightGBM."""
    try:
        result = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=5)
        if result.returncode == 0:
            test_data = lgb.Dataset(np.random.rand(100, 5), label=np.random.randint(0, 2, 100))
            test_data.construct()
            test_params = {"device_type": "gpu", "gpu_use_dp": False, "verbosity": -1,
                           "num_leaves": 4, "objective": "binary", "num_iterations": 2}
            lgb.train(test_params, test_data, num_boost_round=2)
            print("  GPU: NVIDIA detected and LightGBM GPU verified")
            return {"device_type": "gpu", "gpu_use_dp": False}
    except Exception:
        pass
    print("  GPU: Not available, using CPU with all threads")
    return {"device_type": "cpu", "num_threads": os.cpu_count()}


log("Detecting hardware...")
gpu_config = detect_gpu()

data_path = os.path.join(BASE, "features_combined_features.csv")
if not os.path.exists(data_path):
    data_path = os.path.join(BASE, "features_combined.csv")

log(f"Loading: {data_path}")
df = pd.read_csv(data_path, low_memory=False)

feature_cols = joblib.load(os.path.join(MODELS, "feature_cols.pkl"))
feature_cols = [c for c in feature_cols if c in df.columns]

X = df[feature_cols].fillna(0).astype(np.float64)
y = df["label"].astype(int)

log(f"Dataset:  {len(X):,} rows, {len(feature_cols)} features")
log(f"Attacks:  {y.sum():,} ({100*y.mean():.1f}%)")
log(f"Normal:   {(y==0).sum():,} ({100*(1-y.mean()):.1f}%)")

if y.nunique() < 2:
    raise ValueError("Training data must have both attack (1) and normal (0) labels")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scale_pos = float((y_train == 0).sum()) / max(float((y_train == 1).sum()), 1.0)
optuna.logging.set_verbosity(optuna.logging.WARNING)

def objective(trial):
    params = {
        **gpu_config,
        "objective":        "binary",
        "metric":           "auc",
        "verbosity":        -1,
        "boosting_type":    "gbdt",
        "num_leaves":       trial.suggest_int("num_leaves", 20, 200),
        "learning_rate":    trial.suggest_float("learning_rate", 0.005, 0.3, log=True),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
        "bagging_freq":     trial.suggest_int("bagging_freq", 1, 10),
        "min_child_samples":trial.suggest_int("min_child_samples", 5, 100),
        "reg_alpha":        trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda":       trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "scale_pos_weight": scale_pos,
    }
    train_data = lgb.Dataset(X_train, label=y_train, free_raw_data=False)
    cv = lgb.cv(
        params, train_data,
        num_boost_round=300,
        nfold=3,
        stratified=True,
        callbacks=[lgb.early_stopping(10), lgb.log_evaluation(-1)]
    )
    return max(cv["valid auc-mean"])

log(f"\nRunning Optuna (50 trials) on {gpu_config['device_type'].upper()}...")
study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=50, show_progress_bar=True)
log(f"Best AUC: {study.best_value:.4f}")
log(f"Best params: {study.best_params}")

best_params = {
    **gpu_config,
    **study.best_params,
    "objective":        "binary",
    "metric":           "auc",
    "verbosity":        -1,
    "scale_pos_weight": scale_pos,
}

train_data = lgb.Dataset(X_train, label=y_train)
val_data   = lgb.Dataset(X_test,  label=y_test, reference=train_data)

model = lgb.train(
    best_params,
    train_data,
    num_boost_round=1000,
    valid_sets=[val_data],
    callbacks=[lgb.early_stopping(30), lgb.log_evaluation(100)]
)

y_pred_proba = model.predict(X_test)
y_pred = (y_pred_proba >= 0.5).astype(int)

overall_auc = roc_auc_score(y_test, y_pred_proba)
overall_f1  = f1_score(y_test, y_pred)

log(f"\n-- Overall Performance --")
log(f"  AUC:         {overall_auc:.4f}")
log(f"  F1 Score:    {overall_f1:.4f}")
log(f"\n{classification_report(y_test, y_pred, target_names=['Normal','Attack'])}")

log("\n-- Per Source Type Performance --")
if "source_dataset" in df.columns:
    for src in df["source_dataset"].unique():
        mask = df.loc[X_test.index, "source_dataset"] == src
        if mask.sum() < 20:
            continue
        X_src, y_src = X_test[mask], y_test[mask]
        preds = model.predict(X_src)
        try:
            auc = roc_auc_score(y_src, preds)
            f1  = f1_score(y_src, (preds >= 0.5).astype(int), zero_division=0)
            status = "PASS" if auc >= 0.85 else "WARN"
            log(f"  [{status}] {src:<30} AUC={auc:.4f}  F1={f1:.4f}  "
                f"({mask.sum()} samples)")
        except Exception:
            log(f"  [SKIP] {src} - single class in test set")

log("\n-- Top 10 Feature Importances --")
importance = pd.DataFrame({
    "feature":    feature_cols,
    "importance": model.feature_importance(importance_type="gain")
}).sort_values("importance", ascending=False)
log(importance.head(10).to_string(index=False))

model.save_model(os.path.join(MODELS, "lgbm_v1.0.0.txt"))
joblib.dump(feature_cols, os.path.join(MODELS, "feature_cols.pkl"))
log(f"\nSaved: models/lgbm_v1.0.0.txt")

if overall_auc < 0.85:
    log(f"\nWARNING: AUC {overall_auc:.4f} is below 0.85 threshold")
    log("Check feature extraction and class balance before deploying")
else:
    log(f"\nPASS: LightGBM training complete - AUC {overall_auc:.4f}")
