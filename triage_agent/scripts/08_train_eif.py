"""
Trains Extended Isolation Forest on normal-only data.
CRITICAL: Zero attack contamination is mandatory.
Even 1% attack samples in training data significantly degrades detection.
"""
import pandas as pd
import numpy as np
import eif
import joblib
import os
import sys

_print = print
def print(*args, **kwargs):
    kwargs.setdefault('flush', True)
    _print(*args, **kwargs)

BASE   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(BASE, "models")

data_path = os.path.join(BASE, "features_normal_only_features.csv")
if not os.path.exists(data_path):
    data_path = os.path.join(BASE, "features_normal_only.csv")

print(f"Loading: {data_path}")
df = pd.read_csv(data_path, low_memory=False)
feature_cols = joblib.load(os.path.join(MODELS, "feature_cols.pkl"))
feature_cols = [c for c in feature_cols if c in df.columns]

print("\nCRITICAL CHECK: Verifying zero attack contamination...")
if "label" in df.columns:
    attack_count = (df["label"] != 0).sum()
    if attack_count > 0:
        raise ValueError(
            f"STOP: {attack_count} attack samples found in EIF training data.\n"
            f"EIF must be trained on NORMAL-ONLY data.\n"
            f"Re-run 03_stratified_sample.py and check features_normal_only.csv"
        )
    print(f"  PASS: Zero attack contamination confirmed ({len(df):,} normal samples)")
else:
    print(f"  WARNING: No 'label' column found — cannot verify contamination")
    print(f"  Proceeding, but verify manually that this data is normal-only")

X_normal = df[feature_cols].fillna(0).astype(float).values
print(f"  Training samples: {len(X_normal):,}")
print(f"  Features: {len(feature_cols)}")

print("\nTraining Extended Isolation Forest...")
print("  ntrees=200, sample_size=256, ExtensionLevel=1")

eif_model = eif.iForest(
    X_normal,
    ntrees=200,
    sample_size=min(256, len(X_normal)),
    ExtensionLevel=1
)

print("\nValidating EIF on normal data (should score < 0.5 mean)...")
sample_size = min(2000, len(X_normal))
scores = eif_model.compute_paths(X_in=X_normal[:sample_size])

print(f"  Score distribution on normal data ({sample_size} samples):")
print(f"    Mean:   {np.mean(scores):.4f}  (target < 0.50)")
print(f"    Std:    {np.std(scores):.4f}")
print(f"    Median: {np.median(scores):.4f}")
print(f"    Max:    {np.max(scores):.4f}")
print(f"    Min:    {np.min(scores):.4f}")

p95 = np.percentile(scores, 95)
print(f"    P95:    {p95:.4f}  (suggested anomaly threshold)")

if np.mean(scores) > 0.60:
    print(f"\n  WARNING: Mean score {np.mean(scores):.4f} is high for normal data")
    print(f"  Possible causes: contaminated normal data, wrong feature columns")
else:
    print(f"\n  PASS: Normal data scores within expected range")

joblib.dump(eif_model, os.path.join(MODELS, "eif_v1.0.0.pkl"))
np.save(os.path.join(MODELS, "eif_threshold.npy"), np.array([p95]))
print(f"\nSaved: models/eif_v1.0.0.pkl")
print(f"Saved: models/eif_threshold.npy  (threshold = {p95:.4f})")
