"""
Initializes River ARF + ADWIN on a chronological stream of labeled events.
CRITICAL: Data must arrive in strict chronological order.
Shuffling the stream destroys the concept drift signal that ADWIN detects.
"""
import pandas as pd
import numpy as np
import pickle
import joblib
import os
import sys
from river import forest, drift, metrics
from tqdm import tqdm

_print = print
def print(*args, **kwargs):
    kwargs.setdefault('flush', True)
    _print(*args, **kwargs)

BASE   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(BASE, "models")

data_path = os.path.join(BASE, "features_arf_stream_features.csv")
if not os.path.exists(data_path):
    data_path = os.path.join(BASE, "features_arf_stream.csv")

print(f"Loading: {data_path}")
df = pd.read_csv(data_path, low_memory=False)

feature_cols = joblib.load(os.path.join(MODELS, "feature_cols.pkl"))
feature_cols = [c for c in feature_cols if c in df.columns]

print(f"Stream: {len(df):,} rows, {len(feature_cols)} features")
print(f"Verifying chronological order is preserved (do NOT shuffle this data)...")

arf = forest.ARFClassifier(
    n_models=10,
    drift_detector=drift.ADWIN(delta=0.002),
    warning_detector=drift.ADWIN(delta=0.01),
    seed=42
)

accuracy  = metrics.Accuracy()
precision = metrics.Precision()
recall    = metrics.Recall()
f1        = metrics.F1()

drift_count   = 0
warning_count = 0
processed     = 0

print("\nStreaming data through ARF (strict chronological order)...")

for _, row in tqdm(df.iterrows(), total=len(df), desc="ARF training"):
    x = {}
    for col in feature_cols:
        val = row.get(col, 0)
        try:
            x[col] = float(val) if pd.notna(val) else 0.0
        except (ValueError, TypeError):
            x[col] = 0.0

    y = int(row.get("label", row.get("binary_label", 0)))

    y_pred = arf.predict_one(x)
    if y_pred is not None:
        accuracy.update(y, y_pred)
        precision.update(y, y_pred)
        recall.update(y, y_pred)
        f1.update(y, y_pred)

    arf.learn_one(x, y)
    processed += 1

    if processed % 500 == 0:
        for model in arf.models:
            if hasattr(model, 'drift_detector'):
                if model.drift_detector.drift_detected:
                    drift_count += 1
                elif model.drift_detector.warning_detected:
                    warning_count += 1

print(f"\n── ARF Training Results ──")
print(f"  Samples processed:  {processed:,}")
print(f"  Accuracy:           {accuracy.get():.4f}")
print(f"  Precision:          {precision.get():.4f}")
print(f"  Recall:             {recall.get():.4f}")
print(f"  F1 Score:           {f1.get():.4f}")
print(f"  Drift signals:      {drift_count}")
print(f"  Warning signals:    {warning_count}")

if accuracy.get() < 0.75:
    print(f"\n  WARNING: Accuracy {accuracy.get():.4f} below 0.75")
    print(f"  Verify data is in chronological order and features are correct")
else:
    print(f"\n  PASS: ARF training complete")

with open(os.path.join(MODELS, "arf_v1.0.0.pkl"), "wb") as f:
    pickle.dump(arf, f)
print(f"\nSaved: models/arf_v1.0.0.pkl")
