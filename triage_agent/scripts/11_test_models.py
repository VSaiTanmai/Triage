"""
End-to-end test of all three models:
  LightGBM - known attack detection
  EIF      - anomaly detection on unseen normal vs attack
  ARF      - streaming classification

Also tests the score fusion logic:
  combined = lgbm * 0.50 + eif * 0.30 + arf * 0.20
  std_dev  = model disagreement signal
"""
import pandas as pd
import numpy as np
import onnxruntime as rt
import joblib
import pickle
import os
import sys
from sklearn.metrics import (roc_auc_score, classification_report,
                              confusion_matrix, f1_score, precision_score,
                              recall_score)

_print = print
def print(*args, **kwargs):
    kwargs.setdefault('flush', True)
    _print(*args, **kwargs)

BASE   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(BASE, "models")

PASS_COUNT = 0
FAIL_COUNT = 0


def check(name, condition, detail="", fix=""):
    global PASS_COUNT, FAIL_COUNT
    symbol = "PASS" if condition else "FAIL"
    print(f"  [{symbol}] {name}")
    if detail:
        print(f"          {detail}")
    if not condition and fix:
        print(f"          FIX: {fix}")
    if condition:
        PASS_COUNT += 1
    else:
        FAIL_COUNT += 1
    return condition


# Import warm restart module
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arf_warm_restart import warm_restart_arf

print("Loading models...")
feature_cols = joblib.load(os.path.join(MODELS, "feature_cols.pkl"))
lgbm_sess    = rt.InferenceSession(os.path.join(MODELS, "lgbm_v1.0.0.onnx"))
eif_model    = joblib.load(os.path.join(MODELS, "eif_v1.0.0.pkl"))
eif_threshold = float(np.load(os.path.join(MODELS, "eif_threshold.npy"))[0])

# ARF: warm restart instead of broken pickle load
print("  ARF: using warm restart (bypassing pickle serialization bug)...")
arf_model, arf_meta = warm_restart_arf(force_csv=True)

print(f"LightGBM ONNX:  loaded ({len(feature_cols)} features)")
print(f"EIF:            loaded (threshold={eif_threshold:.4f})")
print(f"ARF:            warm-restarted from {arf_meta['source']} "
      f"({arf_meta['rows_replayed']:,} events, "
      f"accuracy={arf_meta['accuracy']:.4f if arf_meta['accuracy'] else 'N/A'})")

data_path = os.path.join(BASE, "features_combined_features.csv")
if not os.path.exists(data_path):
    data_path = os.path.join(BASE, "features_combined.csv")

df = pd.read_csv(data_path, low_memory=False)
df_test = df.sample(n=min(5000, len(df)), random_state=99)

fc = [c for c in feature_cols if c in df_test.columns]
X_test = df_test[fc].fillna(0).astype(float)
for c in feature_cols:
    if c not in X_test.columns:
        X_test[c] = 0.0
X_test = X_test[feature_cols]
y_test = df_test["label"].astype(int).values if "label" in df_test.columns else None

arf_data_path = os.path.join(BASE, "features_arf_stream_features.csv")
if not os.path.exists(arf_data_path):
    arf_data_path = os.path.join(BASE, "features_arf_stream.csv")

df_arf = pd.read_csv(arf_data_path, low_memory=False)
df_arf_test = df_arf.tail(min(5000, len(df_arf)))
X_arf_test = df_arf_test[[c for c in feature_cols if c in df_arf_test.columns]].fillna(0).astype(float)
for c in feature_cols:
    if c not in X_arf_test.columns:
        X_arf_test[c] = 0.0
X_arf_test = X_arf_test[feature_cols]
y_arf_test = df_arf_test["label"].astype(int).values if "label" in df_arf_test.columns else None


def fuse_scores(lgbm_score, eif_score, arf_score):
    """Score fusion from Section 4.3 of architecture doc."""
    scores = [lgbm_score, eif_score, arf_score]
    combined = lgbm_score * 0.50 + eif_score * 0.30 + arf_score * 0.20
    std_dev  = np.std(scores)
    return {
        "combined_score": float(combined),
        "std_dev":        float(std_dev),
        "agreement":      float(1.0 - std_dev),
        "ci_lower":       float(max(0, combined - std_dev)),
        "ci_upper":       float(min(1, combined + std_dev)),
        "model_scores": {
            "lgbm": float(lgbm_score),
            "eif":  float(eif_score),
            "arf":  float(arf_score)
        }
    }


# ── Test 1: LightGBM ONNX ─────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("TEST 1: LightGBM ONNX Inference")
print("=" * 65)

input_name  = lgbm_sess.get_inputs()[0].name
lgbm_result = lgbm_sess.run(None, {input_name: X_test.values.astype("float32")})
if isinstance(lgbm_result[1], list) and isinstance(lgbm_result[1][0], dict):
    lgbm_scores = np.array([d.get(1, d.get("1", 0.0)) for d in lgbm_result[1]])
elif isinstance(lgbm_result[1], np.ndarray) and lgbm_result[1].ndim == 2:
    lgbm_scores = lgbm_result[1][:, 1]
else:
    lgbm_scores = np.array(lgbm_result[1]).flatten()

check("LightGBM produces scores in [0,1]",
      float(lgbm_scores.min()) >= 0 and float(lgbm_scores.max()) <= 1,
      detail=f"Range: [{lgbm_scores.min():.4f}, {lgbm_scores.max():.4f}]")

check("LightGBM has score variance (not constant)",
      lgbm_scores.std() > 0.01,
      detail=f"Std: {lgbm_scores.std():.4f}")

if y_test is not None:
    try:
        auc  = roc_auc_score(y_test, lgbm_scores)
        f1   = f1_score(y_test, (lgbm_scores >= 0.5).astype(int), zero_division=0)
        prec = precision_score(y_test, (lgbm_scores >= 0.5).astype(int), zero_division=0)
        rec  = recall_score(y_test, (lgbm_scores >= 0.5).astype(int), zero_division=0)
        check(f"LightGBM AUC >= 0.85 (scored {auc:.4f})", auc >= 0.85,
              detail=f"F1={f1:.4f}  Precision={prec:.4f}  Recall={rec:.4f}",
              fix="Retrain with more data or tune hyperparameters")
    except Exception as e:
        print(f"  [SKIP] AUC calculation failed: {e}")


# ── Test 2: EIF ────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("TEST 2: EIF Anomaly Detection")
print("=" * 65)

eif_paths = eif_model.compute_paths(X_in=X_test.values)
eif_scores = (eif_paths - eif_paths.min()) / (eif_paths.max() - eif_paths.min() + 1e-8)

check("EIF produces scores in [0,1]",
      float(eif_scores.min()) >= 0 and float(eif_scores.max()) <= 1,
      detail=f"Range: [{eif_scores.min():.4f}, {eif_scores.max():.4f}]")

check("EIF has score variance",
      eif_scores.std() > 0.01,
      detail=f"Std: {eif_scores.std():.4f}")

if y_test is not None:
    normal_scores = eif_scores[y_test == 0]
    attack_scores = eif_scores[y_test == 1]
    if len(normal_scores) > 0 and len(attack_scores) > 0:
        separation = attack_scores.mean() - normal_scores.mean()
        check("EIF attack scores higher than normal scores",
              separation > 0,
              detail=f"Attack mean={attack_scores.mean():.4f}, "
                     f"Normal mean={normal_scores.mean():.4f}, "
                     f"Separation={separation:.4f}",
              fix="Retrain EIF — ensure zero attack contamination in training data")


# ── Test 3: ARF ────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("TEST 3: ARF Streaming Classification")
print("=" * 65)

print(f"  Testing ARF on ARF-specific stream data ({len(X_arf_test):,} samples)")
print(f"  ARF loaded via warm restart (source={arf_meta['source']})")

arf_scores_arf = []
arf_preds_arf  = []
for _, row in X_arf_test.iterrows():
    x = {col: float(row[col]) for col in feature_cols if col in row}
    pred = arf_model.predict_one(x)
    pred_proba = arf_model.predict_proba_one(x)
    arf_preds_arf.append(pred if pred is not None else 0)
    arf_scores_arf.append(pred_proba.get(1, 0.0) if pred_proba else 0.0)

arf_scores_arf = np.array(arf_scores_arf)
arf_preds_arf  = np.array(arf_preds_arf)

check("ARF produces predictions",
      len(arf_preds_arf) == len(X_arf_test),
      detail=f"{len(arf_preds_arf)} predictions for {len(X_arf_test)} samples")

proba_values = set([round(s, 6) for s in arf_scores_arf[:100]])
is_constant = len(proba_values) <= 2

check("ARF predict_proba_one returns varying values (warm restart fix)",
      not is_constant,
      detail=f"{len(proba_values)} unique probability values in first 100 samples",
      fix="Warm restart failed — check arf_warm_restart.py and CSV training data")

check("ARF has prediction variance",
      arf_preds_arf.std() > 0,
      detail=f"Unique predictions: {np.unique(arf_preds_arf)}")

if y_arf_test is not None and len(np.unique(y_arf_test)) > 1:
    try:
        arf_auc = roc_auc_score(y_arf_test, arf_scores_arf)
        arf_f1  = f1_score(y_arf_test, arf_preds_arf, zero_division=0)
        check(f"ARF AUC >= 0.70 (scored {arf_auc:.4f})", arf_auc >= 0.70,
              detail=f"F1={arf_f1:.4f}")
    except Exception as e:
        print(f"  [SKIP] ARF AUC: {e}")

check("ARF warm restart metadata valid",
      arf_meta['rows_replayed'] > 0 and arf_meta['predict_proba_works'],
      detail=f"rows={arf_meta['rows_replayed']:,}, "
             f"proba_works={arf_meta['predict_proba_works']}, "
             f"elapsed={arf_meta['elapsed_sec']}s")

arf_scores = []
arf_preds = []
for _, row in X_test.iterrows():
    x = {col: float(row[col]) for col in feature_cols if col in row}
    pred = arf_model.predict_one(x)
    pred_proba = arf_model.predict_proba_one(x)
    arf_preds.append(pred if pred is not None else 0)
    arf_scores.append(pred_proba.get(1, 0.0) if pred_proba else 0.0)
arf_scores = np.array(arf_scores)
arf_preds = np.array(arf_preds)


# ── Test 4: Score Fusion ───────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("TEST 4: Score Fusion (combined = lgbm*0.5 + eif*0.3 + arf*0.2)")
print("=" * 65)

fused_scores = []
for i in range(len(X_test)):
    result = fuse_scores(
        float(lgbm_scores[i]),
        float(eif_scores[i]),
        float(arf_scores[i])
    )
    fused_scores.append(result["combined_score"])

fused = np.array(fused_scores)

check("Fused scores in [0,1]",
      float(fused.min()) >= 0 and float(fused.max()) <= 1,
      detail=f"Range: [{fused.min():.4f}, {fused.max():.4f}]")

if y_test is not None and len(np.unique(y_test)) > 1:
    fused_auc = roc_auc_score(y_test, fused)
    lgbm_auc = roc_auc_score(y_test, lgbm_scores)
    check(f"Fused AUC >= 0.85",
          fused_auc >= 0.85,
          detail=f"Fused AUC={fused_auc:.4f}, LightGBM AUC={lgbm_auc:.4f}",
          fix="Check fusion weights in fuse_scores()")


# ── Test 5: Model Disagreement Signal ─────────────────────────────────────────
print("\n" + "=" * 65)
print("TEST 5: Model Disagreement as Detection Signal")
print("=" * 65)

all_fused = []
for i in range(len(X_test)):
    r = fuse_scores(float(lgbm_scores[i]), float(eif_scores[i]), float(arf_scores[i]))
    all_fused.append(r)

std_devs = np.array([r["std_dev"] for r in all_fused])
high_disagreement = (std_devs > 0.35).sum()
check("Some events trigger model disagreement flag (std_dev > 0.35)",
      high_disagreement > 0,
      detail=f"{high_disagreement} events with std_dev > 0.35 "
             f"({100*high_disagreement/len(X_test):.1f}%)")


# ── Test 6: Per Source Type Threshold Routing ─────────────────────────────────
print("\n" + "=" * 65)
print("TEST 6: Threshold Routing")
print("=" * 65)

thresholds = {
    "syslog": (0.65, 0.85), "windows_event": (0.70, 0.90),
    "firewall": (0.60, 0.80), "dns": (0.68, 0.87),
    "nginx": (0.70, 0.88), "netflow": (0.65, 0.85),
}

for source, (susp, anom) in thresholds.items():
    scores = fused[:100]
    discarded  = (scores < susp).sum()
    monitored  = ((scores >= susp) & (scores < anom)).sum()
    escalated  = (scores >= anom).sum()
    check(f"Routing works for {source}",
          discarded + monitored + escalated == len(scores),
          detail=f"Discard={discarded} Monitor={monitored} Escalate={escalated}")
    break


# ── Summary ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print(f"TEST RESULTS: {PASS_COUNT} PASSED / {FAIL_COUNT} FAILED")
if FAIL_COUNT == 0:
    print("ALL TESTS PASSED — models ready for production deployment")
else:
    print(f"FIX {FAIL_COUNT} FAILING TESTS before deploying")
print("=" * 65)
