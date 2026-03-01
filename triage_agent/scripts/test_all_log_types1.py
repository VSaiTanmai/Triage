"""
test_all_log_types.py -- Comprehensive End-to-End Pipeline Validation
=====================================================================

Validates the full three-model ensemble (LightGBM ONNX 50 % + EIF 30 % +
ARF 20 %) across ALL 10 log source types using 34 synthetic inline events.

Seven sections:
  §1  MODEL LOADING        Load LightGBM ONNX, EIF pickle, ARF warm restart,
                            feature_cols.pkl -- verify each loads without error.
  §2  SYNTHETIC TEST DATA  30 standard events (10 source types × 3:
                            normal / attack / borderline) + 4 edge cases.
  §3  INFERENCE ENGINE      Score every event through all three models,
                            fuse scores, and route.
  §4  RESULTS TABLE         Pretty-printed table with per-event scores.
  §5  VALIDATION CHECKS     7 hard / soft assertions with [PASS]/[FAIL]/[WARN].
  §6  EDGE CASES            4 degenerate inputs -- verify no crash.
  §7  FINAL SUMMARY         Aggregate counts, exit code 0 (pass/warn) or 1 (fail).

Run:
    cd triage_agent
    python -u scripts/test_all_log_types.py

Exit codes:
    0 = all critical checks pass (warnings allowed)
    1 = one or more critical checks failed
"""

import os
import sys
import time
import warnings

# ── Graceful dependency checks ────────────────────────────────────────────────
_missing = []
try:
    import numpy as np
except ImportError:
    _missing.append("numpy")
try:
    import onnxruntime as rt
except ImportError:
    _missing.append("onnxruntime")
try:
    import joblib
except ImportError:
    _missing.append("joblib")

if _missing:
    print(f"[CRITICAL] Missing required packages: {', '.join(_missing)}")
    print("Install with:  pip install " + " ".join(_missing))
    sys.exit(1)

# Suppress non-critical warnings from ONNX / sklearn
warnings.filterwarnings("ignore", category=UserWarning)

# Flush-safe print
_print = print
def print(*args, **kwargs):
    kwargs.setdefault("flush", True)
    _print(*args, **kwargs)


# ── Counters ──────────────────────────────────────────────────────────────────
PASS_COUNT = 0
FAIL_COUNT = 0
WARN_COUNT = 0
CRITICAL_FAILURES = []
WARNING_MSGS = []


def check(name, condition, *, detail="", fix="", critical=True):
    """Register a test result.

    critical=True  → [PASS] / [FAIL]   (FAIL increments FAIL_COUNT)
    critical=False → [PASS] / [WARN]   (WARN increments WARN_COUNT)
    """
    global PASS_COUNT, FAIL_COUNT, WARN_COUNT
    if condition:
        print(f"  [PASS] {name}")
        PASS_COUNT += 1
    elif critical:
        print(f"  [FAIL] {name}")
        if detail:
            print(f"         {detail}")
        if fix:
            print(f"         FIX: {fix}")
        FAIL_COUNT += 1
        CRITICAL_FAILURES.append(name)
    else:
        print(f"  [WARN] {name}")
        if detail:
            print(f"         {detail}")
        WARN_COUNT += 1
        WARNING_MSGS.append(name)
    return condition


# ═══════════════════════════════════════════════════════════════════════════════
# §1  MODEL LOADING
# ═══════════════════════════════════════════════════════════════════════════════

BASE   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(BASE, "models")

print("=" * 80)
print("  TRIAGE AGENT -- Full Inference Pipeline Test (All 10 Log Source Types)")
print("  34 synthetic events  |  7 validation checks  |  3-model ensemble")
print("=" * 80)

print("\n" + "─" * 80)
print("  §1  MODEL LOADING")
print("─" * 80)

# ── 1a. feature_cols.pkl ──────────────────────────────────────────────────────
try:
    feature_cols = joblib.load(os.path.join(MODELS, "feature_cols.pkl"))
    check("feature_cols.pkl loaded", len(feature_cols) == 20,
          detail=f"{len(feature_cols)} features loaded",
          fix="Regenerate with 06_extract_features.py")
except Exception as e:
    print(f"  [CRITICAL] Cannot load feature_cols.pkl: {e}")
    sys.exit(1)

# ── 1b. LightGBM ONNX ────────────────────────────────────────────────────────
try:
    lgbm_sess = rt.InferenceSession(os.path.join(MODELS, "lgbm_v1.0.0.onnx"))
    lgbm_input_name = lgbm_sess.get_inputs()[0].name
    check("LightGBM ONNX loaded", True,
          detail=f"Input tensor: '{lgbm_input_name}'")
except Exception as e:
    print(f"  [CRITICAL] Cannot load lgbm_v1.0.0.onnx: {e}")
    sys.exit(1)

# ── 1c. EIF pickle + threshold ───────────────────────────────────────────────
try:
    eif_model = joblib.load(os.path.join(MODELS, "eif_v1.0.0.pkl"))
    eif_threshold = float(np.load(os.path.join(MODELS, "eif_threshold.npy"))[0])
    check("EIF model + threshold loaded", eif_threshold > 0,
          detail=f"P95 threshold = {eif_threshold:.4f}")
except Exception as e:
    print(f"  [CRITICAL] Cannot load EIF model: {e}")
    sys.exit(1)

# ── 1d. ARF via warm restart (bypasses pickle serialization bug) ──────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from arf_warm_restart import warm_restart_arf

    t_arf = time.time()
    arf_model, arf_meta = warm_restart_arf(force_csv=True)
    arf_elapsed = round(time.time() - t_arf, 2)

    check("ARF warm restart succeeded", arf_meta["rows_replayed"] > 0,
          detail=f"source={arf_meta['source']}, rows={arf_meta['rows_replayed']:,}, "
                 f"accuracy={arf_meta['accuracy']:.4f if arf_meta['accuracy'] else 'N/A'}, "
                 f"elapsed={arf_elapsed}s",
          fix="Check arf_warm_restart.py and CSV training data")

    check("ARF predict_proba_one functional", arf_meta["predict_proba_works"],
          detail="Warm restart fixes River pickle predict_proba_one bug",
          fix="Ensure sufficient replay data (>= 500 events)")
except Exception as e:
    print(f"  [CRITICAL] ARF warm restart failed: {e}")
    print("  Falling back to stub ARF (score = 0.0 for all events)")
    arf_model = None
    arf_meta = {"source": "FAILED", "rows_replayed": 0, "accuracy": None,
                "predict_proba_works": False, "elapsed_sec": 0}
    FAIL_COUNT += 1
    CRITICAL_FAILURES.append("ARF warm restart")


# ── Helpers ───────────────────────────────────────────────────────────────────

def build_feature_row(feature_dict):
    """Build a (1, 20) float32 numpy array from a sparse dict.
    Missing keys → 0.  Columns aligned to feature_cols order."""
    row = np.zeros((1, len(feature_cols)), dtype=np.float32)
    for i, col in enumerate(feature_cols):
        row[0, i] = float(feature_dict.get(col, 0.0))
    return row


def fuse_scores(lgbm_score, eif_score, arf_score):
    """Weighted ensemble: LightGBM 50 % + EIF 30 % + ARF 20 %."""
    combined = lgbm_score * 0.50 + eif_score * 0.30 + arf_score * 0.20
    std_dev  = float(np.std([lgbm_score, eif_score, arf_score]))
    return combined, std_dev


# ── Per-source thresholds (§4.4 of architecture doc) ─────────────────────────
SOURCE_THRESHOLDS = {
    "syslog":           {"suspicious": 0.65, "anomalous": 0.85},
    "windows_event":    {"suspicious": 0.70, "anomalous": 0.90},
    "firewall":         {"suspicious": 0.60, "anomalous": 0.80},
    "active_directory": {"suspicious": 0.72, "anomalous": 0.90},
    "dns":              {"suspicious": 0.68, "anomalous": 0.87},
    "cloudtrail":       {"suspicious": 0.65, "anomalous": 0.85},
    "kubernetes":       {"suspicious": 0.65, "anomalous": 0.85},
    "nginx":            {"suspicious": 0.70, "anomalous": 0.88},
    "netflow":          {"suspicious": 0.65, "anomalous": 0.85},
    "ids_ips":          {"suspicious": 0.55, "anomalous": 0.75},
}

SOURCE_TYPE_NUMERIC = {
    "syslog": 1, "windows_event": 2, "firewall": 3, "active_directory": 4,
    "dns": 5, "cloudtrail": 6, "kubernetes": 7, "nginx": 8,
    "netflow": 9, "ids_ips": 10,
}


def route_event(source_type, fused_score):
    """Route based on per-source thresholds → DISCARD / MONITOR / ESCALATE."""
    t = SOURCE_THRESHOLDS.get(source_type, {"suspicious": 0.65, "anomalous": 0.85})
    if fused_score >= t["anomalous"]:
        return "ESCALATE"
    elif fused_score >= t["suspicious"]:
        return "MONITOR"
    else:
        return "DISCARD"


# ═══════════════════════════════════════════════════════════════════════════════
# §2  SYNTHETIC TEST DATA -- 30 standard + 4 edge = 34 events
# ═══════════════════════════════════════════════════════════════════════════════
#
# For each of the 10 source types:
#   normal     — benign baseline traffic (expect DISCARD)
#   attack     — clearly malicious (expect MONITOR or ESCALATE)
#   borderline — ambiguous / grey-zone (any routing acceptable)
#
# Features not listed default to 0 via build_feature_row.

TEST_EVENTS = [
    # ─── 01  syslog / linux_auth ──────────────────────────────────────────────
    ("syslog", "normal", {
        "source_type_numeric": 1, "severity_numeric": 1, "hour_of_day": 10,
        "day_of_week": 2, "event_freq_1m": 3, "src_bytes": 120,
    }),
    ("syslog", "attack", {
        "source_type_numeric": 1, "severity_numeric": 3, "hour_of_day": 3,
        "day_of_week": 6, "event_freq_1m": 200, "src_bytes": 500000,
        "count": 500, "dst_host_count": 255, "duration": 2,
        "serror_rate": 0.70, "threat_intel_flag": 1,
    }),
    ("syslog", "borderline", {
        "source_type_numeric": 1, "severity_numeric": 2, "hour_of_day": 22,
        "day_of_week": 5, "event_freq_1m": 40, "src_bytes": 8000,
        "count": 50, "dst_host_count": 15,
    }),

    # ─── 02  windows_event ────────────────────────────────────────────────────
    ("windows_event", "normal", {
        "source_type_numeric": 2, "severity_numeric": 1, "hour_of_day": 9,
        "day_of_week": 1, "event_freq_1m": 5, "dst_port": 135,
    }),
    ("windows_event", "attack", {
        "source_type_numeric": 2, "severity_numeric": 3, "hour_of_day": 2,
        "day_of_week": 0, "event_freq_1m": 500, "dst_port": 4444,
        "count": 800, "dst_host_count": 255, "src_bytes": 2000000,
        "dst_bytes": 3000000, "duration": 0.5, "threat_intel_flag": 1,
        "serror_rate": 0.85, "srv_count": 400,
    }),
    ("windows_event", "borderline", {
        "source_type_numeric": 2, "severity_numeric": 2, "hour_of_day": 18,
        "day_of_week": 4, "event_freq_1m": 30, "dst_port": 445,
        "count": 60, "dst_host_count": 20, "src_bytes": 10000,
    }),

    # ─── 03  firewall / CEF ──────────────────────────────────────────────────
    ("firewall", "normal", {
        "source_type_numeric": 3, "severity_numeric": 0, "src_bytes": 500,
        "dst_bytes": 1200, "dst_port": 443, "protocol": 6, "duration": 30,
    }),
    ("firewall", "attack", {
        "source_type_numeric": 3, "severity_numeric": 3, "src_bytes": 2000000,
        "dst_bytes": 5000000, "dst_port": 31337, "protocol": 6, "duration": 3,
        "count": 500, "dst_host_count": 255, "event_freq_1m": 150,
        "serror_rate": 0.75, "rerror_rate": 0.60,
    }),
    ("firewall", "borderline", {
        "source_type_numeric": 3, "severity_numeric": 1, "src_bytes": 15000,
        "dst_bytes": 25000, "dst_port": 8080, "protocol": 6, "duration": 10,
        "count": 80, "dst_host_count": 30, "event_freq_1m": 25,
    }),

    # ─── 04  active_directory ─────────────────────────────────────────────────
    ("active_directory", "normal", {
        "source_type_numeric": 4, "severity_numeric": 1, "hour_of_day": 14,
        "day_of_week": 3, "event_freq_1m": 2, "count": 5, "dst_host_count": 3,
    }),
    ("active_directory", "attack", {
        "source_type_numeric": 4, "severity_numeric": 3, "hour_of_day": 1,
        "day_of_week": 6, "event_freq_1m": 600, "count": 800,
        "dst_host_count": 255, "src_bytes": 2000000, "dst_bytes": 1500000,
        "duration": 0.5, "threat_intel_flag": 1, "serror_rate": 0.90,
        "srv_count": 500, "dst_host_srv_count": 200,
    }),
    ("active_directory", "borderline", {
        "source_type_numeric": 4, "severity_numeric": 2, "hour_of_day": 23,
        "day_of_week": 5, "event_freq_1m": 35, "count": 70,
        "dst_host_count": 25, "src_bytes": 12000,
    }),

    # ─── 05  dns ──────────────────────────────────────────────────────────────
    ("dns", "normal", {
        "source_type_numeric": 5, "severity_numeric": 0, "dst_port": 53,
        "src_bytes": 60, "dst_bytes": 200, "event_freq_1m": 10, "count": 8,
    }),
    ("dns", "attack", {
        "source_type_numeric": 5, "severity_numeric": 3, "dst_port": 53,
        "src_bytes": 800000, "dst_bytes": 900000, "event_freq_1m": 500,
        "count": 500, "dst_host_count": 255, "duration": 1,
        "threat_intel_flag": 1,
    }),
    ("dns", "borderline", {
        "source_type_numeric": 5, "severity_numeric": 1, "dst_port": 53,
        "src_bytes": 5000, "dst_bytes": 8000, "event_freq_1m": 50,
        "count": 40, "dst_host_count": 12,
    }),

    # ─── 06  cloudtrail (AWS API calls) ───────────────────────────────────────
    ("cloudtrail", "normal", {
        "source_type_numeric": 6, "severity_numeric": 0, "hour_of_day": 11,
        "day_of_week": 2, "event_freq_1m": 4,
    }),
    ("cloudtrail", "attack", {
        "source_type_numeric": 6, "severity_numeric": 3, "hour_of_day": 4,
        "day_of_week": 0, "event_freq_1m": 350, "count": 500,
        "dst_host_count": 255, "src_bytes": 600000, "duration": 2,
        "threat_intel_flag": 1,
    }),
    ("cloudtrail", "borderline", {
        "source_type_numeric": 6, "severity_numeric": 2, "hour_of_day": 2,
        "day_of_week": 6, "event_freq_1m": 45, "count": 55,
        "dst_host_count": 18, "src_bytes": 9000,
    }),

    # ─── 07  kubernetes (API server) ──────────────────────────────────────────
    ("kubernetes", "normal", {
        "source_type_numeric": 7, "severity_numeric": 0, "hour_of_day": 15,
        "day_of_week": 4, "event_freq_1m": 6, "dst_port": 6443,
    }),
    ("kubernetes", "attack", {
        "source_type_numeric": 7, "severity_numeric": 3, "hour_of_day": 3,
        "day_of_week": 6, "event_freq_1m": 250, "dst_port": 6443,
        "count": 500, "dst_host_count": 255, "src_bytes": 700000,
        "duration": 1, "serror_rate": 0.65,
    }),
    ("kubernetes", "borderline", {
        "source_type_numeric": 7, "severity_numeric": 1, "hour_of_day": 0,
        "day_of_week": 0, "event_freq_1m": 30, "dst_port": 6443,
        "count": 45, "dst_host_count": 10, "src_bytes": 7000,
    }),

    # ─── 08  nginx (web server) ──────────────────────────────────────────────
    ("nginx", "normal", {
        "source_type_numeric": 8, "severity_numeric": 0, "dst_port": 443,
        "src_bytes": 300, "dst_bytes": 15000, "duration": 2,
    }),
    ("nginx", "attack", {
        "source_type_numeric": 8, "severity_numeric": 3, "dst_port": 80,
        "src_bytes": 1500000, "dst_bytes": 50000, "duration": 0.5,
        "count": 500, "dst_host_count": 255, "event_freq_1m": 180,
        "serror_rate": 0.80, "rerror_rate": 0.55,
    }),
    ("nginx", "borderline", {
        "source_type_numeric": 8, "severity_numeric": 1, "dst_port": 80,
        "src_bytes": 12000, "dst_bytes": 20000, "duration": 5,
        "count": 65, "dst_host_count": 22, "event_freq_1m": 35,
    }),

    # ─── 09  netflow / IPFIX ─────────────────────────────────────────────────
    ("netflow", "normal", {
        "source_type_numeric": 9, "severity_numeric": 0, "src_bytes": 1500,
        "dst_bytes": 3000, "protocol": 6, "dst_port": 443, "duration": 60,
        "count": 10, "srv_count": 5, "dst_host_count": 3,
        "dst_host_srv_count": 2,
    }),
    ("netflow", "attack", {
        "source_type_numeric": 9, "severity_numeric": 3, "src_bytes": 5000000,
        "dst_bytes": 100000, "protocol": 17, "dst_port": 0, "duration": 0.1,
        "count": 500, "srv_count": 450, "dst_host_count": 255,
        "dst_host_srv_count": 250, "event_freq_1m": 400,
        "serror_rate": 0.85,
    }),
    ("netflow", "borderline", {
        "source_type_numeric": 9, "severity_numeric": 1, "src_bytes": 20000,
        "dst_bytes": 35000, "protocol": 6, "dst_port": 8443, "duration": 15,
        "count": 55, "srv_count": 30, "dst_host_count": 18,
        "dst_host_srv_count": 12, "event_freq_1m": 28,
    }),

    # ─── 10  ids_ips (Zeek / Suricata) ───────────────────────────────────────
    ("ids_ips", "normal", {
        "source_type_numeric": 10, "severity_numeric": 0, "src_bytes": 800,
        "dst_bytes": 2000, "dst_port": 443, "protocol": 6,
        "serror_rate": 0.0, "rerror_rate": 0.0,
        "same_srv_rate": 0.95, "diff_srv_rate": 0.02,
    }),
    ("ids_ips", "attack", {
        "source_type_numeric": 10, "severity_numeric": 3, "src_bytes": 3000000,
        "dst_bytes": 50000, "dst_port": 23, "protocol": 6,
        "serror_rate": 0.90, "rerror_rate": 0.80,
        "same_srv_rate": 0.10, "diff_srv_rate": 0.85,
        "count": 500, "dst_host_count": 255, "event_freq_1m": 350,
        "duration": 0.5, "threat_intel_flag": 1,
    }),
    ("ids_ips", "borderline", {
        "source_type_numeric": 10, "severity_numeric": 1, "src_bytes": 6000,
        "dst_bytes": 10000, "dst_port": 22, "protocol": 6,
        "serror_rate": 0.15, "rerror_rate": 0.10,
        "same_srv_rate": 0.70, "diff_srv_rate": 0.15,
        "count": 40, "dst_host_count": 8, "event_freq_1m": 20,
    }),
]


# ═══════════════════════════════════════════════════════════════════════════════
# §6  EDGE CASES -- 4 additional degenerate events
# ═══════════════════════════════════════════════════════════════════════════════

EDGE_EVENTS = [
    # E1: All-zeros -- degenerate input; must not crash
    ("syslog", "edge_all_zeros", {}),

    # E2: Maximum plausible values across every feature
    ("netflow", "edge_max_values", {
        "hour_of_day": 23, "day_of_week": 6, "severity_numeric": 4,
        "source_type_numeric": 9, "src_bytes": 1e9, "dst_bytes": 1e9,
        "event_freq_1m": 1000, "protocol": 17, "dst_port": 65535,
        "template_rarity": 1.0, "threat_intel_flag": 1,
        "duration": 3600, "same_srv_rate": 1.0, "diff_srv_rate": 1.0,
        "serror_rate": 1.0, "rerror_rate": 1.0, "count": 1000,
        "srv_count": 1000, "dst_host_count": 255,
        "dst_host_srv_count": 255,
    }),

    # E3: Model disagreement -- high count/port (LightGBM flags) but
    #     otherwise normal traffic profile (EIF likely sees as normal)
    ("firewall", "edge_disagreement", {
        "source_type_numeric": 3, "severity_numeric": 1,
        "src_bytes": 500, "dst_bytes": 1200, "dst_port": 55555,
        "protocol": 6, "duration": 30, "count": 500,
        "dst_host_count": 200, "event_freq_1m": 5,
        "same_srv_rate": 0.95, "diff_srv_rate": 0.02,
        "serror_rate": 0.0, "rerror_rate": 0.0,
    }),

    # E4: Negative / out-of-range values -- garbage input; must not crash
    ("dns", "edge_negative_values", {
        "source_type_numeric": -1, "severity_numeric": -5,
        "src_bytes": -1000, "dst_bytes": -2000, "dst_port": -1,
        "event_freq_1m": -50, "hour_of_day": -3, "day_of_week": -1,
        "count": -100, "duration": -10,
    }),
]


# ═══════════════════════════════════════════════════════════════════════════════
# §3  INFERENCE ENGINE
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "─" * 80)
print("  §3  INFERENCE ENGINE -- Running 34 test events")
print("─" * 80)

results = []


def run_inference(source_type, event_type, feature_dict):
    """Run the full 3-model inference pipeline on a single event."""

    # (a) Build aligned feature row
    X = build_feature_row(feature_dict)

    # (b) LightGBM ONNX → p(attack)
    lgbm_out = lgbm_sess.run(None, {lgbm_input_name: X})
    if isinstance(lgbm_out[1], list) and isinstance(lgbm_out[1][0], dict):
        p_attack = lgbm_out[1][0].get(1, lgbm_out[1][0].get("1", 0.0))
    elif isinstance(lgbm_out[1], np.ndarray) and lgbm_out[1].ndim == 2:
        p_attack = float(lgbm_out[1][0, 1])
    else:
        p_attack = float(lgbm_out[1][0]) if hasattr(lgbm_out[1], "__len__") else float(lgbm_out[1])
    lgbm_score = float(np.clip(p_attack, 0.0, 1.0))

    # (c) EIF → normalise path length to [0, 1]
    raw_path = eif_model.compute_paths(X_in=X)
    raw_score = float(raw_path[0]) if hasattr(raw_path, "__len__") else float(raw_path)
    eif_score = float(np.clip(raw_score / (eif_threshold * 2), 0.0, 1.0))

    # (d) ARF → predict_proba_one (warm restart fixes predict_proba bug)
    x_dict = {col: float(feature_dict.get(col, 0.0)) for col in feature_cols}
    if arf_model is not None:
        pred_proba = arf_model.predict_proba_one(x_dict)
        arf_score = float(pred_proba.get(1, 0.0)) if pred_proba else 0.0
    else:
        arf_score = 0.0

    # (e) Score fusion
    fused, std_dev = fuse_scores(lgbm_score, eif_score, arf_score)

    # (f) Routing
    routing = route_event(source_type, fused)

    return {
        "source_type": source_type,
        "event_type":  event_type,
        "lgbm":        lgbm_score,
        "eif":         eif_score,
        "arf":         arf_score,
        "fused":       fused,
        "std_dev":     std_dev,
        "routing":     routing,
    }


# ── Run core events ──────────────────────────────────────────────────────────
print(f"\n  --- Core Events (10 sources × 3 each = 30 events) ---")
for source, etype, fdict in TEST_EVENTS:
    r = run_inference(source, etype, fdict)
    results.append(r)
    print(f"  [{r['routing']:>8s}] {source:<18s} {etype:<12s}  "
          f"fused={r['fused']:.4f}  lgbm={r['lgbm']:.4f}  "
          f"eif={r['eif']:.4f}  arf={r['arf']:.4f}")

# ── Run edge-case events ─────────────────────────────────────────────────────
print(f"\n  --- Edge-Case Events (4 events) ---")
edge_crashes = 0
for source, etype, fdict in EDGE_EVENTS:
    try:
        r = run_inference(source, etype, fdict)
        results.append(r)
        print(f"  [{r['routing']:>8s}] {source:<18s} {etype:<24s}  "
              f"fused={r['fused']:.4f}  lgbm={r['lgbm']:.4f}  "
              f"eif={r['eif']:.4f}  arf={r['arf']:.4f}")
    except Exception as e:
        edge_crashes += 1
        print(f"  [CRASH!]  {source:<18s} {etype:<24s}  ERROR: {e}")
        CRITICAL_FAILURES.append(f"Edge case crash: {etype}")
        FAIL_COUNT += 1


# ═══════════════════════════════════════════════════════════════════════════════
# §4  RESULTS TABLE
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "─" * 80)
print("  §4  RESULTS TABLE")
print("─" * 80)

header = (f"  {'#':>2s}  {'Source Type':<18s} {'Event Type':<24s} "
          f"{'LGBM':>6s} {'EIF':>6s} {'ARF':>6s} "
          f"{'Fused':>6s} {'StdDev':>7s} {'Route':>10s}")
print(header)
print("  " + "─" * 78)

for idx, r in enumerate(results, 1):
    print(f"  {idx:>2d}  {r['source_type']:<18s} {r['event_type']:<24s} "
          f"{r['lgbm']:>6.4f} {r['eif']:>6.4f} {r['arf']:>6.4f} "
          f"{r['fused']:>6.4f} {r['std_dev']:>7.4f} {r['routing']:>10s}")


# ═══════════════════════════════════════════════════════════════════════════════
# §5  VALIDATION CHECKS -- 7 checks with [PASS]/[FAIL]/[WARN] prefixes
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "─" * 80)
print("  §5  VALIDATION CHECKS")
print("─" * 80)

# Classify results
core_results = [r for r in results if not r["event_type"].startswith("edge_")]
edge_results = [r for r in results if r["event_type"].startswith("edge_")]

normal_events     = [r for r in core_results if r["event_type"] == "normal"]
attack_events     = [r for r in core_results if r["event_type"] == "attack"]
borderline_events = [r for r in core_results if r["event_type"] == "borderline"]

# V1: All fused scores in [0, 1]
all_fused = [r["fused"] for r in results]
check("V1  All fused scores in [0.0, 1.0]",
      all(0.0 <= s <= 1.0 for s in all_fused),
      detail=f"Range: [{min(all_fused):.4f}, {max(all_fused):.4f}]",
      fix="Check score normalisation in fuse_scores() and EIF normalisation")

# V2: All individual model scores in [0, 1]
all_lgbm = [r["lgbm"] for r in results]
all_eif  = [r["eif"]  for r in results]
all_arf  = [r["arf"]  for r in results]
v2_ok = (all(0.0 <= s <= 1.0 for s in all_lgbm) and
         all(0.0 <= s <= 1.0 for s in all_eif) and
         all(0.0 <= s <= 1.0 for s in all_arf))
check("V2  All individual model scores in [0.0, 1.0]",
      v2_ok,
      detail=f"LGBM [{min(all_lgbm):.4f}, {max(all_lgbm):.4f}]  "
             f"EIF [{min(all_eif):.4f}, {max(all_eif):.4f}]  "
             f"ARF [{min(all_arf):.4f}, {max(all_arf):.4f}]",
      fix="Check score clipping/normalisation")

# V3: Fused score variance > 0 (models are not returning constants)
fused_std = float(np.std(all_fused))
check("V3  Fused score variance > 0 (models not returning constants)",
      fused_std > 0.01,
      detail=f"Fused score std = {fused_std:.6f}",
      fix="Models may need retraining — returning constant scores")

# V4: Normal events → majority should be DISCARD
normal_discard  = sum(1 for r in normal_events if r["routing"] == "DISCARD")
normal_monitor  = sum(1 for r in normal_events if r["routing"] == "MONITOR")
normal_escalate = sum(1 for r in normal_events if r["routing"] == "ESCALATE")
check("V4  Normal events: majority routed to DISCARD",
      normal_discard >= len(normal_events) * 0.5,
      detail=f"DISCARD={normal_discard}  MONITOR={normal_monitor}  "
             f"ESCALATE={normal_escalate}  (out of {len(normal_events)})",
      fix="Thresholds may be too low or models too aggressive",
      critical=False)

# V5: Attack events → at least one MONITOR or ESCALATE
attack_escalate = sum(1 for r in attack_events if r["routing"] == "ESCALATE")
attack_monitor  = sum(1 for r in attack_events if r["routing"] == "MONITOR")
attack_discard  = sum(1 for r in attack_events if r["routing"] == "DISCARD")
attack_detected = attack_escalate + attack_monitor
check("V5  Attack events: at least one ESCALATE or MONITOR",
      attack_detected >= 1,
      detail=f"ESCALATE={attack_escalate}  MONITOR={attack_monitor}  "
             f"DISCARD={attack_discard}  (out of {len(attack_events)})",
      fix="Ensemble is not detecting any attacks — check model weights and thresholds")

# V6: Model disagreement signal exists (std_dev > 0.25 on at least one event)
all_std = [r["std_dev"] for r in results]
high_disagree = sum(1 for s in all_std if s > 0.25)
check("V6  Model disagreement signal exists (std_dev > 0.25 on >= 1 event)",
      high_disagree >= 1,
      detail=f"Max std_dev = {max(all_std):.4f}, "
             f"events with std_dev > 0.25: {high_disagree}",
      fix="Models may be perfectly correlated — check EIF and ARF independence",
      critical=False)

# V7: Edge cases → no crashes
check("V7  Edge cases: all 4 ran without crashing",
      edge_crashes == 0,
      detail=f"{len(edge_results)} edge events completed, {edge_crashes} crashes",
      fix="Add input validation / clipping in inference pipeline")


# ═══════════════════════════════════════════════════════════════════════════════
# §7  FINAL SUMMARY
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "─" * 80)
print("  §7  FINAL SUMMARY")
print("─" * 80)

# Routing summary
border_discard  = sum(1 for r in borderline_events if r["routing"] == "DISCARD")
border_monitor  = sum(1 for r in borderline_events if r["routing"] == "MONITOR")
border_escalate = sum(1 for r in borderline_events if r["routing"] == "ESCALATE")

print(f"\n  Events tested: {len(results)} total "
      f"({len(core_results)} core + {len(edge_results)} edge)")
print(f"  Source types:  {len(SOURCE_THRESHOLDS)} "
      f"({', '.join(sorted(SOURCE_THRESHOLDS.keys()))})")
print()
print(f"  Routing breakdown:")
print(f"    Normal     ({len(normal_events):>2d} events):  "
      f"DISCARD={normal_discard}  MONITOR={normal_monitor}  ESCALATE={normal_escalate}")
print(f"    Attack     ({len(attack_events):>2d} events):  "
      f"DISCARD={attack_discard}  MONITOR={attack_monitor}  ESCALATE={attack_escalate}")
print(f"    Borderline ({len(borderline_events):>2d} events):  "
      f"DISCARD={border_discard}  MONITOR={border_monitor}  ESCALATE={border_escalate}")
print(f"    Edge       ({len(edge_results):>2d} events):  "
      f"ran={len(edge_results)}  crashed={edge_crashes}")

print()
print(f"  Score ranges:")
print(f"    LightGBM  [{min(all_lgbm):.4f} .. {max(all_lgbm):.4f}]")
print(f"    EIF       [{min(all_eif):.4f} .. {max(all_eif):.4f}]")
print(f"    ARF       [{min(all_arf):.4f} .. {max(all_arf):.4f}]")
print(f"    Fused     [{min(all_fused):.4f} .. {max(all_fused):.4f}]")

# Warnings
if WARNING_MSGS:
    print(f"\n  Warnings ({len(WARNING_MSGS)}):")
    for w in WARNING_MSGS:
        print(f"    [WARN] {w}")

# Critical failures
if CRITICAL_FAILURES:
    print(f"\n  Critical failures ({len(CRITICAL_FAILURES)}):")
    for f in CRITICAL_FAILURES:
        print(f"    [FAIL] {f}")

# Overall verdict
print()
print(f"  Checks:  {PASS_COUNT} PASS  /  {WARN_COUNT} WARN  /  {FAIL_COUNT} FAIL")

if FAIL_COUNT > 0:
    print()
    print("  +============================================+")
    print("  |  [CRITICAL]  OVERALL: FAIL                 |")
    print("  |  Fix failing checks before deployment      |")
    print("  +============================================+")
    print("=" * 80)
    sys.exit(1)
elif WARN_COUNT > 0:
    print()
    print("  +============================================+")
    print("  |  [WARN]  OVERALL: PASS WITH WARNINGS       |")
    print("  |  Review warnings -- deployment allowed     |")
    print("  +============================================+")
    print("=" * 80)
    sys.exit(0)
else:
    print()
    print("  +============================================+")
    print("  |  [PASS]  OVERALL: PASS                     |")
    print("  |  All checks green -- ready for deployment  |")
    print("  +============================================+")
    print("=" * 80)
    sys.exit(0)
