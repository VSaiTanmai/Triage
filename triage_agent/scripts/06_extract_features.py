"""
Extracts the exact feature vector that ClickHouse Materialized Views
produce at inference time. Training and serving must use identical features
to avoid train-serve skew.
"""
import pandas as pd
import numpy as np
import os
import sys
import joblib

def log(msg):
    print(msg, flush=True)

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SEVERITY_MAP = {
    "low": 1, "medium": 2, "high": 3, "critical": 4,
    "error": 3, "warning": 2, "info": 1, "debug": 0
}

SOURCE_TYPE_MAP = {
    "syslog": 1, "windows_event": 2, "firewall": 3, "active_directory": 4,
    "dns": 5, "cloudtrail": 6, "kubernetes": 7, "nginx": 8,
    "netflow": 9, "ids_ips": 10
}

FEATURE_COLUMNS = [
    "hour_of_day",
    "day_of_week",
    "severity_numeric",
    "source_type_numeric",
    "src_bytes",
    "dst_bytes",
    "event_freq_1m",
    "protocol",
    "dst_port",
    "template_rarity",
    "threat_intel_flag",
    "duration",
    "same_srv_rate",
    "diff_srv_rate",
    "serror_rate",
    "rerror_rate",
    "count",
    "srv_count",
    "dst_host_count",
    "dst_host_srv_count",
]


def extract_features(df, source_type, label_col=None):
    """
    Maps raw dataset columns to the canonical feature vector.
    All features must match what ClickHouse MVs compute at inference time.
    """
    features = pd.DataFrame(index=df.index)

    ts_col = next((c for c in df.columns
                   if any(k in c.lower() for k in ["timestamp", "time", "ts", "date"])), None)
    if ts_col:
        ts = pd.to_datetime(df[ts_col], errors='coerce')
        features["hour_of_day"] = ts.dt.hour.fillna(12).astype(int)
        features["day_of_week"] = ts.dt.dayofweek.fillna(0).astype(int)
    else:
        features["hour_of_day"] = 12
        features["day_of_week"] = 0

    sev_col = next((c for c in df.columns if "severity" in c.lower()), None)
    if sev_col:
        features["severity_numeric"] = df[sev_col].astype(str).str.lower().map(
            SEVERITY_MAP).fillna(1)
    else:
        features["severity_numeric"] = 1

    features["source_type_numeric"] = SOURCE_TYPE_MAP.get(source_type, 0)

    src_bytes_col = next((c for c in df.columns
                          if any(k in c.lower() for k in
                                 ["src_bytes", "tot_bwd_pkts", "flow bytes",
                                  "sbytes", "originbytes", "bytestotal"])), None)
    features["src_bytes"] = df[src_bytes_col].fillna(0) if src_bytes_col else 0

    dst_bytes_col = next((c for c in df.columns
                          if any(k in c.lower() for k in
                                 ["dst_bytes", "tot_fwd_pkts", "dbytes",
                                  "responsebytes", "bytestransferred"])), None)
    features["dst_bytes"] = df[dst_bytes_col].fillna(0) if dst_bytes_col else 0

    dur_col = next((c for c in df.columns
                    if "duration" in c.lower() or c.lower() == "dur"), None)
    if dur_col:
        features["event_freq_1m"] = (60.0 / df[dur_col].replace(0, 1)
                                     .abs().fillna(1)).clip(0, 1000)
        features["duration"] = df[dur_col].fillna(0).abs()
    else:
        features["event_freq_1m"] = 1.0
        features["duration"] = 0.0

    proto_map = {"tcp": 6, "udp": 17, "icmp": 1,
                 "TCP": 6, "UDP": 17, "ICMP": 1, "6": 6, "17": 17, "1": 1}
    proto_col = next((c for c in df.columns
                      if "proto" in c.lower() or c.lower() == "protocol"), None)
    if proto_col:
        features["protocol"] = df[proto_col].astype(str).map(
            proto_map).fillna(df[proto_col].apply(
            lambda x: int(x) if str(x).isdigit() else 0))
    else:
        features["protocol"] = 0

    port_col = next((c for c in df.columns
                     if "dst_port" in c.lower() or "dport" in c.lower()
                     or "destination port" in c.lower()
                     or "destport" in c.lower()
                     or "destinationport" in c.lower()), None)
    features["dst_port"] = df[port_col].fillna(0) if port_col else 0

    for feat in ["same_srv_rate", "diff_srv_rate", "serror_rate",
                 "rerror_rate", "count", "srv_count",
                 "dst_host_count", "dst_host_srv_count"]:
        features[feat] = df[feat].fillna(0) if feat in df.columns else 0

    features["template_rarity"] = 0.5

    features["threat_intel_flag"] = 0

    if "binary_label" in df.columns:
        features["label"] = df["binary_label"].astype(int)
    elif label_col and label_col in df.columns:
        features["label"] = (~df[label_col].astype(str).str.lower().isin(
            {"0", "normal", "benign", "background"})).astype(int)
    
    if "attack_type" in df.columns:
        features["attack_type"] = df["attack_type"].astype(str)
    if "source_dataset" in df.columns:
        features["source_dataset"] = df["source_dataset"].astype(str)

    return features.fillna(0)


datasets_to_process = [
    ("features_combined.csv",    "binary_label", None),
    ("features_normal_only.csv", "binary_label", None),
    ("features_arf_stream.csv",  "binary_label", None),
]

last_features = None
for filename, label_col, source_type in datasets_to_process:
    path = os.path.join(BASE, filename)
    if not os.path.exists(path):
        log(f"SKIP: {filename} not found - run 03_stratified_sample.py first")
        continue

    log(f"\nExtracting features from {filename}...")
    df = pd.read_csv(path, low_memory=False, encoding='utf-8', encoding_errors='replace')
    log(f"  Loaded {len(df):,} rows, {len(df.columns)} columns")

    if "source_type_name" in df.columns:
        parts = []
        for src in df["source_type_name"].unique():
            mask = df["source_type_name"] == src
            chunk = extract_features(df[mask], str(src), label_col)
            parts.append(chunk)
            log(f"    source={src}: {len(chunk):,} rows")
        features = pd.concat(parts, ignore_index=True)
    else:
        features = extract_features(df, "mixed", label_col)

    out_path = os.path.join(BASE, filename.replace(".csv", "_features.csv"))
    features.to_csv(out_path, index=False)
    last_features = features

    feature_cols = [c for c in features.columns
                    if c not in ["label", "attack_type", "source_dataset",
                                  "source_type_name"]]
    log(f"  Rows: {len(features):,}")
    if "label" in features.columns:
        log(f"  Attacks: {int(features['label'].sum()):,} / Normal: {int((features['label']==0).sum()):,}")
    log(f"  Features ({len(feature_cols)}): {feature_cols}")
    log(f"  Saved: {out_path}")

if last_features is not None:
    feature_cols_final = [c for c in FEATURE_COLUMNS if c in last_features.columns]
else:
    feature_cols_final = list(FEATURE_COLUMNS)

models_dir = os.path.join(BASE, "models")
os.makedirs(models_dir, exist_ok=True)
joblib.dump(feature_cols_final, os.path.join(models_dir, "feature_cols.pkl"))
log(f"\nSaved feature_cols.pkl ({len(feature_cols_final)} features): {feature_cols_final}")
