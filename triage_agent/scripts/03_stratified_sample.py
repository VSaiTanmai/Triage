"""
Stratified sampling by attack class.
- Keeps ALL rows of rare attack classes (< ROWS_PER_CLASS)
- Caps common classes at ROWS_PER_CLASS
- Caps normal/benign at NORMAL_ROWS
- For ARF: preserves chronological order using evenly spaced sampling
Output: features_combined.csv, features_normal_only.csv, features_arf_stream.csv
"""
import pandas as pd
import numpy as np
import os
import glob

BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "datasets")

ROWS_PER_CLASS = 2000
NORMAL_ROWS    = 10000
NORMAL_LABELS  = {"0", "normal", "benign", "background", "0.0"}


def is_normal(label):
    return str(label).strip().lower() in NORMAL_LABELS


def stratified_sample(df, label_col, dataset_name=""):
    """Sample fixed rows per class, keeping all rows for rare classes."""
    parts = []
    counts = df[label_col].value_counts()
    print(f"\n  {dataset_name} — {df[label_col].nunique()} classes, {len(df):,} rows:")
    
    for label, group in df.groupby(label_col):
        target = NORMAL_ROWS if is_normal(label) else ROWS_PER_CLASS
        if len(group) <= target:
            parts.append(group)
            tag = "KEPT ALL (rare)" if not is_normal(label) else "capped"
            print(f"    {str(label):<35} {len(group):>7,} rows  ->  {len(group):>7,}  [{tag}]")
        else:
            sampled = group.sample(n=target, random_state=42)
            parts.append(sampled)
            print(f"    {str(label):<35} {len(group):>7,} rows  ->  {target:>7,}")
    
    result = pd.concat(parts).sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"  -> Final: {len(result):,} rows, all {df[label_col].nunique()} classes preserved")
    return result


def temporal_stratified_sample(df, label_col, dataset_name=""):
    """
    Stratified sample for ARF — preserves chronological order.
    Uses evenly spaced indices across the timeline for each class.
    Does NOT shuffle — ARF requires strict time order.
    """
    parts = []
    print(f"\n  {dataset_name} (ARF temporal) — {df[label_col].nunique()} classes:")
    
    for label, group in df.groupby(label_col):
        target = NORMAL_ROWS if is_normal(label) else ROWS_PER_CLASS
        if len(group) <= target:
            parts.append(group)
            print(f"    {str(label):<35} {len(group):>7,} -> {len(group):>7,} [KEPT ALL]")
        else:
            indices = np.linspace(0, len(group) - 1, target, dtype=int)
            parts.append(group.iloc[indices])
            print(f"    {str(label):<35} {len(group):>7,} -> {target:>7,} [evenly spaced]")
    
    result = pd.concat(parts).sort_index().reset_index(drop=True)
    print(f"  -> Final: {len(result):,} rows, chronological order preserved")
    return result


UNSW_COL_NAMES = [
    "srcip","sport","dstip","dsport","proto","state","dur","sbytes","dbytes",
    "sttl","dttl","sloss","dloss","service","sload","dload","spkts","dpkts",
    "swin","dwin","stcpb","dtcpb","smeansz","dmeansz","trans_depth",
    "res_bdy_len","sjit","djit","stime","ltime","sintpkt","dintpkt","tcprtt",
    "synack","ackdat","is_sm_ips_ports","ct_state_ttl","ct_flw_http_mthd",
    "is_ftp_login","ct_ftp_cmd","ct_srv_src","ct_srv_dst","ct_dst_ltm",
    "ct_src_ltm","ct_src_dport_ltm","ct_dst_sport_ltm","ct_dst_src_ltm",
    "attack_cat","label"
]


def load_with_header(path, label_col_hint=None):
    """Load a CSV, auto-detect label column. Handles headerless UNSW-NB15."""
    peek = pd.read_csv(path, nrows=2, header=None)
    first_val = str(peek.iloc[0, 0])
    looks_like_ip = "." in first_val and all(
        p.isdigit() for p in first_val.split(".") if p)

    if looks_like_ip and peek.shape[1] >= 48:
        df = pd.read_csv(path, header=None, low_memory=False)
        if df.shape[1] == len(UNSW_COL_NAMES):
            df.columns = UNSW_COL_NAMES
        elif df.shape[1] == len(UNSW_COL_NAMES) + 1:
            df.columns = UNSW_COL_NAMES + ["extra"]
        else:
            df.columns = UNSW_COL_NAMES[:df.shape[1]]
        df["attack_cat"] = df["attack_cat"].astype(str).str.strip()
        df.loc[df["attack_cat"].isin(["", "nan", " ", "None"]), "attack_cat"] = "Normal"
        print(f"  NOTE: Loaded headerless CSV with {len(df):,} rows, assigned UNSW column names")
        return df, "attack_cat"

    df = pd.read_csv(path, low_memory=False)
    df.columns = df.columns.str.strip()

    if label_col_hint and label_col_hint in df.columns:
        return df, label_col_hint

    candidates = [c for c in df.columns if c.lower() in
                  ["label", "attack_cat", "class", "category", "target", "type", "attack"]]
    if candidates:
        return df, candidates[0]

    return df, df.columns[-1]


all_lightgbm = []
all_normal_eif = []
all_arf_stream = []


# ── CICIDS2017 ────────────────────────────────────────────────────────────────
print("=" * 65)
print("Processing CICIDS2017")
print("=" * 65)
cicids_dir = os.path.join(BASE, "03_firewall_cef", "path_a_lightgbm", "CICIDS2017")
cicids_files = glob.glob(os.path.join(cicids_dir, "*.csv"))
cicids_files = [f for f in cicids_files if "_combined" not in f and "_stratified" not in f]

if cicids_files:
    frames = [pd.read_csv(f, low_memory=False) for f in cicids_files]
    for df in frames:
        df.columns = df.columns.str.strip()
    cicids = pd.concat(frames, ignore_index=True)
    
    label_col = "Label"
    cicids_sampled = stratified_sample(cicids, label_col, "CICIDS2017")
    
    cicids_sampled["binary_label"] = (~cicids_sampled[label_col].apply(is_normal)).astype(int)
    cicids_sampled["attack_type"] = cicids_sampled[label_col].astype(str)
    cicids_sampled["source_dataset"] = "cicids2017"
    
    cicids_normal = cicids_sampled[cicids_sampled[label_col].apply(is_normal)].copy()
    
    all_lightgbm.append(cicids_sampled)
    all_normal_eif.append(cicids_normal)
    
    for folder in ["01_syslog_linux_auth", "02_windows_event_log",
                   "03_firewall_cef", "10_ids_ips_zeek"]:
        out = os.path.join(BASE, folder, "path_a_lightgbm", "CICIDS2017",
                           "cicids2017_stratified.csv")
        cicids_sampled.to_csv(out, index=False)
        size = os.path.getsize(out) / (1024*1024)
        print(f"  Saved {os.path.basename(out)} to {folder} ({size:.1f} MB)")
else:
    print("  SKIP: CICIDS2017 not found — run manual STEP A first")


# ── UNSW-NB15 ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("Processing UNSW-NB15")
print("=" * 65)
unsw_path = os.path.join(BASE, "03_firewall_cef", "path_a_lightgbm",
                          "UNSW-NB15", "UNSW-NB15_1.csv")
if os.path.exists(unsw_path):
    unsw, label_col = load_with_header(unsw_path, "attack_cat")
    
    unsw_sampled = stratified_sample(unsw, label_col, "UNSW-NB15")
    unsw_sampled["binary_label"] = (~unsw_sampled[label_col].apply(is_normal)).astype(int)
    unsw_sampled["attack_type"] = unsw_sampled[label_col].astype(str)
    unsw_sampled["source_dataset"] = "unsw_nb15"
    
    binary_col = "label" if "label" in unsw.columns else label_col
    unsw_normal = unsw_sampled[unsw_sampled["binary_label"] == 0].copy()
    
    all_lightgbm.append(unsw_sampled)
    all_normal_eif.append(unsw_normal)
    
    unsw_temporal = temporal_stratified_sample(unsw, label_col, "UNSW-NB15")
    if "Stime" in unsw_temporal.columns:
        unsw_temporal = unsw_temporal.sort_values("Stime").reset_index(drop=True)
    unsw_temporal["binary_label"] = (~unsw_temporal[label_col].apply(is_normal)).astype(int)
    unsw_temporal["source_dataset"] = "unsw_nb15"
    all_arf_stream.append(unsw_temporal)
    
    for folder in ["03_firewall_cef", "09_netflow_ipfix"]:
        out_a = os.path.join(BASE, folder, "path_a_lightgbm", "UNSW-NB15",
                             "unsw_stratified.csv")
        os.makedirs(os.path.dirname(out_a), exist_ok=True)
        unsw_sampled.to_csv(out_a, index=False)
        out_b = os.path.join(BASE, folder, "path_b_eif", "normal",
                             "unsw_normal_only.csv")
        os.makedirs(os.path.dirname(out_b), exist_ok=True)
        unsw_normal.to_csv(out_b, index=False)
        print(f"  Saved to {folder}")
else:
    print("  SKIP: UNSW-NB15_1.csv not found — run manual STEP B")


# ── NSL-KDD ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("Processing NSL-KDD")
print("=" * 65)
nsl_path = os.path.join(BASE, "10_ids_ips_zeek", "path_a_lightgbm",
                         "NSL-KDD", "KDDTrain+.txt")
if os.path.exists(nsl_path):
    col_names = [
        "duration","protocol_type","service","flag","src_bytes","dst_bytes",
        "land","wrong_fragment","urgent","hot","num_failed_logins","logged_in",
        "num_compromised","root_shell","su_attempted","num_root",
        "num_file_creations","num_shells","num_access_files","num_outbound_cmds",
        "is_host_login","is_guest_login","count","srv_count","serror_rate",
        "srv_serror_rate","rerror_rate","srv_rerror_rate","same_srv_rate",
        "diff_srv_rate","srv_diff_host_rate","dst_host_count","dst_host_srv_count",
        "dst_host_same_srv_rate","dst_host_diff_srv_rate",
        "dst_host_same_src_port_rate","dst_host_srv_diff_host_rate",
        "dst_host_serror_rate","dst_host_srv_serror_rate",
        "dst_host_rerror_rate","dst_host_srv_rerror_rate","label","difficulty"
    ]
    nsl = pd.read_csv(nsl_path, header=None, names=col_names)
    nsl_sampled = stratified_sample(nsl, "label", "NSL-KDD")
    nsl_sampled["binary_label"] = (nsl_sampled["label"] != "normal").astype(int)
    nsl_sampled["attack_type"] = nsl_sampled["label"].astype(str)
    nsl_sampled["source_dataset"] = "nsl_kdd"
    
    all_lightgbm.append(nsl_sampled)
    
    out = os.path.join(BASE, "10_ids_ips_zeek", "path_a_lightgbm",
                        "NSL-KDD", "nsl_kdd_stratified.csv")
    nsl_sampled.to_csv(out, index=False)
    print(f"  Saved nsl_kdd_stratified.csv")
else:
    print("  SKIP: KDDTrain+.txt not found — run manual STEP C")


# ── NF-UNSW-NB15-v3 ──────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("Processing NF-UNSW-NB15-v3")
print("=" * 65)
nf_path = os.path.join(BASE, "09_netflow_ipfix", "path_a_lightgbm",
                        "NF-UNSW-NB15-v3", "NF-UNSW-NB15-v3.csv")
if os.path.exists(nf_path):
    nf, label_col = load_with_header(nf_path, "Label")
    nf_sampled = stratified_sample(nf, label_col, "NF-UNSW-NB15-v3")
    nf_sampled["binary_label"] = (~nf_sampled[label_col].apply(is_normal)).astype(int)
    nf_sampled["source_dataset"] = "nf_unsw_nb15_v3"
    
    nf_normal = nf_sampled[nf_sampled["binary_label"] == 0].copy()
    
    all_lightgbm.append(nf_sampled)
    all_normal_eif.append(nf_normal)
    
    out_a = os.path.join(BASE, "09_netflow_ipfix", "path_a_lightgbm",
                          "NF-UNSW-NB15-v3", "nf_unsw_stratified.csv")
    out_b = os.path.join(BASE, "09_netflow_ipfix", "path_b_eif",
                          "normal", "nf_unsw_normal_only.csv")
    nf_sampled.to_csv(out_a, index=False)
    nf_normal.to_csv(out_b, index=False)
    print(f"  Saved nf_unsw_stratified.csv and nf_unsw_normal_only.csv")
else:
    print("  SKIP: NF-UNSW-NB15-v3.csv not found — run manual STEP D")


# ── NF-ToN-IoT-v3 (ARF) ──────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("Processing NF-ToN-IoT-v3 (ARF stream) -- chunked reading for 5GB file")
print("=" * 65)
ton_path = os.path.join(BASE, "09_netflow_ipfix", "path_c_arf",
                         "NF-ToN-IoT-v3", "NF-ToN-IoT-v3.csv")
if os.path.exists(ton_path):
    CHUNK_SIZE = 500_000
    sampled_chunks = []
    label_col = "Label"
    total_rows = 0
    chunk_num = 0

    for chunk in pd.read_csv(ton_path, low_memory=False, chunksize=CHUNK_SIZE):
        chunk.columns = chunk.columns.str.strip()
        chunk_num += 1
        total_rows += len(chunk)

        if label_col not in chunk.columns:
            candidates = [c for c in chunk.columns
                          if c.lower() in ["label", "attack", "class"]]
            label_col = candidates[0] if candidates else chunk.columns[-1]

        for lbl, group in chunk.groupby(label_col):
            n_keep = min(len(group), max(50, 2000 // max(chunk_num, 1)))
            if len(group) <= n_keep:
                sampled_chunks.append(group)
            else:
                sampled_chunks.append(group.sample(n=n_keep, random_state=42))

        if chunk_num % 5 == 0:
            print(f"  ... processed chunk {chunk_num} ({total_rows:,} rows so far)")

    print(f"  Total rows scanned: {total_rows:,} across {chunk_num} chunks")

    ton = pd.concat(sampled_chunks, ignore_index=True)
    print(f"  Pre-dedup sample: {len(ton):,} rows")

    ton_temporal = temporal_stratified_sample(ton, label_col, "NF-ToN-IoT-v3")
    ton_temporal["binary_label"] = (~ton_temporal[label_col].apply(is_normal)).astype(int)
    ton_temporal["source_dataset"] = "nf_ton_iot_v3"

    time_cols = [c for c in ton_temporal.columns
                 if any(t in c.lower() for t in ["time", "ts", "date", "timestamp"])]
    if time_cols:
        ton_temporal = ton_temporal.sort_values(time_cols[0]).reset_index(drop=True)
        print(f"  Sorted by temporal column: {time_cols[0]}")

    all_arf_stream.append(ton_temporal)

    out = os.path.join(BASE, "09_netflow_ipfix", "path_c_arf",
                        "nf_ton_iot_temporal.csv")
    ton_temporal.to_csv(out, index=False)
    print(f"  Saved nf_ton_iot_temporal.csv ({len(ton_temporal):,} rows)")

    del ton, sampled_chunks
    import gc; gc.collect()
else:
    print("  SKIP: NF-ToN-IoT-v3.csv not found -- run manual STEP D")


# ── COMBINE AND SAVE MASTER FEATURE FILES ────────────────────────────────────
print("\n" + "=" * 65)
print("Saving master feature files")
print("=" * 65)

output_dir = os.path.dirname(BASE)

if all_lightgbm:
    combined = pd.concat(all_lightgbm, ignore_index=True)
    out = os.path.join(output_dir, "features_combined.csv")
    combined.to_csv(out, index=False)
    print(f"  features_combined.csv: {len(combined):,} rows, "
          f"{combined['binary_label'].sum():,} attacks")

if all_normal_eif:
    normal_combined = pd.concat(all_normal_eif, ignore_index=True)
    out = os.path.join(output_dir, "features_normal_only.csv")
    normal_combined.to_csv(out, index=False)
    print(f"  features_normal_only.csv: {len(normal_combined):,} rows (EIF training)")

if all_arf_stream:
    arf_combined = pd.concat(all_arf_stream, ignore_index=True)
    out = os.path.join(output_dir, "features_arf_stream.csv")
    arf_combined.to_csv(out, index=False)
    print(f"  features_arf_stream.csv: {len(arf_combined):,} rows (ARF streaming)")

print("\nStratified sampling complete.")
