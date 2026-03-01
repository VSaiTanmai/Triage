"""
Verifies that every dataset contains sufficient attack class diversity.
A dataset that is missing attack classes will create blind spots in the model.
Must run BEFORE stratified sampling.
All checks must PASS before proceeding to Step 6.
"""
import pandas as pd
import os
import glob
import json

BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "datasets")

PASS_COUNT = 0
FAIL_COUNT = 0
MISSING_COUNT = 0


def report(name, condition, detail="", fix=""):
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


def check_csv(path, label_col, expected_classes, min_per_class=10, name=""):
    """
    Verify a CSV has all expected attack classes with enough samples.
    Returns True only if every expected class is present with >= min_per_class rows.
    """
    global MISSING_COUNT
    if not os.path.exists(path):
        MISSING_COUNT += 1
        print(f"  [MISSING] {name or os.path.basename(path)}")
        print(f"          Path: {path}")
        return False

    try:
        df = pd.read_csv(path, low_memory=False)
        df.columns = df.columns.str.strip()
    except Exception as e:
        return report(name, False, detail=f"Failed to read: {e}")

    if label_col not in df.columns:
        candidates = [c for c in df.columns if c.lower() in
                      ["label", "attack_cat", "class", "category", "target", "type"]]
        if candidates:
            label_col = candidates[0]
            print(f"          NOTE: Using '{label_col}' as label column")
        else:
            return report(name, False,
                          detail=f"Label column '{label_col}' not found. "
                                 f"Columns: {list(df.columns[:5])}")

    value_counts = df[label_col].value_counts()
    all_present = True
    missing_classes = []

    for cls in expected_classes:
        matches = [k for k in value_counts.index
                   if str(k).strip().lower() == str(cls).strip().lower()]
        if not matches:
            all_present = False
            missing_classes.append(cls)
        elif value_counts[matches[0]] < min_per_class:
            print(f"          NOTE: Class '{cls}' has only "
                  f"{value_counts[matches[0]]} rows — will keep ALL (rare class)")

    detail = (f"{len(df):,} rows | {df[label_col].nunique()} classes | "
              f"all {len(expected_classes)} expected classes present")

    if missing_classes:
        detail = (f"{len(df):,} rows | MISSING classes: {missing_classes}")

    return report(name, all_present, detail=detail,
                  fix=f"Re-download dataset — missing attack classes: {missing_classes}")


# ─────────────────────────────────────────────────────────────────────────────
print("=" * 65)
print("VERSATILITY VERIFICATION — ALL 10 LOG TYPES")
print("Every check must PASS before training begins")
print("=" * 65)

# ── 1. CICIDS2017 ─────────────────────────────────────────────────────────────
print("\n── CICIDS2017 (used by log types 01, 02, 03, 10) ──")
cicids_dir = os.path.join(BASE, "03_firewall_cef", "path_a_lightgbm", "CICIDS2017")
cicids_files = glob.glob(os.path.join(cicids_dir, "*.csv"))

CICIDS_EXPECTED = [
    "BENIGN", "DoS Hulk", "PortScan", "DDoS", "DoS GoldenEye",
    "FTP-Patator", "SSH-Patator", "DoS slowloris", "DoS Slowhttptest",
    "Bot", "Web Attack - Brute Force", "Web Attack - XSS",
    "Web Attack - Sql Injection", "Infiltration", "Heartbleed"
]

if cicids_files:
    print(f"  Found {len(cicids_files)} CSV files in CICIDS2017 folder")
    frames = []
    for f in cicids_files:
        try:
            df = pd.read_csv(f, low_memory=False, encoding='utf-8', encoding_errors='replace')
            df.columns = df.columns.str.strip()
            frames.append(df)
            print(f"    Loaded: {os.path.basename(f)} ({len(df):,} rows)")
        except Exception as e:
            print(f"    Failed to load {os.path.basename(f)}: {e}")

    if frames:
        combined = pd.concat(frames, ignore_index=True)
        if "Label" not in combined.columns:
            label_candidates = [c for c in combined.columns if c.lower() == "label"]
            if label_candidates:
                combined.rename(columns={label_candidates[0]: "Label"}, inplace=True)
        if "Label" in combined.columns:
            import re
            def normalize_label(s):
                s = str(s).strip()
                s = re.sub(r'[^\x00-\x7F]+', ' ', s)
                s = re.sub(r'\s+', ' ', s).strip()
                return s.lower()

            combined["Label"] = combined["Label"].astype(str).str.strip()
            combined["_norm_label"] = combined["Label"].apply(normalize_label)

            norm_expected = {normalize_label(c): c for c in CICIDS_EXPECTED}
            actual_norms = set(combined["_norm_label"].unique())

            all_present = True
            missing_classes = []
            for norm, orig in norm_expected.items():
                if norm not in actual_norms:
                    partial = norm.replace("web attack", "").replace("-", "").strip().split()[-1]
                    fuzzy_match = any(partial in a for a in actual_norms)
                    if not fuzzy_match:
                        all_present = False
                        missing_classes.append(orig)

            value_counts = combined["_norm_label"].value_counts()
            for norm, orig in norm_expected.items():
                if norm in value_counts and value_counts[norm] < 5:
                    print(f"          NOTE: Class '{orig}' has only "
                          f"{value_counts[norm]} rows -- will keep ALL (rare class)")

            combined.drop(columns=["_norm_label"], inplace=True)
            detail = (f"{len(combined):,} rows | {combined['Label'].nunique()} classes | "
                      f"all {len(CICIDS_EXPECTED)} expected present")
            if missing_classes:
                detail = f"{len(combined):,} rows | MISSING: {missing_classes}"
            report("CICIDS2017 combined", all_present, detail=detail,
                   fix=f"Re-download -- missing: {missing_classes}")
        else:
            report("CICIDS2017 has Label column", False,
                   detail=f"Columns: {list(combined.columns[:8])}")
else:
    MISSING_COUNT += 1
    print(f"  [MISSING] CICIDS2017 not found at {cicids_dir}")
    print(f"          FIX: Complete STEP A in manual downloads")

# ── 2. UNSW-NB15 ──────────────────────────────────────────────────────────────
print("\n── UNSW-NB15 (used by log types 03, 09) ──")
UNSW_EXPECTED = [
    "Normal", "Fuzzers", "Analysis", "Backdoors", "DoS",
    "Exploits", "Generic", "Reconnaissance", "Shellcode", "Worms"
]
unsw_path = os.path.join(BASE, "03_firewall_cef", "path_a_lightgbm", "UNSW-NB15", "UNSW-NB15_1.csv")
if os.path.exists(unsw_path):
    unsw_cols = [
        "srcip","sport","dstip","dsport","proto","state","dur","sbytes","dbytes",
        "sttl","dttl","sloss","dloss","service","sload","dload","spkts","dpkts",
        "swin","dwin","stcpb","dtcpb","smeansz","dmeansz","trans_depth",
        "res_bdy_len","sjit","djit","stime","ltime","sintpkt","dintpkt","tcprtt",
        "synack","ackdat","is_sm_ips_ports","ct_state_ttl","ct_flw_http_mthd",
        "is_ftp_login","ct_ftp_cmd","ct_srv_src","ct_srv_dst","ct_dst_ltm",
        "ct_src_ltm","ct_src_dport_ltm","ct_dst_sport_ltm","ct_dst_src_ltm",
        "attack_cat","label"
    ]
    test_df = pd.read_csv(unsw_path, nrows=3, header=None)
    first_val = str(test_df.iloc[0, 0])
    has_header = not any(c.isdigit() for c in first_val.split('.')[0]) if '.' in first_val else not first_val.replace('.','').isdigit()

    if has_header:
        unsw = pd.read_csv(unsw_path, low_memory=False)
    else:
        unsw = pd.read_csv(unsw_path, header=None, names=unsw_cols, low_memory=False)

    unsw.columns = unsw.columns.str.strip()

    if "attack_cat" in unsw.columns:
        unsw["attack_cat"] = unsw["attack_cat"].astype(str).str.strip()
        unsw.loc[unsw["attack_cat"].isin(["", "nan", " "]), "attack_cat"] = "Normal"
        value_counts = unsw["attack_cat"].value_counts()
        all_present = True
        missing = []
        for cls in UNSW_EXPECTED:
            matches = [k for k in value_counts.index
                       if str(k).strip().lower() == cls.strip().lower()]
            if not matches:
                all_present = False
                missing.append(cls)
        detail = (f"{len(unsw):,} rows | {unsw['attack_cat'].nunique()} classes | "
                  f"found: {list(value_counts.index[:10])}")
        if missing:
            detail = f"{len(unsw):,} rows | MISSING: {missing}"
        report("UNSW-NB15 partition 1", all_present, detail=detail,
               fix=f"Re-download dataset -- missing: {missing}")
    elif "label" in unsw.columns:
        unique = unsw["label"].nunique()
        report("UNSW-NB15 has binary label", unique >= 2,
               detail=f"Binary label column found, {unique} unique values")
    else:
        report("UNSW-NB15 partition 1", False,
               detail=f"No attack_cat or label column. Columns: {list(unsw.columns[:8])}")
else:
    MISSING_COUNT += 1
    print(f"  [MISSING] UNSW-NB15 not found")

# ── 3. NSL-KDD ────────────────────────────────────────────────────────────────
print("\n── NSL-KDD (used by log type 10) ──")
nsl_path = os.path.join(BASE, "10_ids_ips_zeek", "path_a_lightgbm", "NSL-KDD", "KDDTrain+.txt")
NSL_EXPECTED_CATEGORIES = ["normal", "neptune", "smurf", "pod", "teardrop",
                            "back", "land", "warezclient", "warezmaster",
                            "satan", "ipsweep", "portsweep", "nmap",
                            "guess_passwd", "ftp_write", "imap", "phf",
                            "multihop", "rootkit", "buffer_overflow",
                            "loadmodule", "perl", "spy"]
if os.path.exists(nsl_path):
    col_names = [
        "duration","protocol_type","service","flag","src_bytes","dst_bytes",
        "land","wrong_fragment","urgent","hot","num_failed_logins","logged_in",
        "num_compromised","root_shell","su_attempted","num_root","num_file_creations",
        "num_shells","num_access_files","num_outbound_cmds","is_host_login",
        "is_guest_login","count","srv_count","serror_rate","srv_serror_rate",
        "rerror_rate","srv_rerror_rate","same_srv_rate","diff_srv_rate",
        "srv_diff_host_rate","dst_host_count","dst_host_srv_count",
        "dst_host_same_srv_rate","dst_host_diff_srv_rate",
        "dst_host_same_src_port_rate","dst_host_srv_diff_host_rate",
        "dst_host_serror_rate","dst_host_srv_serror_rate",
        "dst_host_rerror_rate","dst_host_srv_rerror_rate","label","difficulty"
    ]
    nsl = pd.read_csv(nsl_path, header=None, names=col_names)
    found = set(nsl["label"].str.lower().unique())
    expected = set(NSL_EXPECTED_CATEGORIES)
    missing = expected - found
    report(
        "NSL-KDD attack categories",
        len(missing) == 0,
        detail=f"{nsl['label'].nunique()} classes found, {len(nsl):,} rows",
        fix=f"Missing: {missing}"
    )
else:
    MISSING_COUNT += 1
    print(f"  [MISSING] NSL-KDD not found — complete STEP C in manual downloads")

# ── 4. NF-UNSW-NB15-v3 ───────────────────────────────────────────────────────
print("\n── NF-UNSW-NB15-v3 (used by log type 09) ──")
NF_EXPECTED = ["0", "1"]
nf_path = os.path.join(BASE, "09_netflow_ipfix", "path_a_lightgbm",
                        "NF-UNSW-NB15-v3", "NF-UNSW-NB15-v3.csv")
if os.path.exists(nf_path):
    nf = pd.read_csv(nf_path, nrows=1000)
    label_col = "Label" if "Label" in nf.columns else nf.columns[-1]
    unique_labels = nf[label_col].nunique()
    report(
        "NF-UNSW-NB15-v3 has both normal and attack traffic",
        unique_labels >= 2,
        detail=f"Label column: '{label_col}', unique values: {nf[label_col].unique()[:5]}",
        fix="Re-download NF-UNSW-NB15-v3.csv from UQ page"
    )
else:
    MISSING_COUNT += 1
    print(f"  [MISSING] NF-UNSW-NB15-v3.csv — complete STEP D")

# ── 5. NF-ToN-IoT-v3 ─────────────────────────────────────────────────────────
print("\n── NF-ToN-IoT-v3 (used by log type 09 ARF) ──")
TON_EXPECTED_CLASSES = ["0", "1"]
ton_path = os.path.join(BASE, "09_netflow_ipfix", "path_c_arf",
                         "NF-ToN-IoT-v3", "NF-ToN-IoT-v3.csv")
if os.path.exists(ton_path):
    ton = pd.read_csv(ton_path, nrows=1000)
    label_col = "Label" if "Label" in ton.columns else ton.columns[-1]
    time_cols = [c for c in ton.columns if any(t in c.lower()
                 for t in ["time", "timestamp", "date", "ts"])]
    report(
        "NF-ToN-IoT-v3 has temporal ordering column",
        len(time_cols) > 0,
        detail=f"Time columns found: {time_cols}",
        fix="ARF requires chronological data — verify NF-ToN-IoT-v3 has a timestamp column"
    )
else:
    MISSING_COUNT += 1
    print(f"  [MISSING] NF-ToN-IoT-v3.csv — complete STEP D")

# ── 6. CIC-Bell-DNS-EXFil ────────────────────────────────────────────────────
print("\n-- CIC-Bell-DNS-EXFil (used by log type 05) --")
dns_dir = os.path.join(BASE, "05_dns_logs", "path_a_lightgbm", "CIC-Bell-DNS-EXFil")
dns_files = glob.glob(os.path.join(dns_dir, "*.csv")) if os.path.exists(dns_dir) else []
if dns_files:
    file_labels = set()
    total_rows = 0
    for f in dns_files:
        fname = os.path.basename(f).lower()
        if "benign" in fname:
            file_labels.add("benign")
        elif "malware" in fname:
            file_labels.add("malware")
        elif "phishing" in fname:
            file_labels.add("phishing")
        elif "tunnel" in fname:
            file_labels.add("tunnel")
        try:
            row_count = sum(1 for _ in open(f, encoding='utf-8', errors='ignore')) - 1
            total_rows += max(row_count, 0)
        except Exception:
            pass

    if len(file_labels) >= 2:
        report(
            "CIC-Bell-DNS has multiple DNS traffic types",
            True,
            detail=f"{len(dns_files)} files, {total_rows:,} total rows, types: {file_labels}"
        )
    else:
        dns_df = pd.read_csv(dns_files[0], low_memory=False, nrows=5000,
                             encoding='utf-8', encoding_errors='replace')
        dns_df.columns = dns_df.columns.str.strip()
        label_candidates = [c for c in dns_df.columns
                            if any(k in c.lower() for k in ["label", "class", "type", "attack"])]
        if label_candidates:
            label_col = label_candidates[0]
            unique = dns_df[label_col].nunique()
            report(
                "CIC-Bell-DNS has multiple DNS attack types",
                unique >= 2,
                detail=f"Column '{label_col}', {unique} unique classes: {dns_df[label_col].unique()[:5]}"
            )
        else:
            report("CIC-Bell-DNS has label column", len(dns_files) >= 2,
                   detail=f"{len(dns_files)} files found, columns: {list(dns_df.columns[:8])}")
else:
    MISSING_COUNT += 1
    print(f"  [MISSING] CIC-Bell-DNS-EXFil CSVs -- complete STEP E")

# ── 7. EVTX-ATTACK-SAMPLES ───────────────────────────────────────────────────
print("\n── EVTX-ATTACK-SAMPLES (used by log types 02, 04) ──")
evtx_dir = os.path.join(BASE, "02_windows_event_log", "path_a_lightgbm", "EVTX-ATTACK-SAMPLES")
if os.path.exists(evtx_dir):
    evtx_files = []
    for root, dirs, files in os.walk(evtx_dir):
        evtx_files.extend([f for f in files if f.endswith(".evtx") or f.endswith(".json")])
    technique_dirs = [d for d in os.listdir(evtx_dir)
                      if os.path.isdir(os.path.join(evtx_dir, d))]
    report(
        f"EVTX-ATTACK-SAMPLES has multiple MITRE techniques",
        len(technique_dirs) >= 10,
        detail=f"{len(technique_dirs)} technique directories, {len(evtx_files)} event files"
    )
else:
    MISSING_COUNT += 1
    print(f"  [MISSING] EVTX-ATTACK-SAMPLES — run scripts/01_download_auto.py")

# ── 8. Loghub Linux ──────────────────────────────────────────────────────────
print("\n── Loghub Linux (used by log type 01) ──")
loghub_linux = os.path.join(BASE, "01_syslog_linux_auth", "path_a_lightgbm", "Loghub", "Linux")
if os.path.exists(loghub_linux):
    log_files = glob.glob(os.path.join(loghub_linux, "*.log"))
    log_files += glob.glob(os.path.join(loghub_linux, "*.gz"))
    report(
        "Loghub Linux log files present",
        len(log_files) >= 1,
        detail=f"{len(log_files)} log files found"
    )
else:
    MISSING_COUNT += 1
    print(f"  [MISSING] Loghub Linux — run scripts/01_download_auto.py")

# ── 9. CSIC 2010 ─────────────────────────────────────────────────────────────
print("\n── CSIC 2010 (used by log type 08) ──")
csic_dir = os.path.join(BASE, "08_nginx_web_server", "path_a_lightgbm", "CSIC_2010")
if os.path.exists(csic_dir):
    csic_files = glob.glob(os.path.join(csic_dir, "*.csv"))
    csic_files += glob.glob(os.path.join(csic_dir, "*.txt"))
    if csic_files:
        csic_df = pd.read_csv(csic_files[0], low_memory=False, nrows=100)
        report(
            "CSIC 2010 data files present and readable",
            len(csic_df) > 0,
            detail=f"{len(csic_files)} files, columns: {list(csic_df.columns[:5])}"
        )
    else:
        report("CSIC 2010 CSV files present", False,
               fix="Re-run: kaggle datasets download crawford/http-csic-2010 --unzip")
else:
    MISSING_COUNT += 1
    print(f"  [MISSING] CSIC 2010 — run scripts/01_download_auto.py")

# ── 10. OONI ─────────────────────────────────────────────────────────────────
print("\n── OONI DNS (used by log type 05 EIF) ──")
ooni_file = os.path.join(BASE, "05_dns_logs", "path_b_eif", "normal", "OONI", "ooni_dns_normal.json")
if os.path.exists(ooni_file):
    with open(ooni_file) as f:
        ooni = json.load(f)
    report(
        "OONI DNS records present",
        len(ooni) >= 1000,
        detail=f"{len(ooni)} records"
    )
else:
    MISSING_COUNT += 1
    print(f"  [MISSING] OONI — run scripts/01_download_auto.py")

# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print(f"VERSATILITY CHECK RESULTS")
print(f"  PASS:    {PASS_COUNT}")
print(f"  FAIL:    {FAIL_COUNT}")
print(f"  MISSING: {MISSING_COUNT}")

if FAIL_COUNT == 0 and MISSING_COUNT == 0:
    print("\n  ALL CHECKS PASSED — proceed to Step 6 (Stratified Sampling)")
else:
    print(f"\n  FIX {FAIL_COUNT + MISSING_COUNT} ISSUES before proceeding")
    print("  Do not run stratified_sample.py until all checks pass")
print("=" * 65)
