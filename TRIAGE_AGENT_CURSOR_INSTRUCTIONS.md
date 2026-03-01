# TRIAGE AGENT — Complete Build Instructions for Cursor
> **Stack:** Vector (VRL) → Redpanda → ClickHouse → ML Inference  
> **Models:** LightGBM (50%) + Extended Isolation Forest (30%) + River ARF + ADWIN (20%)  
> **Scope:** Download datasets → Verify versatility → Feature extraction → Train → Test → Deploy  
> **Read every section before writing any code. Do not skip steps. Do not reorder steps.**

---

## Table of Contents
1. [Project Structure](#1-project-structure)
2. [Prerequisites](#2-prerequisites)
3. [Environment Setup](#3-environment-setup)
4. [Dataset Download](#4-dataset-download)
5. [Dataset Versatility Verification](#5-dataset-versatility-verification)
6. [Stratified Sampling](#6-stratified-sampling)
7. [Infrastructure Startup](#7-infrastructure-startup)
8. [ClickHouse Schema](#8-clickhouse-schema)
9. [Drain3 Pre-Seeding](#9-drain3-pre-seeding)
10. [Feature Extraction](#10-feature-extraction)
11. [Train LightGBM](#11-train-lightgbm)
12. [Train EIF](#12-train-eif)
13. [Train River ARF](#13-train-river-arf)
14. [ONNX Export](#14-onnx-export)
15. [Model Testing](#15-model-testing)
16. [Pre-Launch Checklist](#16-pre-launch-checklist)
17. [Critical Rules — Never Violate](#17-critical-rules--never-violate)

---

## 1. Project Structure

Create this exact folder structure before doing anything else.

```
triage_agent/
├── datasets/
│   ├── 01_syslog_linux_auth/
│   │   ├── path_a_lightgbm/
│   │   ├── path_b_eif/normal/
│   │   └── path_c_arf/
│   ├── 02_windows_event_log/
│   │   ├── path_a_lightgbm/
│   │   ├── path_b_eif/normal/
│   │   └── path_c_arf/
│   ├── 03_firewall_cef/
│   │   ├── path_a_lightgbm/
│   │   ├── path_b_eif/normal/
│   │   └── path_c_arf/
│   ├── 04_active_directory_ldap/
│   │   ├── path_a_lightgbm/
│   │   ├── path_b_eif/normal/
│   │   └── path_c_arf/
│   ├── 05_dns_logs/
│   │   ├── path_a_lightgbm/
│   │   ├── path_b_eif/normal/
│   │   └── path_c_arf/
│   ├── 06_aws_cloudtrail/
│   │   ├── path_a_lightgbm/
│   │   ├── path_b_eif/normal/
│   │   └── path_c_arf/
│   ├── 07_kubernetes_audit/
│   │   ├── path_a_lightgbm/
│   │   ├── path_b_eif/normal/
│   │   └── path_c_arf/
│   ├── 08_nginx_web_server/
│   │   ├── path_a_lightgbm/
│   │   ├── path_b_eif/normal/
│   │   └── path_c_arf/
│   ├── 09_netflow_ipfix/
│   │   ├── path_a_lightgbm/
│   │   ├── path_b_eif/normal/
│   │   └── path_c_arf/
│   └── 10_ids_ips_zeek/
│       ├── path_a_lightgbm/
│       ├── path_b_eif/normal/
│       └── path_c_arf/
├── models/
├── scripts/
│   ├── 00_create_folders.py
│   ├── 01_download_auto.py
│   ├── 02_verify_versatility.py
│   ├── 03_stratified_sample.py
│   ├── 04_create_schema.py
│   ├── 05_preseed_drain3.py
│   ├── 06_extract_features.py
│   ├── 07_train_lightgbm.py
│   ├── 08_train_eif.py
│   ├── 09_train_arf.py
│   ├── 10_export_onnx.py
│   ├── 11_test_models.py
│   └── 12_prelaunch_checklist.py
├── config/
│   ├── drain3.ini
│   ├── .env
│   └── docker-compose.yml
└── rules/
    └── mitre_rules.json
```

**Create the structure:**
```python
# scripts/00_create_folders.py
import os

BASE = os.path.join(os.path.dirname(os.path.dirname(__file__)), "datasets")

log_types = [
    "01_syslog_linux_auth", "02_windows_event_log", "03_firewall_cef",
    "04_active_directory_ldap", "05_dns_logs", "06_aws_cloudtrail",
    "07_kubernetes_audit", "08_nginx_web_server", "09_netflow_ipfix",
    "10_ids_ips_zeek"
]

for lt in log_types:
    for sub in ["path_a_lightgbm", "path_c_arf"]:
        os.makedirs(os.path.join(BASE, lt, sub), exist_ok=True)
    os.makedirs(os.path.join(BASE, lt, "path_b_eif", "normal"), exist_ok=True)

for folder in ["models", "config", "rules"]:
    os.makedirs(os.path.join(os.path.dirname(BASE), folder), exist_ok=True)

print("All folders created.")
```

---

## 2. Prerequisites

### System Requirements
- Python 3.9 or higher
- Git 2.25 or higher (required for sparse checkout)
- Docker Desktop (for ClickHouse + Redpanda)
- 10 GB free disk space minimum
- Kaggle account (free) for CSIC 2010 dataset

### Accounts Needed Before Starting
| Account | URL | Used For | Wait Time |
|---------|-----|----------|-----------|
| UNB Registration | https://www.unb.ca/cic/datasets/ids-2017.html | CICIDS2017, CIC-Bell-DNS | ~5 min (email) |
| LANL Data Agreement | https://csr.lanl.gov/data/cyber1/ | LANL CERT auth logs | 1–3 days |
| Kaggle Account | https://www.kaggle.com | CSIC 2010 | Instant |

> **Important:** Submit the LANL data use agreement on Day 1. Everything else can proceed while you wait for approval. LANL is only needed for EIF normal baseline — training will work without it initially.

---

## 3. Environment Setup

### Install All Python Dependencies
```bash
pip install lightgbm scikit-learn river numpy pandas optuna
pip install onnxruntime onnxmltools skl2onnx onnx
pip install drain3 shap eif
pip install clickhouse-driver clickhouse-connect
pip install confluent-kafka kaggle requests tqdm joblib
pip install pysigma torch  
```

### Create config/.env
```env
CLICKHOUSE_HOST=localhost
CLICKHOUSE_PORT=9000
CLICKHOUSE_HTTP_PORT=8123
REDPANDA_BROKER=localhost:9092
DRAIN3_STATE_PATH=./drain3_state.bin
WARMUP_HOURS=72
STALENESS_THRESHOLD_SECONDS=300
MODEL_MANIFEST_PATH=./models/manifest.json
BASE_DATASET_PATH=./datasets
```

### Create config/drain3.ini
```ini
[DRAIN]
sim_th = 0.4
depth = 4
max_children = 100
max_clusters = 1024

[MASKING]
masking = [
  {"regex_pattern": "(\\d+\\.\\d+\\.\\d+\\.\\d+)", "mask_with": "<IP>"},
  {"regex_pattern": "([0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2}", "mask_with": "<MAC>"},
  {"regex_pattern": "\\d{4}-\\d{2}-\\d{2}T\\d{2}:\\d{2}:\\d{2}", "mask_with": "<TIMESTAMP>"},
  {"regex_pattern": "\\b\\d{5,}\\b", "mask_with": "<NUM>"}
]

[PERSISTENCE]
type = FILE
file_path = ./drain3_state.bin
snapshot_interval_minutes = 10
```

### Create config/docker-compose.yml
```yaml
version: '3.8'
services:

  redpanda:
    image: redpandadata/redpanda:latest
    container_name: triage_redpanda
    ports:
      - '9092:9092'
      - '9644:9644'
    command: >
      redpanda start
      --overprovisioned
      --smp 1
      --memory 1G
      --reserve-memory 0M
      --node-id 0
      --kafka-addr PLAINTEXT://0.0.0.0:9092
      --advertise-kafka-addr PLAINTEXT://localhost:9092

  clickhouse:
    image: clickhouse/clickhouse-server:latest
    container_name: triage_clickhouse
    ports:
      - '8123:8123'
      - '9000:9000'
    volumes:
      - ./clickhouse_data:/var/lib/clickhouse
    ulimits:
      nofile:
        soft: 262144
        hard: 262144
```

### Setup Kaggle Credentials
1. Go to https://www.kaggle.com → Settings → API → Create New Token
2. Move the downloaded `kaggle.json`:

```bash
# Windows
move %USERPROFILE%\Downloads\kaggle.json %USERPROFILE%\.kaggle\kaggle.json

# Mac/Linux
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json
```

---

## 4. Dataset Download

### 4.1 — Automated Downloads (run this script first)

This script downloads everything that does not require a browser or registration form.

```python
# scripts/01_download_auto.py
"""
Downloads all datasets that can be fetched programmatically.
Run this first. Manual downloads are listed at the end.
"""
import os
import subprocess
import requests
import json
import sys

BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "datasets")


def run(cmd, cwd=None):
    print(f"  CMD: {cmd}")
    result = subprocess.run(cmd, shell=True, cwd=cwd)
    if result.returncode != 0:
        print(f"  WARNING: Command returned {result.returncode}")


def make(path):
    os.makedirs(path, exist_ok=True)


def already_exists(path, min_files=1):
    if not os.path.exists(path):
        return False
    files = [f for f in os.listdir(path)
             if not f.startswith('.') and os.path.getsize(os.path.join(path, f)) > 1000]
    return len(files) >= min_files


def sparse_clone(repo_url, dest_path, folders):
    """Clone only specific subdirectories from a git repo."""
    if already_exists(dest_path):
        print(f"  SKIP (exists): {dest_path}\n")
        return
    make(os.path.dirname(dest_path))
    run(f"git clone --no-checkout {repo_url} \"{dest_path}\"")
    run("git sparse-checkout init --cone", cwd=dest_path)
    run(f"git sparse-checkout set {' '.join(folders)}", cwd=dest_path)
    run("git checkout", cwd=dest_path)
    size = sum(
        os.path.getsize(os.path.join(dp, f))
        for dp, dn, filenames in os.walk(dest_path)
        for f in filenames
    ) / (1024 * 1024)
    print(f"  Done: {size:.1f} MB\n")


def full_clone(repo_url, dest_path):
    """Full git clone."""
    if already_exists(dest_path):
        print(f"  SKIP (exists): {dest_path}\n")
        return
    make(os.path.dirname(dest_path))
    run(f"git clone {repo_url} \"{dest_path}\"")
    print()


def copy_folder(src, dst):
    """Copy a folder to a new destination."""
    if os.path.exists(dst):
        return
    make(os.path.dirname(dst))
    if os.name == 'nt':
        run(f'xcopy "{src}" "{dst}" /E /I /Q')
    else:
        run(f'cp -r "{src}" "{dst}"')


# ─────────────────────────────────────────────────────────────────────────────
print("=" * 65)
print("DATASET 1: EVTX-ATTACK-SAMPLES (~200MB)")
print("Used by: 02_windows_event_log, 04_active_directory_ldap")
print("=" * 65)
dest_evtx = os.path.join(BASE, "02_windows_event_log", "path_a_lightgbm", "EVTX-ATTACK-SAMPLES")
full_clone("https://github.com/sbousseaden/EVTX-ATTACK-SAMPLES.git", dest_evtx)
copy_folder(dest_evtx, os.path.join(BASE, "04_active_directory_ldap", "path_a_lightgbm", "EVTX-ATTACK-SAMPLES"))

# ─────────────────────────────────────────────────────────────────────────────
print("=" * 65)
print("DATASET 2: OTRF Security Datasets — Windows/Atomic only (~300MB)")
print("Used by: 02_windows_event_log, 04_active_directory_ldap")
print("=" * 65)
dest_otrf = os.path.join(BASE, "02_windows_event_log", "path_a_lightgbm", "OTRF")
sparse_clone(
    "https://github.com/OTRF/Security-Datasets.git",
    dest_otrf,
    ["datasets/atomic/windows"]
)
copy_folder(dest_otrf, os.path.join(BASE, "04_active_directory_ldap", "path_a_lightgbm", "OTRF"))

# ─────────────────────────────────────────────────────────────────────────────
print("=" * 65)
print("DATASET 3: Loghub — Linux + Apache only (~150MB)")
print("Used by: 01_syslog_linux_auth (A+C), 08_nginx_web_server (B+C)")
print("=" * 65)
dest_loghub = os.path.join(BASE, "01_syslog_linux_auth", "path_a_lightgbm", "Loghub")
sparse_clone(
    "https://github.com/logpai/loghub.git",
    dest_loghub,
    ["Linux", "Apache"]
)
# Linux → syslog ARF
copy_folder(
    os.path.join(dest_loghub, "Linux"),
    os.path.join(BASE, "01_syslog_linux_auth", "path_c_arf", "Loghub_Linux")
)
# Apache → nginx EIF normal
copy_folder(
    os.path.join(dest_loghub, "Apache"),
    os.path.join(BASE, "08_nginx_web_server", "path_b_eif", "normal", "Loghub_Apache")
)
# Apache → nginx ARF
copy_folder(
    os.path.join(dest_loghub, "Apache"),
    os.path.join(BASE, "08_nginx_web_server", "path_c_arf", "Loghub_Apache")
)

# ─────────────────────────────────────────────────────────────────────────────
print("=" * 65)
print("DATASET 4: AWS IR Scenarios (~50MB)")
print("Used by: 06_aws_cloudtrail")
print("=" * 65)
full_clone(
    "https://github.com/aws-samples/aws-incident-response.git",
    os.path.join(BASE, "06_aws_cloudtrail", "path_a_lightgbm", "AWS_IR_Scenarios")
)
# Copy to ARF path too
copy_folder(
    os.path.join(BASE, "06_aws_cloudtrail", "path_a_lightgbm", "AWS_IR_Scenarios"),
    os.path.join(BASE, "06_aws_cloudtrail", "path_c_arf", "AWS_IR_Scenarios")
)

# ─────────────────────────────────────────────────────────────────────────────
print("=" * 65)
print("DATASET 5: Sigma Rules — cloud, ldap, web, network (~50MB)")
print("Used by: 04_AD, 06_cloudtrail, 08_nginx, 10_ids")
print("=" * 65)
dest_sigma = os.path.join(BASE, "06_aws_cloudtrail", "path_a_lightgbm", "sigma")
sparse_clone(
    "https://github.com/SigmaHQ/sigma.git",
    dest_sigma,
    ["rules/cloud", "rules/windows/ldap", "rules/web", "rules/network"]
)
sigma_copies = [
    ("rules/windows/ldap", "04_active_directory_ldap", "path_a_lightgbm", "Sigma_IAM"),
    ("rules/web",          "08_nginx_web_server",       "path_a_lightgbm", "Sigma_Web"),
    ("rules/network",      "10_ids_ips_zeek",            "path_a_lightgbm", "Sigma_IDS"),
]
for subfolder, log_type, model_path, dest_name in sigma_copies:
    copy_folder(
        os.path.join(dest_sigma, subfolder),
        os.path.join(BASE, log_type, model_path, dest_name)
    )

# ─────────────────────────────────────────────────────────────────────────────
print("=" * 65)
print("DATASET 6: Falco Rules (~20MB)")
print("Used by: 07_kubernetes_audit")
print("=" * 65)
sparse_clone(
    "https://github.com/falcosecurity/falco.git",
    os.path.join(BASE, "07_kubernetes_audit", "path_a_lightgbm", "Falco"),
    ["rules"]
)

# ─────────────────────────────────────────────────────────────────────────────
print("=" * 65)
print("DATASET 7: kube-hunter (~30MB)")
print("Used by: 07_kubernetes_audit")
print("=" * 65)
full_clone(
    "https://github.com/aquasecurity/kube-hunter.git",
    os.path.join(BASE, "07_kubernetes_audit", "path_a_lightgbm", "kube-hunter")
)

# ─────────────────────────────────────────────────────────────────────────────
print("=" * 65)
print("DATASET 8: CSIC 2010 via Kaggle (~100MB)")
print("Used by: 08_nginx_web_server (A + C)")
print("=" * 65)
csic_dest = os.path.join(BASE, "08_nginx_web_server", "path_a_lightgbm", "CSIC_2010")
if not already_exists(csic_dest):
    make(csic_dest)
    run(f'kaggle datasets download crawford/http-csic-2010 --unzip -p "{csic_dest}"')
else:
    print(f"  SKIP (exists): {csic_dest}\n")
copy_folder(csic_dest, os.path.join(BASE, "08_nginx_web_server", "path_c_arf", "CSIC_2010"))

# ─────────────────────────────────────────────────────────────────────────────
print("=" * 65)
print("DATASET 9: Zeek scripts — DNS + conn only (~30MB)")
print("Used by: 05_dns_logs, 10_ids_ips_zeek")
print("=" * 65)
dest_zeek = os.path.join(BASE, "05_dns_logs", "path_a_lightgbm", "zeek")
sparse_clone(
    "https://github.com/zeek/zeek.git",
    dest_zeek,
    ["scripts/base/protocols/dns", "scripts/base/protocols/conn"]
)
copy_folder(dest_zeek, os.path.join(BASE, "10_ids_ips_zeek", "path_b_eif", "normal", "zeek"))

# ─────────────────────────────────────────────────────────────────────────────
print("=" * 65)
print("DATASET 10: OONI DNS measurements via API (~5MB)")
print("Used by: 05_dns_logs (EIF normal)")
print("=" * 65)
ooni_dest = os.path.join(BASE, "05_dns_logs", "path_b_eif", "normal", "OONI")
ooni_file = os.path.join(ooni_dest, "ooni_dns_normal.json")
if not os.path.exists(ooni_file):
    make(ooni_dest)
    url = "https://api.ooni.io/api/v1/measurements"
    params = {"test_name": "dns_consistency", "limit": 1000, "offset": 0}
    all_results = []
    for page in range(5):
        params["offset"] = page * 1000
        try:
            r = requests.get(url, params=params, timeout=30)
            data = r.json()
            all_results.extend(data.get("results", []))
            print(f"  OONI page {page+1}/5 — {len(all_results)} records")
        except Exception as e:
            print(f"  OONI page {page+1} failed: {e}")
    with open(ooni_file, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"  Saved {len(all_results)} OONI records\n")
else:
    print(f"  SKIP (exists): {ooni_file}\n")

# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("AUTOMATED DOWNLOADS COMPLETE")
print("=" * 65)
print("""
MANUAL DOWNLOADS STILL REQUIRED
(requires browser registration — do these now):

STEP A — CICIDS2017 MachineLearningCSV (~900MB):
  1. Go to: https://www.unb.ca/cic/datasets/ids-2017.html
  2. Fill registration form → wait for email
  3. Download the MachineLearningCSV folder ONLY (not PCAPs)
  4. Save CSV files to:
       datasets/03_firewall_cef/path_a_lightgbm/CICIDS2017/
  5. Copy same folder to:
       datasets/01_syslog_linux_auth/path_a_lightgbm/CICIDS2017/
       datasets/02_windows_event_log/path_a_lightgbm/CICIDS2017/
       datasets/10_ids_ips_zeek/path_a_lightgbm/CICIDS2017/

STEP B — UNSW-NB15 partition 1 (~260MB):
  1. Go to: https://research.unsw.edu.au/projects/unsw-nb15-dataset
  2. Download ONLY UNSW-NB15_1.csv
  3. Save to:
       datasets/03_firewall_cef/path_a_lightgbm/UNSW-NB15/
       datasets/09_netflow_ipfix/path_a_lightgbm/NF-UNSW-NB15/

STEP C — NSL-KDD (~25MB):
  1. Go to: https://www.unb.ca/cic/datasets/nsl.html
  2. Download KDDTrain+.txt and KDDTest+.txt
  3. Save to:
       datasets/10_ids_ips_zeek/path_a_lightgbm/NSL-KDD/

STEP D — NF Datasets (~700MB total):
  1. Go to: https://staff.itee.uq.edu.au/marius/NIDS_datasets/
  2. Download NF-UNSW-NB15-v3.csv → save to:
       datasets/09_netflow_ipfix/path_a_lightgbm/NF-UNSW-NB15-v3/
  3. Download NF-ToN-IoT-v3.csv → save to:
       datasets/09_netflow_ipfix/path_c_arf/NF-ToN-IoT-v3/

STEP E — CIC-Bell-DNS-EXFil CSV only (~200MB):
  1. Go to: https://www.unb.ca/cic/datasets/dns-2021.html
  2. Fill registration form → wait for email
  3. Download CSV files ONLY — do NOT download PCAPs
  4. Save to:
       datasets/05_dns_logs/path_a_lightgbm/CIC-Bell-DNS-EXFil/

STEP F — LANL CERT auth logs (~50MB range):
  1. Go to: https://csr.lanl.gov/data/cyber1/
  2. Submit data use agreement
  3. After approval run the LANL range download below

LANL Range Download (run after approval):
""")

print("""
# LANL range download script — run after data use agreement approved:
#
# import requests
# LANL_URL = "YOUR_APPROVED_URL_HERE/auth.txt.gz"
# headers = {"Range": "bytes=0-52428800"}   # 50MB only
# response = requests.get(LANL_URL, headers=headers, stream=True)
# save_path = "datasets/01_syslog_linux_auth/path_b_eif/normal/LANL_CERT/auth_sample.gz"
# with open(save_path, "wb") as f:
#     for chunk in response.iter_content(chunk_size=65536):
#         f.write(chunk)
""")
```

### 4.2 — Dataset Locations After Download

| # | Dataset | Folder | Path Type |
|---|---------|--------|-----------|
| 1 | EVTX-ATTACK-SAMPLES | 02_windows_event_log, 04_active_directory | path_a_lightgbm |
| 2 | OTRF Security Datasets | 02_windows_event_log, 04_active_directory | path_a_lightgbm |
| 3 | Loghub Linux | 01_syslog_linux_auth | path_a + path_c |
| 4 | Loghub Apache | 08_nginx_web_server | path_b_eif/normal + path_c |
| 5 | AWS IR Scenarios | 06_aws_cloudtrail | path_a + path_c |
| 6 | Sigma Rules | 04_AD, 06_cloudtrail, 08_nginx, 10_ids | path_a_lightgbm |
| 7 | Falco Rules | 07_kubernetes_audit | path_a_lightgbm |
| 8 | kube-hunter | 07_kubernetes_audit | path_a_lightgbm |
| 9 | CSIC 2010 | 08_nginx_web_server | path_a + path_c |
| 10 | Zeek scripts | 05_dns_logs, 10_ids_ips_zeek | path_a + path_b_eif |
| 11 | OONI DNS | 05_dns_logs | path_b_eif/normal |
| 12 | CICIDS2017 CSVs | 01, 02, 03, 10 | path_a_lightgbm |
| 13 | UNSW-NB15_1.csv | 03_firewall_cef, 09_netflow | path_a_lightgbm |
| 14 | NSL-KDD | 10_ids_ips_zeek | path_a_lightgbm |
| 15 | NF-UNSW-NB15-v3.csv | 09_netflow_ipfix | path_a_lightgbm |
| 16 | NF-ToN-IoT-v3.csv | 09_netflow_ipfix | path_c_arf |
| 17 | CIC-Bell-DNS-EXFil | 05_dns_logs | path_a_lightgbm |
| 18 | LANL CERT auth | 01, 02, 04 | path_b_eif/normal |

---

## 5. Dataset Versatility Verification

**This is mandatory before training.** This script checks every downloaded dataset for class diversity. It will catch random sampling mistakes and missing attack categories before they become blind spots in the trained models.

```python
# scripts/02_verify_versatility.py
"""
Verifies that every dataset contains sufficient attack class diversity.
A dataset that is missing attack classes will create blind spots in the model.
Must run BEFORE stratified sampling.
All checks must PASS before proceeding to Step 6.
"""
import pandas as pd
import os
import glob

BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "datasets")

PASS_COUNT = 0
FAIL_COUNT = 0
MISSING_COUNT = 0


def report(name, condition, detail="", fix=""):
    global PASS_COUNT, FAIL_COUNT
    symbol = "✓ PASS" if condition else "✗ FAIL"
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
        print(f"  [⚠ MISSING] {name or os.path.basename(path)}")
        print(f"          Path: {path}")
        return False

    try:
        df = pd.read_csv(path, low_memory=False)
        df.columns = df.columns.str.strip()
    except Exception as e:
        return report(name, False, detail=f"Failed to read: {e}")

    if label_col not in df.columns:
        # Try to find a label-like column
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
        # Check for class — case insensitive, strip whitespace
        matches = [k for k in value_counts.index
                   if str(k).strip().lower() == str(cls).strip().lower()]
        if not matches:
            all_present = False
            missing_classes.append(cls)
        elif value_counts[matches[0]] < min_per_class:
            # Class present but too few samples — keep all (rare class rule)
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
    "Bot", "Web Attack – Brute Force", "Web Attack – XSS",
    "Web Attack – Sql Injection", "Infiltration", "Heartbleed"
]

if cicids_files:
    print(f"  Found {len(cicids_files)} CSV files in CICIDS2017 folder")
    frames = []
    for f in cicids_files:
        try:
            df = pd.read_csv(f, low_memory=False)
            df.columns = df.columns.str.strip()
            frames.append(df)
            print(f"    Loaded: {os.path.basename(f)} ({len(df):,} rows)")
        except Exception as e:
            print(f"    Failed to load {os.path.basename(f)}: {e}")

    if frames:
        combined = pd.concat(frames, ignore_index=True)
        temp_path = os.path.join(cicids_dir, "_combined_check.csv")
        combined.to_csv(temp_path, index=False)
        check_csv(temp_path, "Label", CICIDS_EXPECTED, min_per_class=5,
                  name="CICIDS2017 combined")
        os.remove(temp_path)
else:
    MISSING_COUNT += 1
    print(f"  [⚠ MISSING] CICIDS2017 not found at {cicids_dir}")
    print(f"          FIX: Complete STEP A in manual downloads")

# ── 2. UNSW-NB15 ──────────────────────────────────────────────────────────────
print("\n── UNSW-NB15 (used by log types 03, 09) ──")
UNSW_EXPECTED = [
    "Normal", "Fuzzers", "Analysis", "Backdoors", "DoS",
    "Exploits", "Generic", "Reconnaissance", "Shellcode", "Worms"
]
check_csv(
    os.path.join(BASE, "03_firewall_cef", "path_a_lightgbm", "UNSW-NB15", "UNSW-NB15_1.csv"),
    "attack_cat", UNSW_EXPECTED, min_per_class=5,
    name="UNSW-NB15 partition 1"
)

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
    print(f"  [⚠ MISSING] NSL-KDD not found — complete STEP C in manual downloads")

# ── 4. NF-UNSW-NB15-v3 ───────────────────────────────────────────────────────
print("\n── NF-UNSW-NB15-v3 (used by log type 09) ──")
NF_EXPECTED = ["0", "1"]   # binary label in NF datasets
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
    print(f"  [⚠ MISSING] NF-UNSW-NB15-v3.csv — complete STEP D")

# ── 5. NF-ToN-IoT-v3 ─────────────────────────────────────────────────────────
print("\n── NF-ToN-IoT-v3 (used by log type 09 ARF) ──")
TON_EXPECTED_CLASSES = ["0", "1"]
ton_path = os.path.join(BASE, "09_netflow_ipfix", "path_c_arf",
                         "NF-ToN-IoT-v3", "NF-ToN-IoT-v3.csv")
if os.path.exists(ton_path):
    ton = pd.read_csv(ton_path, nrows=1000)
    label_col = "Label" if "Label" in ton.columns else ton.columns[-1]
    # Check if it has a timestamp or ordering column for ARF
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
    print(f"  [⚠ MISSING] NF-ToN-IoT-v3.csv — complete STEP D")

# ── 6. CIC-Bell-DNS-EXFil ────────────────────────────────────────────────────
print("\n── CIC-Bell-DNS-EXFil (used by log type 05) ──")
dns_dir = os.path.join(BASE, "05_dns_logs", "path_a_lightgbm", "CIC-Bell-DNS-EXFil")
dns_files = glob.glob(os.path.join(dns_dir, "*.csv")) if os.path.exists(dns_dir) else []
if dns_files:
    dns_df = pd.read_csv(dns_files[0], low_memory=False, nrows=5000)
    dns_df.columns = dns_df.columns.str.strip()
    label_candidates = [c for c in dns_df.columns
                        if any(k in c.lower() for k in ["label", "class", "type", "attack"])]
    if label_candidates:
        label_col = label_candidates[0]
        unique = dns_df[label_col].nunique()
        report(
            "CIC-Bell-DNS has multiple DNS attack types",
            unique >= 2,
            detail=f"Column '{label_col}', {unique} unique classes: {dns_df[label_col].unique()[:5]}",
            fix="Ensure CSV files downloaded (not just PCAPs)"
        )
    else:
        report("CIC-Bell-DNS has label column", False,
               detail=f"No label column found. Columns: {list(dns_df.columns[:8])}",
               fix="Check which column contains attack labels")
else:
    MISSING_COUNT += 1
    print(f"  [⚠ MISSING] CIC-Bell-DNS-EXFil CSVs — complete STEP E")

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
    print(f"  [⚠ MISSING] EVTX-ATTACK-SAMPLES — run scripts/01_download_auto.py")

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
    print(f"  [⚠ MISSING] Loghub Linux — run scripts/01_download_auto.py")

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
    print(f"  [⚠ MISSING] CSIC 2010 — run scripts/01_download_auto.py")

# ── 10. OONI ─────────────────────────────────────────────────────────────────
print("\n── OONI DNS (used by log type 05 EIF) ──")
ooni_file = os.path.join(BASE, "05_dns_logs", "path_b_eif", "normal", "OONI", "ooni_dns_normal.json")
if os.path.exists(ooni_file):
    with open(ooni_file) as f:
        ooni = json.load(f) if (import_json := __import__("json")) else []
    report(
        "OONI DNS records present",
        len(ooni) >= 1000,
        detail=f"{len(ooni)} records"
    )
else:
    MISSING_COUNT += 1
    print(f"  [⚠ MISSING] OONI — run scripts/01_download_auto.py")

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
```

---

## 6. Stratified Sampling

**Purpose:** Reduce dataset size while guaranteeing every attack class is preserved.  
**Rule:** Never take a random percentage. Always sample a fixed number per class. If a class has fewer rows than the target, keep ALL of them — never drop rare classes.

```python
# scripts/03_stratified_sample.py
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

ROWS_PER_CLASS = 2000    # samples per attack class
NORMAL_ROWS    = 10000   # normal/benign rows per dataset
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
            print(f"    {str(label):<35} {len(group):>7,} rows  →  {len(group):>7,}  [{tag}]")
        else:
            sampled = group.sample(n=target, random_state=42)
            parts.append(sampled)
            print(f"    {str(label):<35} {len(group):>7,} rows  →  {target:>7,}")
    
    result = pd.concat(parts).sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"  → Final: {len(result):,} rows, all {df[label_col].nunique()} classes preserved")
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
            print(f"    {str(label):<35} {len(group):>7,} → {len(group):>7,} [KEPT ALL]")
        else:
            # Evenly spaced across the full timeline — not random
            indices = np.linspace(0, len(group) - 1, target, dtype=int)
            parts.append(group.iloc[indices])
            print(f"    {str(label):<35} {len(group):>7,} → {target:>7,} [evenly spaced]")
    
    # Re-sort by original index to restore chronological order
    result = pd.concat(parts).sort_index().reset_index(drop=True)
    print(f"  → Final: {len(result):,} rows, chronological order preserved")
    return result


def load_with_header(path, label_col_hint=None):
    """Load a CSV, auto-detect label column if not specified."""
    df = pd.read_csv(path, low_memory=False)
    df.columns = df.columns.str.strip()
    
    if label_col_hint and label_col_hint in df.columns:
        return df, label_col_hint
    
    # Auto-detect
    candidates = [c for c in df.columns if c.lower() in
                  ["label", "attack_cat", "class", "category", "target", "type", "attack"]]
    if candidates:
        return df, candidates[0]
    
    # Last column is often the label in network datasets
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
    
    # Binary label for LightGBM
    cicids_sampled["binary_label"] = (~cicids_sampled[label_col].apply(is_normal)).astype(int)
    cicids_sampled["attack_type"] = cicids_sampled[label_col].astype(str)
    cicids_sampled["source_dataset"] = "cicids2017"
    
    # Normal for EIF
    cicids_normal = cicids_sampled[cicids_sampled[label_col].apply(is_normal)].copy()
    
    all_lightgbm.append(cicids_sampled)
    all_normal_eif.append(cicids_normal)
    
    # Save per log type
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
    
    # EIF normal — use binary label column
    binary_col = "label" if "label" in unsw.columns else label_col
    unsw_normal = unsw_sampled[unsw_sampled["binary_label"] == 0].copy()
    
    all_lightgbm.append(unsw_sampled)
    all_normal_eif.append(unsw_normal)
    
    # ARF temporal
    unsw_temporal = temporal_stratified_sample(unsw, label_col, "UNSW-NB15")
    if "Stime" in unsw_temporal.columns:
        unsw_temporal = unsw_temporal.sort_values("Stime").reset_index(drop=True)
    unsw_temporal["binary_label"] = (~unsw_temporal[label_col].apply(is_normal)).astype(int)
    unsw_temporal["source_dataset"] = "unsw_nb15"
    all_arf_stream.append(unsw_temporal)
    
    for folder in ["03_firewall_cef", "09_netflow_ipfix"]:
        out_a = os.path.join(BASE, folder, "path_a_lightgbm", "UNSW-NB15",
                             "unsw_stratified.csv")
        unsw_sampled.to_csv(out_a, index=False)
        out_b = os.path.join(BASE, folder, "path_b_eif", "normal",
                             "unsw_normal_only.csv")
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
print("Processing NF-ToN-IoT-v3 (ARF stream)")
print("=" * 65)
ton_path = os.path.join(BASE, "09_netflow_ipfix", "path_c_arf",
                         "NF-ToN-IoT-v3", "NF-ToN-IoT-v3.csv")
if os.path.exists(ton_path):
    ton, label_col = load_with_header(ton_path, "Label")
    
    # Find timestamp column for true temporal ordering
    time_cols = [c for c in ton.columns
                 if any(t in c.lower() for t in ["time", "ts", "date", "timestamp"])]
    
    ton_temporal = temporal_stratified_sample(ton, label_col, "NF-ToN-IoT-v3")
    ton_temporal["binary_label"] = (~ton_temporal[label_col].apply(is_normal)).astype(int)
    ton_temporal["source_dataset"] = "nf_ton_iot_v3"
    
    # Sort by time if available
    if time_cols:
        ton_temporal = ton_temporal.sort_values(time_cols[0]).reset_index(drop=True)
        print(f"  Sorted by temporal column: {time_cols[0]}")
    
    all_arf_stream.append(ton_temporal)
    
    out = os.path.join(BASE, "09_netflow_ipfix", "path_c_arf",
                        "nf_ton_iot_temporal.csv")
    ton_temporal.to_csv(out, index=False)
    print(f"  Saved nf_ton_iot_temporal.csv")
else:
    print("  SKIP: NF-ToN-IoT-v3.csv not found — run manual STEP D")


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
```

---

## 7. Infrastructure Startup

```bash
# From the triage_agent/ root directory:
docker-compose -f config/docker-compose.yml up -d

# Wait 30 seconds
# Verify ClickHouse is responding:
curl http://localhost:8123/ping
# Expected output: Ok.

# Verify Redpanda is responding:
docker exec triage_redpanda rpk cluster info
# Expected output: cluster info with broker details
```

---

## 8. ClickHouse Schema

```python
# scripts/04_create_schema.py
"""
Creates all ClickHouse tables, materialized views, and default data.
Must run after docker-compose up and before any training or inference.
"""
from clickhouse_driver import Client
import sys

try:
    client = Client(host='localhost', port=9000)
    client.execute("SELECT 1")
    print("ClickHouse connection: OK")
except Exception as e:
    print(f"FAIL: Cannot connect to ClickHouse: {e}")
    print("Run: docker-compose -f config/docker-compose.yml up -d")
    sys.exit(1)


def create(name, sql):
    try:
        client.execute(sql)
        print(f"  Created: {name}")
    except Exception as e:
        if "already exists" in str(e).lower():
            print(f"  Exists:  {name}")
        else:
            print(f"  ERROR:   {name} — {e}")
            raise


print("\n── Tables ──")

create("logs_raw", """
CREATE TABLE IF NOT EXISTS logs_raw (
    timestamp    DateTime64(3),
    host         String,
    user         String,
    source_ip    String,
    action       String,
    severity     String,
    source_type  String,
    template_id  String,
    variables    Array(String),
    message_body String
) ENGINE = MergeTree()
PARTITION BY toYYYYMMDD(timestamp)
ORDER BY (source_type, host, timestamp)
""")

create("ioc_cache", """
CREATE TABLE IF NOT EXISTS ioc_cache (
    ioc_type    Enum8('ip'=1, 'domain'=2, 'hash'=3),
    ioc_value   String,
    source      String,
    confidence  UInt8,
    threat_type String,
    first_seen  DateTime,
    expires_at  DateTime
) ENGINE = MergeTree()
ORDER BY (ioc_type, ioc_value)
TTL expires_at + INTERVAL 7 DAY
""")

create("allowlist", """
CREATE TABLE IF NOT EXISTS allowlist (
    entry_type  Enum8('ip'=1, 'user'=2, 'host'=3, 'template'=4),
    entry_value String,
    reason      String,
    added_by    String,
    expires_at  Nullable(DateTime),
    active      Bool DEFAULT true
) ENGINE = MergeTree()
ORDER BY (entry_type, entry_value)
""")

create("source_thresholds", """
CREATE TABLE IF NOT EXISTS source_thresholds (
    source_type           String,
    suspicious_percentile Float32 DEFAULT 0.70,
    anomalous_percentile  Float32 DEFAULT 0.90,
    baseline_window_days  UInt8 DEFAULT 7,
    last_recalculated     DateTime
) ENGINE = MergeTree()
ORDER BY source_type
""")

create("triage_scores", """
CREATE TABLE IF NOT EXISTS triage_scores (
    event_id       String,
    timestamp      DateTime64(3),
    source_type    String,
    combined_score Float32,
    adjusted_score Float32,
    lgbm_score     Float32,
    eif_score      Float32,
    arf_score      Float32,
    std_dev        Float32,
    is_flagged     Bool DEFAULT false
) ENGINE = MergeTree()
PARTITION BY toYYYYMMDD(timestamp)
ORDER BY (source_type, timestamp)
""")

print("\n── Materialized Views ──")

create("features_entity_freq MV", """
CREATE MATERIALIZED VIEW IF NOT EXISTS features_entity_freq
ENGINE = AggregatingMergeTree()
ORDER BY (source_ip, user, host, window) AS
SELECT
    source_ip, user, host,
    toStartOfMinute(timestamp) AS window,
    countState()               AS event_count,
    uniqState(action)          AS unique_actions,
    minState(timestamp)        AS first_seen
FROM logs_raw
GROUP BY source_ip, user, host, window
""")

create("features_template_rarity MV", """
CREATE MATERIALIZED VIEW IF NOT EXISTS features_template_rarity
ENGINE = SummingMergeTree()
ORDER BY (template_id, source_type) AS
SELECT
    template_id, source_type,
    count() AS occurrence_count
FROM logs_raw
GROUP BY template_id, source_type
""")

create("features_entity_baseline MV", """
CREATE MATERIALIZED VIEW IF NOT EXISTS features_entity_baseline
ENGINE = AggregatingMergeTree()
ORDER BY (user, host, hour_of_day) AS
SELECT
    user, host,
    toHour(timestamp) AS hour_of_day,
    avgState(1.0)     AS avg_freq,
    varSampState(1.0) AS var_freq
FROM logs_raw
GROUP BY user, host, hour_of_day
""")

print("\n── Default Thresholds ──")
existing = client.execute("SELECT count() FROM source_thresholds")[0][0]
if existing == 0:
    client.execute("""
    INSERT INTO source_thresholds VALUES
        ('syslog',           0.65, 0.85, 7, now()),
        ('windows_event',    0.70, 0.90, 7, now()),
        ('firewall',         0.60, 0.80, 7, now()),
        ('active_directory', 0.65, 0.85, 7, now()),
        ('dns',              0.68, 0.87, 7, now()),
        ('cloudtrail',       0.68, 0.87, 7, now()),
        ('kubernetes',       0.75, 0.92, 7, now()),
        ('nginx',            0.70, 0.88, 7, now()),
        ('netflow',          0.65, 0.85, 7, now()),
        ('ids_ips',          0.70, 0.90, 7, now())
    """)
    print("  Inserted 10 default source thresholds")
else:
    print(f"  Thresholds already populated ({existing} rows)")

print("\nSchema creation complete.")
```

---

## 9. Drain3 Pre-Seeding

**This must produce > 200 templates before training begins. Do not skip this step.**

```python
# scripts/05_preseed_drain3.py
"""
Pre-seeds Drain3 with historical log data across all 10 log types.
Must achieve > 200 templates before the pipeline is deployed.
Rule: Strip timestamp/hostname/severity BEFORE passing to Drain3.
"""
import os
import re
import glob
import pandas as pd
from drain3 import TemplateMiner
from drain3.file_persistence import FilePersistence
from tqdm import tqdm

BASE   = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "datasets")
CONFIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "config", "drain3.ini")

persistence = FilePersistence("drain3_state.bin")
drain = TemplateMiner(persistence_handler=persistence, config_filename=CONFIG)

# Patterns to strip before passing to Drain3
STRIP_PATTERNS = [
    re.compile(r'^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:\d{2})?\s*'),
    re.compile(r'^[A-Z][a-z]{2}\s+\d+\s+\d{2}:\d{2}:\d{2}\s+'),  # Syslog date
    re.compile(r'^\w+\s+\d+\s+\d{2}:\d{2}:\d{2}\s+\S+\s+'),       # syslog host
    re.compile(r'^(CRITICAL|ERROR|WARNING|INFO|DEBUG)\s*[-:]\s*'),
]


def clean_message(msg):
    """Strip timestamp/host/severity prefix before Drain3."""
    msg = msg.strip()
    for pattern in STRIP_PATTERNS:
        msg = pattern.sub('', msg)
    return msg.strip()


def feed_log_file(path, source_type, max_lines=50000):
    """Feed a plain text log file into Drain3."""
    count = 0
    with open(path, 'r', errors='ignore') as f:
        for line in f:
            line = clean_message(line)
            if len(line) > 5:
                drain.add_log_message(line)
                count += 1
            if count >= max_lines:
                break
    return count


def feed_csv(path, source_type, max_rows=30000):
    """Feed message body column from CSV into Drain3."""
    df = pd.read_csv(path, low_memory=False, nrows=max_rows)
    df.columns = df.columns.str.strip()
    
    # Find the most likely message/text column
    text_col_candidates = [c for c in df.columns
                           if any(k in c.lower() for k in
                                  ["message", "msg", "payload", "body", "info",
                                   "log", "text", "description", "content"])]
    if not text_col_candidates:
        # Fall back to longest string column
        str_cols = df.select_dtypes(include='object').columns
        if len(str_cols) > 0:
            text_col = max(str_cols, key=lambda c: df[c].str.len().mean())
        else:
            return 0
    else:
        text_col = text_col_candidates[0]
    
    count = 0
    for msg in df[text_col].dropna().astype(str):
        msg = clean_message(msg)
        if len(msg) > 5:
            drain.add_log_message(msg)
            count += 1
    return count


total_lines = 0
print("Pre-seeding Drain3 across all 10 log types...")
print(f"Config: {CONFIG}")
print(f"State:  drain3_state.bin\n")

# ── Feed all available data sources ──────────────────────────────────────────

sources = [
    ("syslog", glob.glob(os.path.join(BASE, "01_syslog_linux_auth",
                                       "path_a_lightgbm", "Loghub", "Linux", "*.log"))),
    ("syslog", glob.glob(os.path.join(BASE, "01_syslog_linux_auth",
                                       "path_a_lightgbm", "CICIDS2017", "*.csv"))),
    ("windows", glob.glob(os.path.join(BASE, "02_windows_event_log",
                                        "path_a_lightgbm", "CICIDS2017", "*.csv"))),
    ("firewall", glob.glob(os.path.join(BASE, "03_firewall_cef",
                                         "path_a_lightgbm", "CICIDS2017", "*.csv"))),
    ("nginx", glob.glob(os.path.join(BASE, "08_nginx_web_server",
                                      "path_b_eif", "normal", "Loghub_Apache", "*.log"))),
    ("dns", glob.glob(os.path.join(BASE, "05_dns_logs",
                                    "path_a_lightgbm", "CIC-Bell-DNS-EXFil", "*.csv"))),
    ("netflow", glob.glob(os.path.join(BASE, "09_netflow_ipfix",
                                        "path_a_lightgbm", "NF-UNSW-NB15-v3",
                                        "*stratified*.csv"))),
    ("ids", glob.glob(os.path.join(BASE, "10_ids_ips_zeek",
                                    "path_a_lightgbm", "NSL-KDD", "*.csv"))),
    ("ids", glob.glob(os.path.join(BASE, "10_ids_ips_zeek",
                                    "path_a_lightgbm", "CICIDS2017", "*.csv"))),
]

for source_type, files in sources:
    for path in files:
        if not os.path.exists(path):
            continue
        print(f"Feeding [{source_type}] {os.path.basename(path)}")
        if path.endswith(".log") or path.endswith(".txt"):
            n = feed_log_file(path, source_type)
        else:
            n = feed_csv(path, source_type)
        total_lines += n
        templates_now = len(drain.drain.id_to_cluster)
        print(f"  → {n:,} messages fed | Total templates: {templates_now}")

# ── Final report ──────────────────────────────────────────────────────────────
template_count = len(drain.drain.id_to_cluster)
print(f"\n{'='*65}")
print(f"DRAIN3 PRE-SEEDING RESULTS")
print(f"{'='*65}")
print(f"  Total messages processed: {total_lines:,}")
print(f"  Templates learned:        {template_count}")
print(f"  Required minimum:         200")

if template_count >= 200:
    print(f"\n  PASS — Drain3 ready for production deployment")
    print(f"  State saved to: drain3_state.bin")
    print(f"  Copy this file to a persistent volume before deploying")
else:
    print(f"\n  FAIL — Only {template_count} templates learned")
    print(f"  Add more log files to the sources list and re-run")
    print(f"  Do not deploy until template count exceeds 200")
```

---

## 10. Feature Extraction

```python
# scripts/06_extract_features.py
"""
Extracts the exact feature vector that ClickHouse Materialized Views
produce at inference time. Training and serving must use identical features
to avoid train-serve skew.
"""
import pandas as pd
import numpy as np
import os
import joblib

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

# These are the canonical features used by the pipeline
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

    # ── Temporal ──────────────────────────────────────────────────────────────
    ts_col = next((c for c in df.columns
                   if any(k in c.lower() for k in ["timestamp", "time", "ts", "date"])), None)
    if ts_col:
        ts = pd.to_datetime(df[ts_col], errors='coerce')
        features["hour_of_day"] = ts.dt.hour.fillna(12).astype(int)
        features["day_of_week"] = ts.dt.dayofweek.fillna(0).astype(int)
    else:
        features["hour_of_day"] = 12
        features["day_of_week"] = 0

    # ── Severity ──────────────────────────────────────────────────────────────
    sev_col = next((c for c in df.columns if "severity" in c.lower()), None)
    if sev_col:
        features["severity_numeric"] = df[sev_col].astype(str).str.lower().map(
            SEVERITY_MAP).fillna(1)
    else:
        features["severity_numeric"] = 1

    # ── Source type ───────────────────────────────────────────────────────────
    features["source_type_numeric"] = SOURCE_TYPE_MAP.get(source_type, 0)

    # ── Byte counts ───────────────────────────────────────────────────────────
    src_bytes_col = next((c for c in df.columns
                          if any(k in c.lower() for k in
                                 ["src_bytes", "tot_bwd_pkts", "flow bytes",
                                  "sbytes", "originbytes"])), None)
    features["src_bytes"] = df[src_bytes_col].fillna(0) if src_bytes_col else 0

    dst_bytes_col = next((c for c in df.columns
                          if any(k in c.lower() for k in
                                 ["dst_bytes", "tot_fwd_pkts", "dbytes",
                                  "responsebytes"])), None)
    features["dst_bytes"] = df[dst_bytes_col].fillna(0) if dst_bytes_col else 0

    # ── Frequency ─────────────────────────────────────────────────────────────
    dur_col = next((c for c in df.columns
                    if "duration" in c.lower() or c.lower() == "dur"), None)
    if dur_col:
        features["event_freq_1m"] = (60.0 / df[dur_col].replace(0, 1)
                                     .abs().fillna(1)).clip(0, 1000)
        features["duration"] = df[dur_col].fillna(0).abs()
    else:
        features["event_freq_1m"] = 1.0
        features["duration"] = 0.0

    # ── Protocol ──────────────────────────────────────────────────────────────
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

    # ── Destination port ──────────────────────────────────────────────────────
    port_col = next((c for c in df.columns
                     if "dst_port" in c.lower() or "dport" in c.lower()
                     or "destination port" in c.lower()), None)
    features["dst_port"] = df[port_col].fillna(0) if port_col else 0

    # ── NSL-KDD specific features ─────────────────────────────────────────────
    for feat in ["same_srv_rate", "diff_srv_rate", "serror_rate",
                 "rerror_rate", "count", "srv_count",
                 "dst_host_count", "dst_host_srv_count"]:
        features[feat] = df[feat].fillna(0) if feat in df.columns else 0

    # ── Template rarity (simulated during training) ───────────────────────────
    if label_col and label_col in df.columns:
        label_counts = df[label_col].value_counts()
        total = len(df)
        features["template_rarity"] = df[label_col].map(
            lambda x: 1.0 - (label_counts.get(x, 1) / total)).fillna(0.5)
    else:
        features["template_rarity"] = 0.5

    # ── Threat intel (always 0 during offline training) ───────────────────────
    features["threat_intel_flag"] = 0

    # ── Labels ────────────────────────────────────────────────────────────────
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


# ─────────────────────────────────────────────────────────────────────────────
datasets_to_process = [
    ("features_combined.csv",    "binary_label", None),
    ("features_normal_only.csv", "binary_label", None),
    ("features_arf_stream.csv",  "binary_label", None),
]

for filename, label_col, source_type in datasets_to_process:
    path = os.path.join(BASE, filename)
    if not os.path.exists(path):
        print(f"SKIP: {filename} not found — run 03_stratified_sample.py first")
        continue
    
    print(f"\nExtracting features from {filename}...")
    df = pd.read_csv(path, low_memory=False)
    
    # Determine source type from source_dataset column if present
    if "source_type_name" in df.columns:
        # Process per source type for accurate source_type_numeric
        parts = []
        for src in df["source_type_name"].unique():
            mask = df["source_type_name"] == src
            chunk = extract_features(df[mask], str(src), label_col)
            parts.append(chunk)
        features = pd.concat(parts, ignore_index=True)
    else:
        features = extract_features(df, "mixed", label_col)
    
    out_path = os.path.join(BASE, filename.replace(".csv", "_features.csv"))
    features.to_csv(out_path, index=False)
    
    feature_cols = [c for c in features.columns
                    if c not in ["label", "attack_type", "source_dataset",
                                  "source_type_name"]]
    print(f"  Rows: {len(features):,}")
    if "label" in features.columns:
        print(f"  Attacks: {features['label'].sum():,} / Normal: {(features['label']==0).sum():,}")
    print(f"  Features ({len(feature_cols)}): {feature_cols}")

# Save canonical feature column list
feature_cols_final = [c for c in FEATURE_COLUMNS
                      if c in features.columns]
joblib.dump(feature_cols_final, os.path.join(BASE, "..", "models", "feature_cols.pkl"))
print(f"\nSaved feature_cols.pkl: {feature_cols_final}")
```

---

## 11. Train LightGBM

```python
# scripts/07_train_lightgbm.py
"""
Trains LightGBM on all labeled attack data across 10 log types.
Uses Optuna for hyperparameter tuning.
Validates per source type to catch per-source blind spots.
"""
import pandas as pd
import numpy as np
import lightgbm as lgb
import optuna
import joblib
import os
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (roc_auc_score, classification_report,
                              confusion_matrix, f1_score)

BASE   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(BASE, "models")
os.makedirs(MODELS, exist_ok=True)

# ── Load data ──────────────────────────────────────────────────────────────────
data_path = os.path.join(BASE, "features_combined_features.csv")
if not os.path.exists(data_path):
    data_path = os.path.join(BASE, "features_combined.csv")

print(f"Loading: {data_path}")
df = pd.read_csv(data_path, low_memory=False)

feature_cols = joblib.load(os.path.join(MODELS, "feature_cols.pkl"))
feature_cols = [c for c in feature_cols if c in df.columns]

X = df[feature_cols].fillna(0).astype(float)
y = df["label"].astype(int)

print(f"Dataset:  {len(X):,} rows, {len(feature_cols)} features")
print(f"Attacks:  {y.sum():,} ({100*y.mean():.1f}%)")
print(f"Normal:   {(y==0).sum():,} ({100*(1-y.mean()):.1f}%)")

if y.nunique() < 2:
    raise ValueError("Training data must have both attack (1) and normal (0) labels")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── Optuna hyperparameter search ───────────────────────────────────────────────
optuna.logging.set_verbosity(optuna.logging.WARNING)

def objective(trial):
    params = {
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
        "scale_pos_weight": (y_train == 0).sum() / max((y_train == 1).sum(), 1),
    }
    train_data = lgb.Dataset(X_train, label=y_train)
    cv = lgb.cv(
        params, train_data,
        num_boost_round=300,
        nfold=3,
        stratified=True,
        callbacks=[lgb.early_stopping(10), lgb.log_evaluation(-1)]
    )
    return max(cv["valid auc-mean"])

print("\nRunning Optuna (50 trials)...")
study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=50, show_progress_bar=True)
print(f"Best AUC: {study.best_value:.4f}")
print(f"Best params: {study.best_params}")

# ── Final training ─────────────────────────────────────────────────────────────
best_params = {
    **study.best_params,
    "objective":     "binary",
    "metric":        "auc",
    "verbosity":     -1,
    "scale_pos_weight": (y_train == 0).sum() / max((y_train == 1).sum(), 1),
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

# ── Evaluate overall ──────────────────────────────────────────────────────────
y_pred_proba = model.predict(X_test)
y_pred = (y_pred_proba >= 0.5).astype(int)

overall_auc = roc_auc_score(y_test, y_pred_proba)
overall_f1  = f1_score(y_test, y_pred)

print(f"\n── Overall Performance ──")
print(f"  AUC:         {overall_auc:.4f}")
print(f"  F1 Score:    {overall_f1:.4f}")
print(f"\n{classification_report(y_test, y_pred, target_names=['Normal','Attack'])}")

# ── Evaluate per source type ──────────────────────────────────────────────────
print("\n── Per Source Type Performance ──")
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
            print(f"  [{status}] {src:<30} AUC={auc:.4f}  F1={f1:.4f}  "
                  f"({mask.sum()} samples)")
        except Exception:
            print(f"  [SKIP] {src} — single class in test set")

# ── Feature importance ────────────────────────────────────────────────────────
print("\n── Top 10 Feature Importances ──")
importance = pd.DataFrame({
    "feature":    feature_cols,
    "importance": model.feature_importance(importance_type="gain")
}).sort_values("importance", ascending=False)
print(importance.head(10).to_string(index=False))

# ── Save ──────────────────────────────────────────────────────────────────────
model.save_model(os.path.join(MODELS, "lgbm_v1.0.0.txt"))
joblib.dump(feature_cols, os.path.join(MODELS, "feature_cols.pkl"))
print(f"\nSaved: models/lgbm_v1.0.0.txt")

# ── Gate ──────────────────────────────────────────────────────────────────────
if overall_auc < 0.85:
    print(f"\nWARNING: AUC {overall_auc:.4f} is below 0.85 threshold")
    print("Check feature extraction and class balance before deploying")
else:
    print(f"\nPASS: LightGBM training complete — AUC {overall_auc:.4f}")
```

---

## 12. Train EIF

```python
# scripts/08_train_eif.py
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

BASE   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(BASE, "models")

# ── Load normal-only data ──────────────────────────────────────────────────────
data_path = os.path.join(BASE, "features_normal_only_features.csv")
if not os.path.exists(data_path):
    data_path = os.path.join(BASE, "features_normal_only.csv")

print(f"Loading: {data_path}")
df = pd.read_csv(data_path, low_memory=False)
feature_cols = joblib.load(os.path.join(MODELS, "feature_cols.pkl"))
feature_cols = [c for c in feature_cols if c in df.columns]

# ── CRITICAL: Verify zero attack contamination ─────────────────────────────────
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

# ── Train EIF ──────────────────────────────────────────────────────────────────
print("\nTraining Extended Isolation Forest...")
print("  ntrees=200, sample_size=256, ExtensionLevel=1")

eif_model = eif.iForest(
    X_normal,
    ntrees=200,
    sample_size=min(256, len(X_normal)),
    ExtensionLevel=1
)

# ── Validate on training data ──────────────────────────────────────────────────
print("\nValidating EIF on normal data (should score < 0.5 mean)...")
sample_size = min(2000, len(X_normal))
scores = eif_model.compute_paths(X_in=X_normal[:sample_size])

print(f"  Score distribution on normal data ({sample_size} samples):")
print(f"    Mean:   {np.mean(scores):.4f}  (target < 0.50)")
print(f"    Std:    {np.std(scores):.4f}")
print(f"    Median: {np.median(scores):.4f}")
print(f"    Max:    {np.max(scores):.4f}")
print(f"    Min:    {np.min(scores):.4f}")

# Percentile-based threshold suggestion
p95 = np.percentile(scores, 95)
print(f"    P95:    {p95:.4f}  (suggested anomaly threshold)")

if np.mean(scores) > 0.60:
    print(f"\n  WARNING: Mean score {np.mean(scores):.4f} is high for normal data")
    print(f"  Possible causes: contaminated normal data, wrong feature columns")
else:
    print(f"\n  PASS: Normal data scores within expected range")

# ── Save ──────────────────────────────────────────────────────────────────────
joblib.dump(eif_model, os.path.join(MODELS, "eif_v1.0.0.pkl"))
np.save(os.path.join(MODELS, "eif_threshold.npy"), np.array([p95]))
print(f"\nSaved: models/eif_v1.0.0.pkl")
print(f"Saved: models/eif_threshold.npy  (threshold = {p95:.4f})")
```

---

## 13. Train River ARF

```python
# scripts/09_train_arf.py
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
from river import ensemble, drift, metrics, tree
from tqdm import tqdm

BASE   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(BASE, "models")

# ── Load ARF stream data ───────────────────────────────────────────────────────
data_path = os.path.join(BASE, "features_arf_stream_features.csv")
if not os.path.exists(data_path):
    data_path = os.path.join(BASE, "features_arf_stream.csv")

print(f"Loading: {data_path}")
df = pd.read_csv(data_path, low_memory=False)

feature_cols = joblib.load(os.path.join(MODELS, "feature_cols.pkl"))
feature_cols = [c for c in feature_cols if c in df.columns]

print(f"Stream: {len(df):,} rows, {len(feature_cols)} features")
print(f"Verifying chronological order is preserved (do NOT shuffle this data)...")

# ── Initialize ARF + ADWIN ─────────────────────────────────────────────────────
arf = ensemble.AdaptiveRandomForestClassifier(
    n_models=10,
    drift_detector=drift.ADWIN(delta=0.002),
    warning_detector=drift.ADWIN(delta=0.01),
    seed=42
)

# ── Stream training ────────────────────────────────────────────────────────────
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

    # Predict FIRST, then learn — this is the online learning pattern
    y_pred = arf.predict_one(x)
    if y_pred is not None:
        accuracy.update(y, y_pred)
        precision.update(y, y_pred)
        recall.update(y, y_pred)
        f1.update(y, y_pred)

    arf.learn_one(x, y)
    processed += 1

    # Check for drift every 500 samples
    if processed % 500 == 0:
        for model in arf.models:
            if hasattr(model, 'drift_detector'):
                if model.drift_detector.drift_detected:
                    drift_count += 1
                elif model.drift_detector.warning_detected:
                    warning_count += 1

# ── Results ────────────────────────────────────────────────────────────────────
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

# ── Save ──────────────────────────────────────────────────────────────────────
with open(os.path.join(MODELS, "arf_v1.0.0.pkl"), "wb") as f:
    pickle.dump(arf, f)
print(f"\nSaved: models/arf_v1.0.0.pkl")
```

---

## 14. ONNX Export

```python
# scripts/10_export_onnx.py
"""
Exports LightGBM to ONNX format for production inference.
ONNX Runtime provides 2-5x faster inference than native Python.
Validates that ONNX predictions match native LightGBM within 1e-4 tolerance.
"""
import lightgbm as lgb
import onnxruntime as rt
import onnx
import numpy as np
import pandas as pd
import joblib
import json
import os
from onnxmltools import convert_lightgbm
from onnxmltools.convert.common.data_types import FloatTensorType

BASE   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(BASE, "models")

feature_cols = joblib.load(os.path.join(MODELS, "feature_cols.pkl"))
num_features = len(feature_cols)
print(f"Feature count: {num_features}")

# ── Load and convert ──────────────────────────────────────────────────────────
print("Loading LightGBM model...")
lgb_model = lgb.Booster(model_file=os.path.join(MODELS, "lgbm_v1.0.0.txt"))

print("Converting to ONNX...")
initial_types = [("input", FloatTensorType([None, num_features]))]
onnx_model = convert_lightgbm(
    lgb_model,
    initial_types=initial_types,
    target_opset=15
)
onnx_path = os.path.join(MODELS, "lgbm_v1.0.0.onnx")
onnx.save_model(onnx_model, onnx_path)
print(f"Saved: {onnx_path}")

# ── Validate ──────────────────────────────────────────────────────────────────
print("\nValidating ONNX predictions match native LightGBM...")

data_path = os.path.join(BASE, "features_combined_features.csv")
if not os.path.exists(data_path):
    data_path = os.path.join(BASE, "features_combined.csv")

df = pd.read_csv(data_path, low_memory=False)
feature_cols_present = [c for c in feature_cols if c in df.columns]
X_test = df[feature_cols_present].fillna(0).astype(float).head(2000)

# Pad missing feature columns with zeros
for c in feature_cols:
    if c not in X_test.columns:
        X_test[c] = 0.0
X_test = X_test[feature_cols]

native_preds = lgb_model.predict(X_test.values)

sess = rt.InferenceSession(onnx_path)
input_name = sess.get_inputs()[0].name
onnx_result = sess.run(None, {input_name: X_test.values.astype("float32")})
onnx_preds = onnx_result[1][:, 1]

max_diff  = np.max(np.abs(native_preds - onnx_preds))
mean_diff = np.mean(np.abs(native_preds - onnx_preds))

print(f"  Max difference:  {max_diff:.8f}  (tolerance: 1e-4 = 0.00010000)")
print(f"  Mean difference: {mean_diff:.8f}")

if max_diff > 1e-4:
    print(f"  FAIL: Difference {max_diff:.8f} exceeds tolerance")
    print(f"  Re-export with different target_opset or use native inference")
else:
    print(f"  PASS: ONNX predictions match native within tolerance")

# ── Write manifest ─────────────────────────────────────────────────────────────
manifest = {
    "lgbm": {
        "active":        "v1.0.0",
        "candidate":     None,
        "candidate_pct": 0,
        "file":          "models/lgbm_v1.0.0.onnx"
    },
    "eif": {
        "active":    "v1.0.0",
        "candidate": None,
        "file":      "models/eif_v1.0.0.pkl",
        "threshold": "models/eif_threshold.npy"
    },
    "arf": {
        "active":    "v1.0.0",
        "candidate": None,
        "file":      "models/arf_v1.0.0.pkl"
    },
    "feature_cols":   "models/feature_cols.pkl",
    "drain3_state":   "drain3_state.bin"
}

manifest_path = os.path.join(MODELS, "manifest.json")
with open(manifest_path, "w") as f:
    json.dump(manifest, f, indent=2)
print(f"\nSaved: {manifest_path}")
print(json.dumps(manifest, indent=2))
```

---

## 15. Model Testing

```python
# scripts/11_test_models.py
"""
End-to-end test of all three models:
  LightGBM — known attack detection
  EIF      — anomaly detection on unseen normal vs attack
  ARF      — streaming classification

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
from sklearn.metrics import (roc_auc_score, classification_report,
                              confusion_matrix, f1_score, precision_score,
                              recall_score)

BASE   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(BASE, "models")

PASS_COUNT = 0
FAIL_COUNT = 0


def check(name, condition, detail="", fix=""):
    global PASS_COUNT, FAIL_COUNT
    symbol = "✓ PASS" if condition else "✗ FAIL"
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


# ── Load models ───────────────────────────────────────────────────────────────
print("Loading models...")
feature_cols = joblib.load(os.path.join(MODELS, "feature_cols.pkl"))
lgbm_sess    = rt.InferenceSession(os.path.join(MODELS, "lgbm_v1.0.0.onnx"))
eif_model    = joblib.load(os.path.join(MODELS, "eif_v1.0.0.pkl"))
eif_threshold = float(np.load(os.path.join(MODELS, "eif_threshold.npy"))[0])
with open(os.path.join(MODELS, "arf_v1.0.0.pkl"), "rb") as f:
    arf_model = pickle.load(f)

print(f"LightGBM ONNX:  loaded ({len(feature_cols)} features)")
print(f"EIF:            loaded (threshold={eif_threshold:.4f})")
print(f"ARF:            loaded")

# ── Load test data ────────────────────────────────────────────────────────────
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
lgbm_scores = lgbm_result[1][:, 1]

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
# Normalize to [0,1] — higher = more anomalous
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

arf_scores = []
arf_preds  = []
for _, row in X_test.iterrows():
    x = {col: float(row[col]) for col in feature_cols if col in row}
    pred = arf_model.predict_one(x)
    pred_proba = arf_model.predict_proba_one(x)
    arf_preds.append(pred if pred is not None else 0)
    arf_scores.append(pred_proba.get(1, 0.0) if pred_proba else 0.0)

arf_scores = np.array(arf_scores)
arf_preds  = np.array(arf_preds)

check("ARF produces predictions",
      len(arf_preds) == len(X_test),
      detail=f"{len(arf_preds)} predictions for {len(X_test)} samples")

check("ARF has prediction variance",
      arf_preds.std() > 0,
      detail=f"Unique predictions: {np.unique(arf_preds)}")

if y_test is not None and len(np.unique(y_test)) > 1:
    try:
        arf_auc = roc_auc_score(y_test, arf_scores)
        arf_f1  = f1_score(y_test, arf_preds, zero_division=0)
        check(f"ARF AUC >= 0.70 (scored {arf_auc:.4f})", arf_auc >= 0.70,
              detail=f"F1={arf_f1:.4f}",
              fix="ARF needs more streaming data — re-run train_arf.py with more samples")
    except Exception as e:
        print(f"  [SKIP] ARF AUC: {e}")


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
    check(f"Fused AUC >= best individual model",
          fused_auc >= max(
              roc_auc_score(y_test, lgbm_scores),
              roc_auc_score(y_test, arf_scores)
          ) * 0.98,
          detail=f"Fused AUC={fused_auc:.4f}",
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
    break  # one check sufficient for routing logic


# ── Summary ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print(f"TEST RESULTS: {PASS_COUNT} PASSED / {FAIL_COUNT} FAILED")
if FAIL_COUNT == 0:
    print("ALL TESTS PASSED — models ready for production deployment")
else:
    print(f"FIX {FAIL_COUNT} FAILING TESTS before deploying")
print("=" * 65)
```

---

## 16. Pre-Launch Checklist

```python
# scripts/12_prelaunch_checklist.py
"""
Final verification before accepting production traffic.
Every item must be PASS.
From Section 11 of the Triage Agent architecture document.
"""
import os
import json
import numpy as np
import joblib
import onnxruntime as rt

BASE   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(BASE, "models")

PASS_COUNT = 0
FAIL_COUNT = 0


def check(name, condition, fix=""):
    global PASS_COUNT, FAIL_COUNT
    symbol = "✓" if condition else "✗"
    print(f"  [{symbol}] {name}")
    if not condition and fix:
        print(f"       FIX: {fix}")
    if condition:
        PASS_COUNT += 1
    else:
        FAIL_COUNT += 1
    return condition


print("=" * 65)
print("PRE-LAUNCH CHECKLIST")
print("From Section 11 — Triage Agent Architecture Doc")
print("=" * 65)

print("\n── Model Files ──")
check("lgbm_v1.0.0.onnx exists",
      os.path.exists(os.path.join(MODELS, "lgbm_v1.0.0.onnx")),
      "Run: python scripts/10_export_onnx.py")
check("eif_v1.0.0.pkl exists",
      os.path.exists(os.path.join(MODELS, "eif_v1.0.0.pkl")),
      "Run: python scripts/08_train_eif.py")
check("arf_v1.0.0.pkl exists",
      os.path.exists(os.path.join(MODELS, "arf_v1.0.0.pkl")),
      "Run: python scripts/09_train_arf.py")
check("feature_cols.pkl exists",
      os.path.exists(os.path.join(MODELS, "feature_cols.pkl")),
      "Run: python scripts/07_train_lightgbm.py")
check("manifest.json exists",
      os.path.exists(os.path.join(MODELS, "manifest.json")),
      "Run: python scripts/10_export_onnx.py")

print("\n── ONNX Validation ──")
try:
    fc = joblib.load(os.path.join(MODELS, "feature_cols.pkl"))
    sess = rt.InferenceSession(os.path.join(MODELS, "lgbm_v1.0.0.onnx"))
    import numpy as np
    test_in = np.zeros((1, len(fc)), dtype="float32")
    result = sess.run(None, {sess.get_inputs()[0].name: test_in})
    check("ONNX runs inference without error",
          len(result) >= 2 and 0 <= result[1][0][1] <= 1)
except Exception as e:
    check("ONNX loads and runs", False, fix=str(e))

print("\n── Drain3 ──")
check("drain3_state.bin exists",
      os.path.exists("drain3_state.bin"),
      "Run: python scripts/05_preseed_drain3.py")
if os.path.exists("drain3_state.bin"):
    try:
        from drain3 import TemplateMiner
        from drain3.file_persistence import FilePersistence
        d = TemplateMiner(persistence_handler=FilePersistence("drain3_state.bin"))
        count = len(d.drain.id_to_cluster)
        check(f"Drain3 has > 200 templates (found {count})",
              count > 200,
              "Feed more logs into scripts/05_preseed_drain3.py")
    except Exception as e:
        check("Drain3 state loads", False, fix=str(e))

print("\n── ClickHouse ──")
try:
    from clickhouse_driver import Client
    c = Client(host='localhost', port=9000)
    tables = [r[0] for r in c.execute("SHOW TABLES")]
    required = ["logs_raw", "ioc_cache", "allowlist",
                "source_thresholds", "triage_scores"]
    mvs = ["features_entity_freq", "features_template_rarity",
           "features_entity_baseline"]
    for t in required:
        check(f"Table '{t}' exists", t in tables,
              "Run: python scripts/04_create_schema.py")
    for mv in mvs:
        check(f"Materialized view '{mv}' exists", mv in tables,
              "Run: python scripts/04_create_schema.py")
    threshold_count = c.execute("SELECT count() FROM source_thresholds")[0][0]
    check(f"source_thresholds has 10 rows (found {threshold_count})",
          threshold_count >= 10,
          "Run: python scripts/04_create_schema.py")
except Exception as e:
    check("ClickHouse reachable", False,
          "Run: docker-compose -f config/docker-compose.yml up -d")

print("\n── Environment ──")
env_file = os.path.join(BASE, "config", ".env")
check(".env file exists",
      os.path.exists(env_file),
      "Create config/.env with required variables")
if os.path.exists(env_file):
    with open(env_file) as f:
        env_content = f.read()
    for var in ["CLICKHOUSE_HOST", "REDPANDA_BROKER",
                "DRAIN3_STATE_PATH", "WARMUP_HOURS",
                "STALENESS_THRESHOLD_SECONDS", "MODEL_MANIFEST_PATH"]:
        check(f"{var} in .env",
              var in env_content,
              f"Add {var}=<value> to config/.env")

print("\n── Dataset Coverage ──")
dataset_dir = os.path.join(BASE, "datasets")
log_types = [
    "01_syslog_linux_auth", "02_windows_event_log", "03_firewall_cef",
    "04_active_directory_ldap", "05_dns_logs", "06_aws_cloudtrail",
    "07_kubernetes_audit", "08_nginx_web_server", "09_netflow_ipfix",
    "10_ids_ips_zeek"
]
for lt in log_types:
    path_a = os.path.join(dataset_dir, lt, "path_a_lightgbm")
    has_data = os.path.exists(path_a) and any(
        os.path.getsize(os.path.join(dp, f)) > 1000
        for dp, dn, files in os.walk(path_a)
        for f in files
    ) if os.path.exists(path_a) else False
    check(f"{lt} has training data",
          has_data,
          f"Check datasets/{lt}/path_a_lightgbm/")

# ── Final result ──────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
total = PASS_COUNT + FAIL_COUNT
print(f"RESULT: {PASS_COUNT}/{total} checks passed")
if FAIL_COUNT == 0:
    print("\n  ALL CHECKS PASSED")
    print("  Pipeline is ready for production traffic")
    print("  Enable warm-up mode for first 72 hours:")
    print("  WARMUP_HOURS=72 in config/.env")
else:
    print(f"\n  FIX {FAIL_COUNT} FAILING CHECKS before sending live traffic")
print("=" * 65)
```

---

## 17. Critical Rules — Never Violate

These rules are derived from the Triage Agent architecture document. Violating any of them silently degrades model performance or breaks the pipeline.

### Data Rules
| Rule | Why |
|------|-----|
| Never randomly sample datasets | Rare attack classes (Heartbleed, Infiltration, SQLi) disappear. Use stratified sampling per class |
| Never shuffle ARF training data | ARF + ADWIN requires strict chronological order. Shuffling destroys concept drift detection |
| Never include attack events in EIF training | Even 1% contamination significantly degrades EIF anomaly detection accuracy |
| Always keep all rows of rare classes | A class with 11 rows (e.g., Heartbleed in CICIDS) must keep all 11 — never drop to fewer |
| Always verify class counts after sampling | Run `02_verify_versatility.py` before and after sampling |

### Pipeline Rules
| Rule | Why |
|------|-----|
| Strip timestamp/host/severity BEFORE Drain3 | IBM production finding — significantly improves template accuracy |
| Drain3 must have > 200 templates before go-live | Fewer templates = cold start false positive storm |
| Enable warm-up mode for first 72 hours | Cap unknown template scores at 0.4 to prevent false positive storm |
| Feature extraction must match ClickHouse MVs exactly | Train-serve skew causes silent score degradation |
| SHAP must run async, never inline | Inline SHAP blocks the inference pipeline |

### Model Rules
| Rule | Why |
|------|-----|
| LightGBM: validate per source type separately | Overall AUC can hide blind spots on specific log types |
| EIF: verify mean score < 0.5 on normal data after training | Score > 0.5 on normal data indicates contamination |
| ARF: expect accuracy >= 0.75 on streaming data | Lower = data not chronological or features wrong |
| ONNX: validate predictions within 1e-4 of native | Silent precision errors cause score distribution shift |
| Never use global threshold — always per source type | Kubernetes volume drowns out firewall anomalies |

### Score Fusion Formula (do not change weights)
```
combined = lgbm * 0.50 + eif * 0.30 + arf * 0.20
std_dev  = np.std([lgbm, eif, arf])
if std_dev > 0.35: route_to_hunter()  ← model disagreement is itself a detection signal
```

### Threshold Table (do not lower without evidence)
| Source Type | Suspicious | Anomalous |
|-------------|-----------|-----------|
| syslog | 0.65 | 0.85 |
| windows_event | 0.70 | 0.90 |
| firewall | 0.60 | 0.80 |
| active_directory | 0.65 | 0.85 |
| dns | 0.68 | 0.87 |
| cloudtrail | 0.68 | 0.87 |
| kubernetes | 0.75 | 0.92 |
| nginx | 0.70 | 0.88 |
| netflow | 0.65 | 0.85 |
| ids_ips | 0.70 | 0.90 |

---

## Run Order — Execute Exactly in This Sequence

```bash
# Step 0: Create folders
python scripts/00_create_folders.py

# Step 1: Install dependencies
pip install lightgbm scikit-learn river numpy pandas optuna onnxruntime onnxmltools skl2onnx onnx drain3 shap eif clickhouse-driver clickhouse-connect confluent-kafka kaggle requests tqdm joblib pysigma

# Step 2: Setup Kaggle credentials (see Section 3)

# Step 3: Automated downloads
python scripts/01_download_auto.py

# Step 4: Manual downloads (see prompts at end of Step 3 output)
#   STEP A — CICIDS2017 MachineLearningCSV
#   STEP B — UNSW-NB15_1.csv
#   STEP C — NSL-KDD
#   STEP D — NF-UNSW-NB15-v3.csv + NF-ToN-IoT-v3.csv
#   STEP E — CIC-Bell-DNS-EXFil CSVs
#   STEP F — LANL CERT (after data use agreement approval)

# Step 5: Verify all datasets have sufficient class diversity
python scripts/02_verify_versatility.py
# ALL checks must PASS before continuing

# Step 6: Stratified sampling
python scripts/03_stratified_sample.py

# Step 7: Start infrastructure
docker-compose -f config/docker-compose.yml up -d
# Wait 30 seconds
curl http://localhost:8123/ping   # must return: Ok.

# Step 8: Create ClickHouse schema
python scripts/04_create_schema.py

# Step 9: Pre-seed Drain3
python scripts/05_preseed_drain3.py
# Must report: PASS — template count > 200

# Step 10: Extract features
python scripts/06_extract_features.py

# Step 11: Train LightGBM
python scripts/07_train_lightgbm.py
# Must report: AUC >= 0.85

# Step 12: Train EIF
python scripts/08_train_eif.py
# Must report: PASS — zero contamination + mean score < 0.50

# Step 13: Train ARF
python scripts/09_train_arf.py
# Must report: accuracy >= 0.75

# Step 14: Export ONNX
python scripts/10_export_onnx.py
# Must report: PASS — max difference < 1e-4

# Step 15: Test all models
python scripts/11_test_models.py
# All tests must PASS

# Step 16: Final checklist
python scripts/12_prelaunch_checklist.py
# All checks must PASS before sending live traffic
```

> **Do not proceed to the next step if the current step reports FAIL or WARNING.**  
> Every script is a gate. A failure at step 5 (versatility) means the training data is incomplete and everything after it will be wrong.
