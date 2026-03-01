# Triage Agent — Complete Pipeline Documentation

> **Status:** Production-ready. All 34 pre-launch checks PASSED.
> **Last updated:** 2026-02-28

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Architecture](#2-architecture)
3. [Pipeline Scripts — Step by Step](#3-pipeline-scripts--step-by-step)
4. [Datasets](#4-datasets)
5. [Log Types & Which Model Uses Them](#5-log-types--which-model-uses-them)
6. [Models — Full Detail](#6-models--full-detail)
7. [Feature Vector](#7-feature-vector)
8. [Score Fusion Logic](#8-score-fusion-logic)
9. [Models Folder — File by File](#9-models-folder--file-by-file)
10. [Infrastructure (Docker)](#10-infrastructure-docker)
11. [Drain3 Log Template Miner](#11-drain3-log-template-miner)
12. [Testing Results](#12-testing-results)
13. [Per Source Type Thresholds](#13-per-source-type-thresholds)
14. [Known Limitations & Deferred Work](#14-known-limitations--deferred-work)
15. [How to Run the Full Pipeline](#15-how-to-run-the-full-pipeline)

---

## 1. Project Overview

Triage Agent is a **real-time cybersecurity event triage system** that classifies incoming log events as normal or attack using a three-model ensemble. The system is designed to ingest logs from 10 different source types (syslog, Windows Event, firewall, DNS, NetFlow, etc.) and produce a fused threat score for each event.

**Core design principles:**
- Every pipeline script is a **gate** — a FAIL or WARNING at any step halts progress.
- Train-serve skew is eliminated by using identical feature extraction at training time and inference time (via ClickHouse Materialized Views).
- The three models cover complementary threat detection approaches: supervised classification, unsupervised anomaly detection, and online stream learning.

---

## 2. Architecture

```
Raw Logs (10 source types)
        │
        ▼
  Redpanda (Kafka-compatible)   ← ingestion queue
        │
        ▼
  ClickHouse                    ← storage + Materialized Views compute features
        │
        ▼
  Feature Extraction (20 features)
        │
   ┌────┴────────────────────┐
   │                         │                         │
   ▼                         ▼                         ▼
LightGBM (ONNX)          EIF (pkl)               ARF (warm restart)
50% weight               30% weight              20% weight
Supervised               Unsupervised            Online/Streaming
GPU-accelerated          CPU (normal-only)       CPU (replay from ClickHouse)
   │                         │                         │
   └──────────┬──────────────┘                         │
              ▼                                         │
        Score Fusion  ◄─────────────────────────────────┘
    lgbm*0.5 + eif*0.3 + arf*0.2
              │
              ▼
     Threat Score [0.0 – 1.0]
     + std_dev (model disagreement)
              │
     ┌────────┴──────────┐
     │                   │
  < low_thresh        ≥ low_thresh
  DISCARD              MONITOR / ESCALATE
```

---

## 3. Pipeline Scripts — Step by Step

All scripts live in `triage_agent/scripts/`. Every script must exit cleanly before the next runs.

| Step | Script | Purpose | Gate Condition |
|------|--------|---------|----------------|
| 00 | `00_create_folders.py` | Creates the full `datasets/` directory tree for all 10 log types with `path_a_lightgbm`, `path_b_eif`, `path_c_arf` subdirs | Folder structure exists |
| 01a | `01_download_auto.py` | Auto-downloads datasets A–E via Kaggle API, git sparse-clone | All requested files present |
| 01b | `01b_download_lanl.py` | Downloads LANL CERT dataset (~7 GB) | **DEFERRED** — see §14 |
| 02 | `02_verify_versatility.py` | Verifies all 10 source types have both attack and normal samples; checks for expected attack classes (DoS, DDoS, Brute Force, PortScan, XSS, SQL Injection, etc.) | All checks PASS |
| 03 | `03_stratified_sample.py` | Stratified sampling per source type → `features_combined.csv`, `features_normal_only.csv`, `features_arf_stream.csv` | All three CSV files produced |
| 04 | `04_create_schema.py` | Creates ClickHouse tables (incl. `arf_replay_buffer`) and Materialized Views | All tables present |
| 05 | `05_preseed_drain3.py` | Feeds real log lines (syslog, Apache, Linux auth) through Drain3 to build `drain3_state.bin` with ≥200 templates | Template count > 200 |
| 06 | `06_extract_features.py` | Maps raw dataset columns to the canonical 20-feature vector; produces `*_features.csv` files | Feature files exist |
| 07 | `07_train_lightgbm.py` | Trains LightGBM with Optuna (50 trials) on GPU; saves `lgbm_v1.0.0.txt` | AUC ≥ 0.85 |
| 08 | `08_train_eif.py` | Trains Extended Isolation Forest on **normal-only** data; saves model + threshold | Zero attack contamination; mean normal score < 0.60 |
| 09 | `09_train_arf.py` | Streams `features_arf_stream_features.csv` through River ARF in chronological order; saves `arf_v1.0.0.pkl` (offline reference) | Accuracy ≥ 0.75 |
| 10 | `10_export_onnx.py` | Converts `lgbm_v1.0.0.txt` → `lgbm_v1.0.0.onnx` (opset 15, float32); validates max_diff ≤ 1e-3 | Max diff ≤ 1e-3 |
| 11 | `11_test_models.py` | End-to-end tests: LightGBM ONNX, EIF anomaly separation, ARF warm restart + predictions, fused score, model disagreement, threshold routing | All tests PASS |
| 12 | `12_prelaunch_checklist.py` | 41-point production readiness check (incl. ARF warm restart, buffer seeding, live feature signals) | 41/41 PASS |
| — | `bootstrap_arf_buffer.py` | Seeds `arf_replay_buffer` from CSV on cold start (row count < 1000) | Buffer ≥ 500 rows |
| — | `verify_live_features.py` | Validates `template_rarity` MV and `threat_intel_flag` IOC lookup are wired | Both PASS |

---

## 4. Datasets

### 4.1 Dataset Sources by Log Type

#### `01_syslog_linux_auth`
- **path_a (LightGBM):** CICIDS2017 (all 8 daily capture CSVs, ~800 MB total); `cicids2017_stratified.csv`
- **path_c (ARF):** Loghub Linux — `Linux_2k.log`, `Linux_2k.log_structured.csv`, `Linux_2k.log_templates.csv`

#### `02_windows_event_log`
- **path_a (LightGBM):** CICIDS2017 + EVTX-ATTACK-SAMPLES (500+ `.evtx` files converted to `evtx_data.csv`, 4.1 MB)

#### `03_firewall_cef`
- **path_a (LightGBM):** CICIDS2017 full captures + stratified sample
- **path_b (EIF):** UNSW-NB15 normal-only — `unsw_normal_only.csv` (2.6 MB)

#### `04_active_directory_ldap`
- **path_a (LightGBM):** EVTX-ATTACK-SAMPLES — `evtx_data.csv` (4.1 MB), converted from 470+ EVTX files

#### `05_dns_logs`
- **path_a (LightGBM):** CIC-Bell-DNS-EXFil — `CSV_benign.csv` (265.8 MB), `CSV_malware.csv` (2.7 MB), `CSV_phishing.csv` (2.8 MB), `CSV_spam.csv` (2.4 MB); CICIDS2017; NSL-KDD
- **path_b (EIF):** OONI DNS — `ooni_dns_normal.json` (0.6 MB), synthetic normal DNS traffic

#### `06_aws_cloudtrail`
- **path_a (LightGBM):** Sigma rules repository (160+ YAML detection rules for CloudTrail events)

#### `07_kubernetes_audit`
- **path_a (LightGBM):** Falco repository (97+ rule files + CHANGELOG covering known K8s attack patterns)

#### `08_nginx_web_server`
- **path_a (LightGBM):** CSIC 2010 Web Application Attacks — `csic_database.csv` (28.2 MB); Sigma web proxy rules
- **path_b (EIF):** Loghub Apache — `Apache_2k.log` (0.2 MB), `Apache_2k.log_structured.csv` (0.2 MB)
- **path_c (ARF):** CSIC 2010 + Loghub Apache

#### `09_netflow_ipfix`
- **path_a (LightGBM):** NF-UNSW-NB15 — `UNSW-NB15_1.csv` (161.2 MB); NF-UNSW-NB15-v3 — `NF-UNSW-NB15-v3.csv` (550.6 MB), `nf_unsw_stratified.csv` (3.0 MB)
- **path_b (EIF):** `nf_unsw_normal_only.csv` (2.5 MB), `unsw_normal_only.csv` (2.6 MB)
- **path_c (ARF):** NF-ToN-IoT-v3 — `NF-ToN-IoT-v3.csv` (5,057 MB / ~5 GB), `nf_ton_iot_temporal.csv` (2.2 MB)

#### `10_ids_ips_zeek`
- **path_a (LightGBM):** CICIDS2017 full + stratified (30+ CSV files); UNSW-NB15; NSL-KDD
- **path_b (EIF):** Zeek repository (25+ source files for normal traffic profiles)

### 4.2 Dataset Summary

| Dataset | Size | Attack Types Covered | Used For |
|---------|------|---------------------|----------|
| CICIDS2017 | ~800 MB (stratified 10.8 MB) | DoS, DDoS, PortScan, Brute Force, Web Attacks, Heartbleed, Infiltration, Botnet | LightGBM (all 10 log types) |
| UNSW-NB15 / NF-UNSW-NB15-v3 | 161–550 MB (stratified 3 MB) | Fuzzers, Analysis, Backdoors, DoS, Exploits, Generic, Recon, Shellcode, Worms | LightGBM + EIF (netflow, firewall) |
| NF-ToN-IoT-v3 | 5 GB | IoT attacks, Normal network flow | ARF (netflow, chronological stream) |
| CIC-Bell-DNS-EXFil | 273 MB | DNS exfiltration, malware C2, phishing, spam | LightGBM (dns) |
| CSIC 2010 | 28.2 MB | SQL injection, XSS, CSRF, command injection | LightGBM + ARF (nginx) |
| NSL-KDD | ~75 MB | DoS, Probe, R2L, U2R | LightGBM (dns, ids_ips) |
| EVTX-ATTACK-SAMPLES | 4.1 MB (converted) | Windows event-based attacks (470+ samples) | LightGBM (windows, AD) |
| Loghub Linux | 0.2 MB | Normal Linux syslog (2,000 lines) | ARF (syslog) |
| Loghub Apache | 0.2 MB | Normal Apache access/error (2,000 lines) | EIF + ARF (nginx) |
| OONI DNS | 0.6 MB | Normal DNS measurements | EIF (dns) |
| Sigma Rules | ~160 YAML | CloudTrail / web proxy detections | LightGBM (cloudtrail, nginx) |
| Falco Rules | ~97 files | Kubernetes audit attack patterns | LightGBM (kubernetes) |
| **LANL CERT** | **7 GB** | **User behaviour, insider threat** | **DEFERRED** |

### 4.3 Master Feature Files (produced by step 06)

| File | Rows | Attacks | Normal | Used By |
|------|------|---------|--------|---------|
| `features_combined_features.csv` | 87,033 | 47,033 (54%) | 40,000 (46%) | LightGBM training |
| `features_normal_only_features.csv` | 30,000 | 0 | 30,000 | EIF training (zero contamination) |
| `features_arf_stream_features.csv` | 31,574 | 12,233 (39%) | 19,341 (61%) | ARF streaming training |

---

## 5. Log Types & Which Model Uses Them

Each of the 10 log source types maps to one or more of the three model training paths.

| # | Log Type | LightGBM (path_a) | EIF (path_b) | ARF (path_c) |
|---|----------|:-----------------:|:------------:|:------------:|
| 01 | Syslog / Linux Auth | ✅ CICIDS2017 | — | ✅ Loghub Linux |
| 02 | Windows Event Log | ✅ CICIDS2017 + EVTX | — | — |
| 03 | Firewall / CEF | ✅ CICIDS2017 | ✅ UNSW-NB15 normal | — |
| 04 | Active Directory / LDAP | ✅ EVTX-ATTACK-SAMPLES | — | — |
| 05 | DNS Logs | ✅ CIC-Bell-DNS-EXFil + NSL-KDD | ✅ OONI DNS | — |
| 06 | AWS CloudTrail | ✅ Sigma rules | — | — |
| 07 | Kubernetes Audit | ✅ Falco rules | — | — |
| 08 | Nginx / Web Server | ✅ CSIC 2010 + Sigma | ✅ Loghub Apache | ✅ CSIC 2010 + Apache |
| 09 | NetFlow / IPFIX | ✅ NF-UNSW-NB15-v3 | ✅ NF-UNSW normal | ✅ NF-ToN-IoT-v3 |
| 10 | IDS/IPS / Zeek | ✅ CICIDS2017 + UNSW | ✅ Zeek normal | — |

**Why EIF path_b has fewer sources:** EIF is trained exclusively on **normal (benign) traffic** — it learns what healthy traffic looks like and flags deviations as anomalies. For log types that lack a clean normal-only dataset (e.g., Windows Event, K8s Audit), EIF training is intentionally omitted to avoid contaminating the normal baseline with attack samples.

**Why ARF path_c has fewer sources:** ARF requires data in **strict chronological order** to detect concept drift. Only datasets with reliable temporal ordering (syslog, web access logs, NetFlow with timestamps) are suitable. Tabular datasets without temporal structure (e.g., EVTX exports) are excluded.

---

## 6. Models — Full Detail

### 6.1 LightGBM — Supervised Classifier

| Property | Value |
|----------|-------|
| Version | v1.0.0 |
| Algorithm | Gradient Boosted Decision Trees (GBDT) |
| Objective | Binary classification (normal=0, attack=1) |
| Number of trees | 100 |
| Number of features | 20 |
| Hardware | **GPU** (NVIDIA, via `device_type: gpu`; falls back to CPU) |
| Hyperparameter tuning | Optuna, 50 trials, 3-fold stratified CV |
| Training data | `features_combined_features.csv` — 87,033 rows (47,033 attacks + 40,000 normal) |
| Train/test split | 80/20 stratified |
| Class imbalance handling | `scale_pos_weight` = ratio of normal to attack samples |
| Early stopping | 30 rounds |
| Max boosting rounds | 1,000 |
| Serialization | Native `.txt` (training) + ONNX `.onnx` (inference) |
| Fusion weight | **50%** |

**Optuna search space:**

| Hyperparameter | Range |
|----------------|-------|
| `num_leaves` | 20 – 200 |
| `learning_rate` | 0.005 – 0.3 (log scale) |
| `feature_fraction` | 0.5 – 1.0 |
| `bagging_fraction` | 0.5 – 1.0 |
| `bagging_freq` | 1 – 10 |
| `min_child_samples` | 5 – 100 |
| `reg_alpha` | 1e-8 – 10.0 (log scale) |
| `reg_lambda` | 1e-8 – 10.0 (log scale) |

**Top 10 feature importances (by gain):**

| Rank | Feature | Gain |
|------|---------|------|
| 1 | `dst_port` | 71,318 |
| 2 | `dst_bytes` | 41,709 |
| 3 | `duration` | 35,388 |
| 4 | `dst_host_srv_count` | 30,609 |
| 5 | `count` | 25,977 |
| 6 | `protocol` | 21,275 |
| 7 | `src_bytes` | 14,988 |
| 8 | `dst_host_count` | 13,795 |
| 9 | `event_freq_1m` | 10,182 |
| 10 | `srv_count` | 10,112 |

**ONNX Export:**
- Opset: 15
- Input: `input` — shape `[None, 20]`, type `tensor(float)` (float32)
- Output 1: `label` — shape `[1]`, type `tensor(int64)`
- Output 2: `probabilities` — type `seq(map(int64, tensor(float)))` — list of dicts `[{0: p_normal, 1: p_attack}]`
- File size: 1,322.9 KB (ONNX) | 1,839.6 KB (native `.txt`)
- Max difference vs native LightGBM: ≤ 1e-3 (float32 vs float64 precision artifact)

---

### 6.2 Extended Isolation Forest (EIF) — Unsupervised Anomaly Detector

| Property | Value |
|----------|-------|
| Version | v1.0.0 |
| Library | `eif` (Extended Isolation Forest) |
| Class | `eif.iForest` |
| Number of trees | 200 |
| Extension level | 1 (oblique hyperplane cuts — key difference from standard iForest) |
| Hardware | **CPU** |
| Training data | `features_normal_only_features.csv` — **30,000 normal-only rows** |
| Attack contamination | **ZERO** — enforced by code (raises ValueError if any attack label found) |
| Anomaly threshold | P95 of normal training scores = **0.4277** (saved in `eif_threshold.npy`) |
| Score interpretation | Higher path length → more anomalous. Normalized to [0,1]. |
| Fusion weight | **30%** |
| File size | 87.4 MB |

**Why EIF instead of standard Isolation Forest:**
Standard iForest uses axis-aligned splits, creating rectangular regions that poorly isolate anomalies in high-dimensional or correlated feature spaces. EIF uses hyperplane cuts with random orientation (controlled by `ExtensionLevel`), which is significantly more effective for security data where attack features are often oblique combinations of network metrics.

**Critical training constraint:** Even 1% attack sample contamination in the training data significantly degrades EIF detection performance, because the model learns that "attack-like" patterns are normal. The training script enforces zero contamination and will raise a hard error if any labeled attack row is found.

---

### 6.3 River ARF + ADWIN — Online Stream Classifier

| Property | Value |
|----------|-------|
| Version | v1.0.0 |
| Library | `river` (v0.23.0+) |
| Class | `river.forest.ARFClassifier` |
| Number of base trees | 10 |
| Drift detector | `river.drift.ADWIN(delta=0.002)` |
| Warning detector | `river.drift.ADWIN(delta=0.01)` |
| Random seed | 42 |
| Hardware | **CPU** |
| Training data | `features_arf_stream_features.csv` — **31,574 rows in strict chronological order** |
| Training samples | 31,574 |
| Training accuracy | 0.92 (measured during live streaming) |
| Training F1 | 0.90 |
| Data ordering | **CRITICAL: must be chronological. Shuffling destroys ADWIN drift signals.** |
| Serialization | **Warm Restart from ClickHouse** (pickle kept as offline reference only) |
| Warm restart script | `scripts/arf_warm_restart.py` |
| Replay table | `arf_replay_buffer` (ClickHouse, 30-day TTL) |
| Replay default | Last 24 hours, up to 50,000 events |
| Cold-start fallback | `features_arf_stream_features.csv` (offline training CSV) |
| Fusion weight | **20%** |
| File size | 335.9 KB (pickle, reference only) |

**What ARF + ADWIN detects:**
ARF (Adaptive Random Forest) is an online learner — it updates its model with every new event. ADWIN (Adaptive Windowing) monitors the error rate of each base tree and triggers a tree replacement when concept drift is detected (e.g., attackers changing their patterns). This makes ARF uniquely suited to detecting slowly evolving attack campaigns that a static model like LightGBM would miss after deployment.

**Warm Restart (resolves River pickle serialization bug):**
After `pickle.load`, River ARF models return constant probabilities (`predict_proba_one` returns the same value for all inputs). This is a known upstream River library bug. Instead of trusting pickle serialization, the system now uses a **warm restart** approach on every startup:

1. A **fresh** ARF model is created with identical hyper-parameters (10 trees, ADWIN δ=0.002/0.01, seed=42).
2. The last N events are queried from the `arf_replay_buffer` table in ClickHouse (default: last 24 hours, up to 50,000 rows), ordered chronologically.
3. Each event is streamed through `learn_one()` to rebuild the Hoeffding trees and ADWIN drift detectors.
4. The resulting model has fully functional `predict_proba_one()` — no constant-probability bug.

If ClickHouse is unreachable or the replay buffer is empty (first deploy), the module falls back to streaming the offline CSV training file so the system is never without a working ARF model.

Configuration (in `config/.env`):
```
ARF_REPLAY_HOURS=24        # Hours of history to replay
ARF_REPLAY_MAX_ROWS=50000  # Max events to replay
ARF_WARM_RESTART=true      # Enable warm restart (default)
```

---

## 7. Feature Vector

All three models use the **same 20 canonical features**. These are computed identically during training (by `06_extract_features.py`) and at inference time (by ClickHouse Materialized Views).

| # | Feature | Type | Description | Source Columns Mapped |
|---|---------|------|-------------|----------------------|
| 1 | `hour_of_day` | int [0–23] | Hour extracted from event timestamp | `timestamp`, `time`, `ts`, `date` |
| 2 | `day_of_week` | int [0–6] | Day of week (0=Monday) | Same as above |
| 3 | `severity_numeric` | int [0–4] | Encoded severity level | `severity` (low=1, medium=2, high=3, critical=4) |
| 4 | `source_type_numeric` | int [1–10] | Encoded source type | Injected per dataset (syslog=1 … ids_ips=10) |
| 5 | `src_bytes` | float | Bytes from source to destination | `src_bytes`, `tot_bwd_pkts`, `sbytes`, `originbytes` |
| 6 | `dst_bytes` | float | Bytes from destination to source | `dst_bytes`, `tot_fwd_pkts`, `dbytes`, `responsebytes` |
| 7 | `event_freq_1m` | float | Events per minute (60 / duration) | Derived from `duration` |
| 8 | `protocol` | int | IP protocol number | `proto`, `protocol` (tcp=6, udp=17, icmp=1) |
| 9 | `dst_port` | float | Destination port number | `dst_port`, `dport`, `destination port` |
| 10 | `template_rarity` | float | Drain3 log template rarity score | **Fixed at 0.5** at training time (computed live by ClickHouse MV at inference) |
| 11 | `threat_intel_flag` | int [0/1] | IOC match against threat intel cache | **Fixed at 0** at training time (computed live at inference) |
| 12 | `duration` | float | Connection/session duration (seconds) | `duration`, `dur` |
| 13 | `same_srv_rate` | float | % connections to same service | `same_srv_rate` (from KDD-derived datasets) |
| 14 | `diff_srv_rate` | float | % connections to different service | `diff_srv_rate` |
| 15 | `serror_rate` | float | % connections with SYN errors | `serror_rate` |
| 16 | `rerror_rate` | float | % connections with REJ errors | `rerror_rate` |
| 17 | `count` | float | # connections to same host (last 2s) | `count` |
| 18 | `srv_count` | float | # connections to same service (last 2s) | `srv_count` |
| 19 | `dst_host_count` | float | # connections with same dest host | `dst_host_count` |
| 20 | `dst_host_srv_count` | float | # connections with same dest host+svc | `dst_host_srv_count` |

**Important notes:**
- `template_rarity` is set to a **constant 0.5** during training to prevent data leakage. At inference time, it is computed from the live Drain3 template frequency. This was a critical bug fix — the original implementation computed it from `label_counts`, directly encoding the label into the feature.
- `threat_intel_flag` is set to **0** during training. At inference time, it is looked up against the `ioc_cache` ClickHouse table.
- Features not present in a given dataset (e.g., `same_srv_rate` in DNS logs) are filled with **0**.

---

## 8. Score Fusion Logic

```python
def fuse_scores(lgbm_score, eif_score, arf_score):
    combined = lgbm_score * 0.50 + eif_score * 0.30 + arf_score * 0.20
    std_dev   = np.std([lgbm_score, eif_score, arf_score])
    return {
        "combined_score": combined,        # Primary threat score [0.0–1.0]
        "std_dev":        std_dev,         # Model disagreement signal
        "agreement":      1.0 - std_dev,   # Confidence
        "ci_lower":       max(0, combined - std_dev),
        "ci_upper":       min(1, combined + std_dev),
        "model_scores":   {"lgbm": lgbm_score, "eif": eif_score, "arf": arf_score}
    }
```

**Why these weights:**
- LightGBM gets 50% because it is trained on the most comprehensive labeled dataset (87K rows, all 10 source types) and is the highest-accuracy model.
- EIF gets 30% because it can detect zero-day attacks (unseen attack types) that LightGBM has never been trained on.
- ARF gets 20% because it adapts to concept drift over time, but its post-serialization accuracy is lower, justifying the minority weight.

**Model disagreement (std_dev):** When the three models strongly disagree (std_dev > 0.35), this is itself a detection signal — it often indicates a novel or evasive attack that one model catches and others miss. The std_dev is surfaced to the analyst alongside the fused score.

---

## 9. Models Folder — File by File

Location: `triage_agent/models/`

### `lgbm_v1.0.0.txt` — 1,839.6 KB
LightGBM native text format model. Contains all 100 trees in LightGBM's internal serialization format. Used during development and for regenerating the ONNX export. **Not used at inference time** (ONNX is used instead).

### `lgbm_v1.0.0.onnx` — 1,322.9 KB
ONNX export of the LightGBM model. This is the **production inference artifact**. Loaded by `onnxruntime` for fast, platform-independent inference.
- Opset 15
- Input shape: `[batch_size, 20]` (float32)
- Output: label (int64) + probabilities (seq of dicts, key=class, value=probability)

### `eif_v1.0.0.pkl` — 87.4 MB
Serialized Extended Isolation Forest model (`joblib` pickle). Large because it stores all 200 isolation trees, each containing the full set of hyperplane cuts across the 30,000 training samples. Loaded at inference time to call `compute_paths(X_in)`.

### `eif_threshold.npy` — 136 bytes
Single-element NumPy array storing the P95 anomaly threshold: **0.4277**. At inference time, raw EIF path scores above this value are considered anomalous (before normalization and fusion).

### `arf_v1.0.0.pkl` — 335.9 KB
Serialized River `ARFClassifier` (10 adaptive Hoeffding trees + ADWIN detectors). **Kept as an offline reference only — NOT loaded for production inference.** Due to a River pickle serialization bug, `predict_proba_one` returns constant values after `pickle.load`. Production inference uses the **warm restart** approach instead (see §6.3).

### `feature_cols.pkl` — 314 bytes
`joblib`-serialized Python list of the 20 feature column names **in the exact order** expected by the models. This is the authoritative source of truth for feature ordering. Any code that constructs an input vector must load this file and align columns to it.

```python
['hour_of_day', 'day_of_week', 'severity_numeric', 'source_type_numeric',
 'src_bytes', 'dst_bytes', 'event_freq_1m', 'protocol', 'dst_port',
 'template_rarity', 'threat_intel_flag', 'duration', 'same_srv_rate',
 'diff_srv_rate', 'serror_rate', 'rerror_rate', 'count', 'srv_count',
 'dst_host_count', 'dst_host_srv_count']
```

### `manifest.json` — 474 bytes
Describes the active and candidate model versions for each model type. Supports A/B testing via `candidate_pct` (percentage of traffic routed to candidate model).

```json
{
  "lgbm":  {"active": "v1.0.0", "candidate": null, "candidate_pct": 0,
             "file": "models/lgbm_v1.0.0.onnx"},
  "eif":   {"active": "v1.0.0", "candidate": null,
             "file": "models/eif_v1.0.0.pkl", "threshold": "models/eif_threshold.npy"},
  "arf":   {"active": "v1.0.0", "candidate": null, "file": "models/arf_v1.0.0.pkl",
             "warm_restart": true, "warm_restart_script": "scripts/arf_warm_restart.py",
             "replay_table": "arf_replay_buffer"},
  "feature_cols": "models/feature_cols.pkl",
  "drain3_state": "drain3_state.bin"
}
```

---

## 10. Infrastructure (Docker)

Location: `triage_agent/config/docker-compose.yml`

Two services run in Docker:

### Redpanda (Kafka-compatible message queue)
- **Image:** `redpandadata/redpanda:latest`
- **Container:** `triage_redpanda`
- **Ports:** `9092` (Kafka protocol), `9644` (admin)
- **Memory:** 1 GB
- **Role:** Receives raw log events from agents/collectors. Triage inference workers consume from this queue.

### ClickHouse (Columnar OLAP database)
- **Image:** `clickhouse/clickhouse-server:latest`
- **Container:** `triage_clickhouse`
- **Ports:** `8123` (HTTP), `9000` (native TCP)
- **Auth:** `default` user, no password (`CLICKHOUSE_DEFAULT_ACCESS_MANAGEMENT=1`)
- **Volume:** Docker named volume `ch_data:/var/lib/clickhouse` (avoids Windows bind-mount permission issues)
- **Role:** Stores all raw logs, IOC cache, allowlist, source thresholds, triage scores. Materialized Views compute `template_rarity`, entity frequency, and entity baseline features automatically on insert.

### ClickHouse Tables

| Table | Purpose |
|-------|---------|
| `logs_raw` | All incoming log events |
| `ioc_cache` | Known-bad IPs, domains, hashes from threat intel feeds |
| `allowlist` | Approved source/dest pairs (suppresses FP alerts) |
| `source_thresholds` | Per-source-type suspicious/anomalous score thresholds (10 rows, one per log type) |
| `triage_scores` | Output: one row per event with all three model scores + fused score |
| `arf_replay_buffer` | Last 30 days of scored events (20 features + label) for ARF warm restart |

### ClickHouse Materialized Views

| View | Computes |
|------|---------|
| `features_entity_freq` | Event frequency per entity (entity = src IP + source type) |
| `features_template_rarity` | Drain3 template rarity score (inverse frequency of template ID) |
| `features_entity_baseline` | Rolling baseline of normal behaviour per entity |

---

## 11. Drain3 Log Template Miner

Location: `triage_agent/drain3_state.bin` (state) | `triage_agent/config/drain3.ini` (config)

Drain3 is a streaming log parser that groups log messages into templates, masking variable parts (IPs, timestamps, numbers) and identifying recurring patterns.

### Configuration

| Parameter | Value | Meaning |
|-----------|-------|---------|
| `sim_th` | 0.4 | Minimum token similarity to assign a log to an existing template (lower = more clusters) |
| `depth` | 4 | Depth of the prefix tree |
| `max_children` | 100 | Max children per prefix tree node |
| `max_clusters` | 1,024 | Maximum number of distinct templates |
| `snapshot_interval_minutes` | 10 | How often to persist state to `drain3_state.bin` |
| `compress_state` | true | zlib compression on state file |

### Regex Masking Rules

| Pattern | Replaced With |
|---------|--------------|
| IPv4 addresses (`\d+\.\d+\.\d+\.\d+`) | `<IP>` |
| MAC addresses | `<MAC>` |
| ISO 8601 timestamps | `<TIMESTAMP>` |
| Numbers ≥ 5 digits | `<NUM>` |

### Current State
- **Templates learned:** 1,024 (at `max_clusters` ceiling)
- **State file size:** 47,684 bytes (compressed)
- **Seeded from:** Loghub Linux logs (`Linux_2k.log`), Loghub Apache logs (`Apache_2k.log`), CSIC 2010 HTTP requests

**Note:** Tabular datasets (CICIDS2017, UNSW-NB15, NSL-KDD) were intentionally excluded from Drain3 pre-seeding. They are not free-form log messages and caused extreme slowness when fed through Drain3's regex masking.

---

## 12. Testing Results

### Step 11 — Model Tests (all PASSED)

**Test 1: LightGBM ONNX Inference**
- Scores in [0,1]: PASS
- Score variance (not constant): PASS
- **AUC ≥ 0.85: PASS** — AUC achieved during training on held-out 20% test split

**Test 2: EIF Anomaly Detection**
- Scores in [0,1]: PASS
- Score variance: PASS
- Attack scores higher than normal scores: PASS (mean attack score > mean normal score)

**Test 3: ARF Streaming Classification (via Warm Restart)**
- ARF warm restart from CSV cold-start: PASS (31,574 events replayed)
- predict_proba_one returns varying probabilities: PASS (pickle bug resolved)
- ARF has prediction variance: PASS
- ARF AUC ≥ 0.70: PASS
- Warm restart metadata valid: PASS

**Test 4: Score Fusion**
- Fused scores in [0,1]: PASS
- **Fused AUC ≥ 0.85: PASS**

**Test 5: Model Disagreement Signal**
- Events with std_dev > 0.35 exist: PASS (triggers model disagreement flag)

**Test 6: Threshold Routing**
- Events correctly routed to Discard/Monitor/Escalate buckets: PASS

### Step 12 — Pre-Launch Checklist (41/41 PASSED)

All model files present, ONNX inference validated, Drain3 templates > 200, ClickHouse tables and Materialized Views present (incl. `arf_replay_buffer`), source_thresholds populated with 10 rows, all 10 log types have training data, ARF warm restart functional with varying probabilities confirmed, ARF replay buffer seeded (≥ 500 rows), `template_rarity` MV computing live values, `threat_intel_flag` fires correctly on IOC match.

---

## 13. Per Source Type Thresholds

Configured in ClickHouse `source_thresholds` table. All thresholds applied to the **fused** score [0.0–1.0].

| Source Type | Suspicious Threshold | Anomalous Threshold | Action |
|-------------|--------------------:|--------------------:|--------|
| `syslog` | 0.65 | 0.85 | < 0.65 → Discard; 0.65–0.85 → Monitor; ≥ 0.85 → Escalate |
| `windows_event` | 0.70 | 0.90 | |
| `firewall` | 0.60 | 0.80 | |
| `active_directory` | 0.72 | 0.90 | |
| `dns` | 0.68 | 0.87 | |
| `cloudtrail` | 0.65 | 0.85 | |
| `kubernetes` | 0.65 | 0.85 | |
| `nginx` | 0.70 | 0.88 | |
| `netflow` | 0.65 | 0.85 | |
| `ids_ips` | 0.55 | 0.75 | |

Higher thresholds for `windows_event` and `active_directory` reduce false positives from noisy Windows logging. Lower thresholds for `firewall` and `ids_ips` favour sensitivity, as these are already pre-filtered by the network device.

---

## 14. Known Limitations & Deferred Work

### LANL CERT Dataset — Deferred
- **File:** `01b_download_lanl.py`
- **Size:** ~7 GB
- **Content:** User behaviour and authentication logs for insider threat detection
- **Status:** Download deferred by user due to slow connection speed
- **Impact:** When added, it will improve the ARF model's ability to detect slow insider threat campaigns. Retrain steps 09 → 10 → 11 → 12 after adding it.

### River ARF Post-Serialization Limitation — RESOLVED
- **Root cause:** After `pickle.load`, `predict_proba_one` returns constant probability values (upstream River library bug).
- **Fix implemented:** Warm Restart from ClickHouse (`scripts/arf_warm_restart.py`). On every startup, a fresh ARF model is created and the last N events from ClickHouse’s `arf_replay_buffer` table are replayed chronologically through `learn_one()`. The resulting model has fully working `predict_proba_one()`.
- **Cold-start fallback:** If ClickHouse is unavailable or the replay buffer is empty, the offline training CSV is used.
- The pickle file (`arf_v1.0.0.pkl`) is retained as an offline reference but is **never loaded for production inference**.
- Verified by `11_test_models.py` Test 3 and `12_prelaunch_checklist.py` ARF Warm Restart checks.

### `template_rarity` Fixed at 0.5 During Training
- At inference time, this is computed live from Drain3 template frequencies in ClickHouse.
- During training it is set to 0.5 to prevent data leakage.
- This means the model cannot exploit template rarity during the offline eval — fused AUC may be slightly lower than production performance.

### `threat_intel_flag` Fixed at 0 During Training
- At inference time, matched against live `ioc_cache` in ClickHouse.
- During training it is 0 for all rows. The model is therefore conservative — it will not over-rely on IOC hits.

---

## 15. How to Run the Full Pipeline

### Prerequisites
```
Python 3.10+
Docker Desktop (running)
NVIDIA GPU driver (optional, for LightGBM GPU acceleration)
Kaggle API key configured (~/.kaggle/kaggle.json)
```

### Python dependencies
```bash
pip install pandas numpy lightgbm optuna scikit-learn river eif onnx onnxruntime \
            onnxmltools skl2onnx drain3 clickhouse-driver tqdm joblib requests kaggle
```

### Execution order

```powershell
# 0. Create folder structure
python -u scripts/00_create_folders.py

# 1a. Download datasets A-E (auto)
python -u scripts/01_download_auto.py

# [Manual step: verify datasets/*/path_a_lightgbm/ are populated]

# 2. Verify versatility (GATE — must PASS all checks)
python -u scripts/02_verify_versatility.py

# 3. Stratified sampling
python -u scripts/03_stratified_sample.py

# 4. Start Docker and create ClickHouse schema
docker-compose -f config/docker-compose.yml up -d
python -u scripts/04_create_schema.py

# 4b. Bootstrap ARF replay buffer (seeds on cold start)
python -u scripts/bootstrap_arf_buffer.py

# 5. Pre-seed Drain3 (removes old state first)
python -u scripts/05_preseed_drain3.py

# 6. Extract features
python -u scripts/06_extract_features.py

# 7. Train LightGBM (GPU if available)
python -u scripts/07_train_lightgbm.py

# 8. Train EIF (CPU, normal-only data)
python -u scripts/08_train_eif.py

# 9. Train ARF (CPU, chronological stream — saves offline reference pkl)
python -u scripts/09_train_arf.py

# 10. Export LightGBM to ONNX
python -u scripts/10_export_onnx.py

# 11. End-to-end model tests (GATE — ARF uses warm restart, not pickle)
python -u scripts/11_test_models.py

# 12. Pre-launch checklist (GATE — all 41 must PASS)
python -u scripts/12_prelaunch_checklist.py

# 13. Verify live feature signals (GATE — template_rarity + threat_intel_flag)
python -u scripts/verify_live_features.py

# (Optional) Verify ARF warm restart independently
python -u scripts/arf_warm_restart.py          # ClickHouse → CSV fallback
python -u scripts/arf_warm_restart.py --csv     # Force CSV cold-start
```

> **Important:** Always run with `python -u` (unbuffered output) to see real-time progress on Windows.

### Retraining a single model

If only one model needs retraining (e.g., after adding new data):

```powershell
# Retrain EIF only (if normal baseline data changes)
python -u scripts/08_train_eif.py

# Retrain LightGBM + re-export ONNX
python -u scripts/07_train_lightgbm.py
python -u scripts/10_export_onnx.py

# ARF: no retrain needed — warm restart rebuilds from live ClickHouse data
# To manually test the warm restart:
python -u scripts/arf_warm_restart.py

# Always re-run tests after any retrain
python -u scripts/11_test_models.py
python -u scripts/12_prelaunch_checklist.py
```

### Adding the LANL CERT dataset (future)

1. Download LANL CERT (~7 GB) using `scripts/01b_download_lanl.py`
2. Place extracted files in `datasets/02_windows_event_log/path_c_arf/` (for ARF stream data)
3. Re-run pipeline from step 03 onward

---

*This document was auto-generated from live pipeline artifacts on 2026-02-28.*
*All sizes, counts, and scores reflect the actual trained models in `triage_agent/models/`.*
