"""
Pre-seeds Drain3 with historical log data across all 10 log types.
Must achieve > 200 templates before the pipeline is deployed.
Rule: Strip timestamp/hostname/severity BEFORE passing to Drain3.
"""
import sys
import os
import re
import glob
import pandas as pd
from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig
from drain3.file_persistence import FilePersistence

def log(msg):
    print(msg, flush=True)

BASE   = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "datasets")
ROOT   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG = os.path.join(ROOT, "config", "drain3.ini")

state_path = os.path.join(ROOT, "drain3_state.bin")
if os.path.exists(state_path):
    os.remove(state_path)

persistence = FilePersistence(state_path)
config = TemplateMinerConfig()
config.load(CONFIG)
drain = TemplateMiner(persistence_handler=persistence, config=config)

STRIP_PATTERNS = [
    re.compile(r'^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:\d{2})?\s*'),
    re.compile(r'^[A-Z][a-z]{2}\s+\d+\s+\d{2}:\d{2}:\d{2}\s+'),
    re.compile(r'^\w+\s+\d+\s+\d{2}:\d{2}:\d{2}\s+\S+\s+'),
    re.compile(r'^(CRITICAL|ERROR|WARNING|INFO|DEBUG)\s*[-:]\s*'),
]


def clean_message(msg):
    msg = msg.strip()
    for pattern in STRIP_PATTERNS:
        msg = pattern.sub('', msg)
    return msg.strip()


def feed_log_file(path, max_lines=20000):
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


def feed_csv(path, max_rows=5000):
    try:
        df = pd.read_csv(path, nrows=max_rows, encoding='utf-8',
                         encoding_errors='replace', on_bad_lines='skip',
                         low_memory=False)
        df.columns = [str(c).strip() for c in df.columns]
    except Exception as e:
        log(f"  WARNING: Could not read {os.path.basename(path)}: {e}")
        return 0

    text_cols = [c for c in df.columns
                 if any(k in str(c).lower() for k in
                        ["message", "msg", "payload", "body", "info",
                         "log", "text", "description", "content",
                         "user-agent", "url", "method"])]
    if not text_cols:
        str_cols = df.select_dtypes(include='object').columns.tolist()
        if str_cols:
            sample = df.head(min(50, len(df)))
            text_cols = [max(str_cols, key=lambda c: sample[c].astype(str).str.len().mean())]
        else:
            return 0

    count = 0
    for col in text_cols[:2]:
        for msg in df[col].dropna().astype(str):
            msg = clean_message(msg)
            if len(msg) > 5:
                drain.add_log_message(msg)
                count += 1
    return count


total_lines = 0
log("=" * 65)
log("DRAIN3 PRE-SEEDING")
log("=" * 65)
log(f"Config: {CONFIG}")
log(f"State:  {state_path}\n")

sources = [
    ("01-syslog",    "log", glob.glob(os.path.join(BASE, "01_syslog_linux_auth",
                                        "path_a_lightgbm", "Loghub", "Linux", "*.log"))),
    ("05-dns",       "csv", glob.glob(os.path.join(BASE, "05_dns_logs",
                                        "path_a_lightgbm", "CIC-Bell-DNS-EXFil", "*.csv"))),
    ("08-nginx",     "csv", glob.glob(os.path.join(BASE, "08_nginx_web_server",
                                        "path_a_lightgbm", "CSIC_2010", "*.csv"))),
]

for source_type, ftype, files in sources:
    if not files:
        log(f"  [{source_type}] No files found - SKIP")
        continue
    for path in files:
        if not os.path.exists(path):
            continue
        fname = os.path.basename(path)
        log(f"  [{source_type}] {fname} ...", )
        if ftype == "log" or ftype == "txt" or path.endswith((".log", ".txt")):
            n = feed_log_file(path)
        else:
            n = feed_csv(path)
        total_lines += n
        templates_now = len(drain.drain.id_to_cluster)
        log(f"    -> {n:,} messages | Templates so far: {templates_now}")

template_count = len(drain.drain.id_to_cluster)
log(f"\n{'=' * 65}")
log(f"DRAIN3 PRE-SEEDING RESULTS")
log(f"{'=' * 65}")
log(f"  Total messages processed: {total_lines:,}")
log(f"  Templates learned:        {template_count}")
log(f"  Required minimum:         200")

if template_count >= 200:
    log(f"\n  PASS - Drain3 ready for production deployment")
    log(f"  State saved to: {state_path}")
else:
    log(f"\n  FAIL - Only {template_count} templates learned")
    log(f"  Need more diverse log data to reach 200 templates")
