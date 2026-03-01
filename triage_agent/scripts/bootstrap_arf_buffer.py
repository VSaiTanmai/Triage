"""
Bootstrap ARF Replay Buffer — Cold Start Seeder
─────────────────────────────────────────────────
On a fresh deployment the arf_replay_buffer table is empty.
This script checks the row count and, if below threshold, bulk-inserts
the original ARF training data so that warm_restart_arf() has something
to replay on the very first startup.

  Cold condition:   row count < 1000
  Action:           bulk insert features_arf_stream_features.csv (~31 574 rows)
  Timestamps:       NOW() − (row_index * 10s)  → simulates chronological history
  label_source:     'bootstrap'                → distinguishable from real events

Usage:
    python -u scripts/bootstrap_arf_buffer.py
"""

import os
import sys
import pandas as pd
import numpy as np
import joblib
from datetime import datetime, timedelta

_print = print
def print(*args, **kwargs):
    kwargs.setdefault("flush", True)
    _print(*args, **kwargs)


BASE    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS  = os.path.join(BASE, "models")

COLD_THRESHOLD = 1000          # below this → cold start
BATCH_SIZE     = 5000          # ClickHouse insert batch size

PASS_COUNT = 0
FAIL_COUNT = 0


def check(name, condition, detail="", fix=""):
    global PASS_COUNT, FAIL_COUNT
    if condition:
        PASS_COUNT += 1
        print(f"  [PASS] {name}")
    else:
        FAIL_COUNT += 1
        print(f"  [FAIL] {name}")
    if detail:
        print(f"         {detail}")
    if not condition and fix:
        print(f"         FIX: {fix}")
    return condition


def get_buffer_count(client):
    """Return current row count in arf_replay_buffer."""
    return client.execute("SELECT count() FROM arf_replay_buffer")[0][0]


def bootstrap(client, feature_cols):
    """Bulk-insert CSV training data into arf_replay_buffer."""

    csv_path = os.path.join(BASE, "features_arf_stream_features.csv")
    if not os.path.exists(csv_path):
        csv_path = os.path.join(BASE, "features_arf_stream.csv")
    if not os.path.exists(csv_path):
        print(f"  [FAIL] ARF stream CSV not found — cannot bootstrap")
        return 0

    df = pd.read_csv(csv_path, low_memory=False)
    print(f"  Loaded {len(df):,} rows from {os.path.basename(csv_path)}")

    # Resolve label column
    if "label" in df.columns:
        labels = df["label"].fillna(0).astype(int)
    elif "binary_label" in df.columns:
        labels = df["binary_label"].fillna(0).astype(int)
    elif "attack" in df.columns:
        labels = df["attack"].fillna(0).astype(int)
    else:
        print("  [FAIL] No label/binary_label/attack column found in CSV")
        return 0

    # Determine source_type from source_type_numeric or hardcode
    def _guess_source_type(row):
        stn = row.get("source_type_numeric", 0)
        mapping = {
            1: "syslog", 2: "windows_event", 3: "firewall",
            4: "active_directory", 5: "dns", 6: "cloudtrail",
            7: "kubernetes", 8: "nginx", 9: "netflow", 10: "ids_ips",
        }
        return mapping.get(int(stn), "unknown")

    now = datetime.utcnow()
    col_names = ["timestamp", "source_type"] + feature_cols + ["label", "label_source"]

    total_inserted = 0
    batch = []

    for idx in range(len(df)):
        row = df.iloc[idx]
        ts  = now - timedelta(seconds=(len(df) - idx) * 10)

        record = [
            ts,
            _guess_source_type(row),
        ]
        for col in feature_cols:
            val = row.get(col, 0)
            try:
                record.append(float(val) if pd.notna(val) else 0.0)
            except (ValueError, TypeError):
                record.append(0.0)
        record.append(int(labels.iloc[idx]))
        record.append("bootstrap")
        batch.append(record)

        if len(batch) >= BATCH_SIZE:
            client.execute(
                f"INSERT INTO arf_replay_buffer ({', '.join(col_names)}) VALUES",
                batch,
            )
            total_inserted += len(batch)
            batch = []
            if total_inserted % 10000 == 0:
                print(f"    … inserted {total_inserted:,} rows")

    if batch:
        client.execute(
            f"INSERT INTO arf_replay_buffer ({', '.join(col_names)}) VALUES",
            batch,
        )
        total_inserted += len(batch)

    return total_inserted


def main():
    print("=" * 65)
    print("ARF REPLAY BUFFER — BOOTSTRAP")
    print("=" * 65)

    # ── Connect ──────────────────────────────────────────────────────
    try:
        from clickhouse_driver import Client
        client = Client(host="localhost", port=9000)
        client.execute("SELECT 1")
        print("  ClickHouse connection: OK")
    except Exception as e:
        print(f"  [FAIL] ClickHouse unreachable: {e}")
        print("         FIX: docker-compose -f config/docker-compose.yml up -d")
        sys.exit(1)

    # ── Load feature cols ────────────────────────────────────────────
    feature_cols = joblib.load(os.path.join(MODELS, "feature_cols.pkl"))

    # ── Check current row count ──────────────────────────────────────
    count = get_buffer_count(client)
    print(f"  Current arf_replay_buffer rows: {count:,}")

    if count >= COLD_THRESHOLD:
        print(f"\n  [SKIP] Buffer already seeded ({count:,} >= {COLD_THRESHOLD}) "
              f"— skipping bootstrap")
        final = get_buffer_count(client)
        print(f"\n  Final arf_replay_buffer row count: {final:,}")
        sys.exit(0)

    # ── Cold start — seed ────────────────────────────────────────────
    print(f"\n  Cold start detected (rows {count:,} < {COLD_THRESHOLD})")
    print(f"  Bootstrapping from CSV training data...\n")

    inserted = bootstrap(client, feature_cols)

    final = get_buffer_count(client)
    check("ARF replay buffer seeded",
          final >= 500,
          detail=f"Inserted {inserted:,} rows, total now {final:,}",
          fix="Check features_arf_stream_features.csv exists and has data")

    print(f"\n  Final arf_replay_buffer row count: {final:,}")

    if FAIL_COUNT > 0:
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
