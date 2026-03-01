"""
ARF Warm Restart from ClickHouse
─────────────────────────────────
Eliminates the River pickle serialization bug by never trusting the
deserialized model.  On every startup:

  1.  Create a FRESH ARF model (identical hyper-parameters to training).
  2.  Query the last N events from the `arf_replay_buffer` table in
      ClickHouse (chronological order).
  3.  Stream them through learn_one() so the model rebuilds its
      internal Hoeffding trees + ADWIN drift detectors.
  4.  Return a fully functional model whose predict_proba_one() works
      correctly (no constant-probability bug).

Cold-start fallback:
  If ClickHouse is unreachable or the replay buffer is empty (first
  deploy), the module falls back to streaming the offline CSV training
  file (`features_arf_stream_features.csv`) so the system is never
  without a working ARF model.

Usage (production):
    from arf_warm_restart import warm_restart_arf
    arf_model, meta = warm_restart_arf()

Usage (explicit parameters):
    arf_model, meta = warm_restart_arf(
        clickhouse_host="localhost",
        clickhouse_port=9000,
        replay_hours=24,
        max_rows=50_000
    )
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import joblib

from river import forest, drift, metrics

_print = print
def print(*args, **kwargs):
    kwargs.setdefault("flush", True)
    _print(*args, **kwargs)


BASE       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS     = os.path.join(BASE, "models")
ENV_PATH   = os.path.join(BASE, "config", ".env")

# ── Defaults (overridable via .env or function args) ──────────────────────────
DEFAULT_REPLAY_HOURS = 24
DEFAULT_MAX_ROWS     = 50_000
DEFAULT_CH_HOST      = "localhost"
DEFAULT_CH_PORT      = 9000


def _load_env():
    """Read config/.env into a dict (simple key=value parser)."""
    env = {}
    if os.path.exists(ENV_PATH):
        with open(ENV_PATH) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" in line:
                    k, v = line.split("=", 1)
                    env[k.strip()] = v.strip()
    return env


def _load_feature_cols():
    """Load the canonical 20-feature column list."""
    path = os.path.join(MODELS, "feature_cols.pkl")
    if not os.path.exists(path):
        raise FileNotFoundError(f"feature_cols.pkl not found at {path}")
    return joblib.load(path)


def _build_fresh_arf():
    """Return a brand-new River ARF with the same hyper-parameters as 09_train_arf.py."""
    return forest.ARFClassifier(
        n_models=10,
        drift_detector=drift.ADWIN(delta=0.002),
        warning_detector=drift.ADWIN(delta=0.01),
        seed=42,
    )


# ── ClickHouse replay ────────────────────────────────────────────────────────

def _replay_from_clickhouse(arf, feature_cols, host, port, replay_hours, max_rows):
    """
    Query the arf_replay_buffer table for the most recent events and
    stream them through the ARF model in chronological order.

    Returns (rows_replayed, drift_count, accuracy).
    """
    from clickhouse_driver import Client

    client  = Client(host=host, port=port)
    col_csv = ", ".join(feature_cols)

    query = f"""
        SELECT {col_csv}, label
        FROM   arf_replay_buffer
        WHERE  timestamp > now() - INTERVAL {int(replay_hours)} HOUR
        ORDER BY timestamp ASC
        LIMIT  {int(max_rows)}
    """
    rows = client.execute(query)

    if not rows:
        return 0, 0, None

    accuracy    = metrics.Accuracy()
    drift_count = 0

    for row in rows:
        x = {col: float(val) for col, val in zip(feature_cols, row[:-1])}
        y = int(row[-1])

        y_pred = arf.predict_one(x)
        if y_pred is not None:
            accuracy.update(y, y_pred)

        arf.learn_one(x, y)

        # Track concept drift signals
        for m in arf.models:
            if hasattr(m, "drift_detector") and m.drift_detector.drift_detected:
                drift_count += 1

    return len(rows), drift_count, accuracy.get()


# ── CSV cold-start fallback ──────────────────────────────────────────────────

def _replay_from_csv(arf, feature_cols):
    """
    Cold-start: stream the offline training CSV to rebuild state when
    ClickHouse is unavailable or empty.

    Returns (rows_replayed, drift_count, accuracy).
    """
    csv_path = os.path.join(BASE, "features_arf_stream_features.csv")
    if not os.path.exists(csv_path):
        csv_path = os.path.join(BASE, "features_arf_stream.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            "No ARF stream CSV found for cold-start fallback. "
            "Run scripts/06_extract_features.py first."
        )

    df = pd.read_csv(csv_path, low_memory=False)
    usable_cols = [c for c in feature_cols if c in df.columns]

    accuracy    = metrics.Accuracy()
    drift_count = 0

    for _, row in df.iterrows():
        x = {}
        for col in usable_cols:
            val = row.get(col, 0)
            try:
                x[col] = float(val) if pd.notna(val) else 0.0
            except (ValueError, TypeError):
                x[col] = 0.0
        # Fill missing feature cols with 0
        for col in feature_cols:
            if col not in x:
                x[col] = 0.0

        y = int(row.get("label", row.get("binary_label", 0)))

        y_pred = arf.predict_one(x)
        if y_pred is not None:
            accuracy.update(y, y_pred)

        arf.learn_one(x, y)

        for m in arf.models:
            if hasattr(m, "drift_detector") and m.drift_detector.drift_detected:
                drift_count += 1

    return len(df), drift_count, accuracy.get()


# ── Inline auto-bootstrap (used when buffer < 500 rows) ────────────────────

def _auto_bootstrap(client, feature_cols):
    """
    Minimal inline bootstrap: reads the offline ARF training CSV and
    bulk-inserts it into arf_replay_buffer so warm restart can proceed.
    Called automatically when the buffer has < 500 rows.
    """
    from datetime import datetime, timedelta

    csv_path = os.path.join(BASE, "features_arf_stream_features.csv")
    if not os.path.exists(csv_path):
        csv_path = os.path.join(BASE, "features_arf_stream.csv")
    if not os.path.exists(csv_path):
        print("  [ARF] Bootstrap CSV not found — will fall back to CSV replay")
        return

    df = pd.read_csv(csv_path, low_memory=False)
    if "label" in df.columns:
        labels = df["label"].fillna(0).astype(int)
    elif "binary_label" in df.columns:
        labels = df["binary_label"].fillna(0).astype(int)
    elif "attack" in df.columns:
        labels = df["attack"].fillna(0).astype(int)
    else:
        print("  [ARF] No label column in CSV — cannot bootstrap")
        return

    stn_map = {
        1: "syslog", 2: "windows_event", 3: "firewall",
        4: "active_directory", 5: "dns", 6: "cloudtrail",
        7: "kubernetes", 8: "nginx", 9: "netflow", 10: "ids_ips",
    }
    now = datetime.utcnow()
    col_names = ["timestamp", "source_type"] + feature_cols + ["label", "label_source"]
    batch, total = [], 0

    for idx in range(len(df)):
        row = df.iloc[idx]
        ts  = now - timedelta(seconds=(len(df) - idx) * 10)
        record = [ts, stn_map.get(int(row.get("source_type_numeric", 0)), "unknown")]
        for col in feature_cols:
            val = row.get(col, 0)
            try:
                record.append(float(val) if pd.notna(val) else 0.0)
            except (ValueError, TypeError):
                record.append(0.0)
        record.append(int(labels.iloc[idx]))
        record.append("bootstrap")
        batch.append(record)

        if len(batch) >= 5000:
            client.execute(
                f"INSERT INTO arf_replay_buffer ({', '.join(col_names)}) VALUES",
                batch,
            )
            total += len(batch)
            batch = []

    if batch:
        client.execute(
            f"INSERT INTO arf_replay_buffer ({', '.join(col_names)}) VALUES",
            batch,
        )
        total += len(batch)

    print(f"  [ARF] Bootstrapped {total:,} rows into arf_replay_buffer")


# ── Public entry point ────────────────────────────────────────────────────────

def warm_restart_arf(
    clickhouse_host=None,
    clickhouse_port=None,
    replay_hours=None,
    max_rows=None,
    force_csv=False,
):
    """
    Build a FRESH ARF model and replay recent events to rebuild state.

    Parameters
    ----------
    clickhouse_host : str, optional
        ClickHouse hostname (default: from .env or 'localhost').
    clickhouse_port : int, optional
        ClickHouse native TCP port (default: from .env or 9000).
    replay_hours : int, optional
        How many hours of history to replay (default: from .env ARF_REPLAY_HOURS or 24).
    max_rows : int, optional
        Cap on rows to replay (default: 50 000).
    force_csv : bool
        If True, skip ClickHouse entirely and use the offline CSV.

    Returns
    -------
    (arf_model, meta) where meta is a dict with replay diagnostics.
    """
    env = _load_env()

    ch_host = clickhouse_host or env.get("CLICKHOUSE_HOST", DEFAULT_CH_HOST)
    ch_port = int(clickhouse_port or env.get("CLICKHOUSE_PORT", DEFAULT_CH_PORT))
    hours   = int(replay_hours   or env.get("ARF_REPLAY_HOURS", DEFAULT_REPLAY_HOURS))
    cap     = int(max_rows       or env.get("ARF_REPLAY_MAX_ROWS", DEFAULT_MAX_ROWS))

    feature_cols = _load_feature_cols()
    arf          = _build_fresh_arf()

    meta = {
        "source":        None,
        "rows_replayed": 0,
        "drift_signals": 0,
        "accuracy":      None,
        "elapsed_sec":   0.0,
        "predict_proba_works": False,
    }

    t0 = time.time()

    # ── Try ClickHouse first (unless force_csv) ──────────────────────────
    if not force_csv:
        try:
            from clickhouse_driver import Client as _CHClient
            _ch = _CHClient(host=ch_host, port=ch_port)
            buf_count = _ch.execute("SELECT count() FROM arf_replay_buffer")[0][0]

            # Auto-bootstrap if buffer is too thin
            if buf_count < 500:
                print("  [ARF] WARNING: Cold start detected — bootstrapped "
                      "from CSV fallback")
                _auto_bootstrap(_ch, feature_cols)
                buf_count = _ch.execute(
                    "SELECT count() FROM arf_replay_buffer")[0][0]
                print(f"  [ARF] Buffer now has {buf_count:,} rows after bootstrap")

            rows, drifts, acc = _replay_from_clickhouse(
                arf, feature_cols, ch_host, ch_port, hours, cap
            )
            if rows > 0:
                meta.update(source="clickhouse", rows_replayed=rows,
                            drift_signals=drifts, accuracy=acc)
                print(f"  ARF warm restart from ClickHouse: {rows:,} events "
                      f"replayed (last {hours}h), accuracy={acc:.4f}")
            else:
                print("  ClickHouse arf_replay_buffer is empty — "
                      "falling back to CSV cold-start")
                rows, drifts, acc = _replay_from_csv(arf, feature_cols)
                meta.update(source="csv_coldstart", rows_replayed=rows,
                            drift_signals=drifts, accuracy=acc)
                print(f"  ARF cold-start from CSV: {rows:,} events, "
                      f"accuracy={acc:.4f}")
        except Exception as e:
            print(f"  ClickHouse unavailable ({e}) — falling back to CSV cold-start")
            rows, drifts, acc = _replay_from_csv(arf, feature_cols)
            meta.update(source="csv_coldstart", rows_replayed=rows,
                        drift_signals=drifts, accuracy=acc)
            print(f"  ARF cold-start from CSV: {rows:,} events, "
                  f"accuracy={acc:.4f}")
    else:
        rows, drifts, acc = _replay_from_csv(arf, feature_cols)
        meta.update(source="csv_forced", rows_replayed=rows,
                    drift_signals=drifts, accuracy=acc)
        print(f"  ARF warm restart from CSV (forced): {rows:,} events, "
              f"accuracy={acc:.4f}")

    meta["elapsed_sec"] = round(time.time() - t0, 2)

    # ── Verify predict_proba_one works ────────────────────────────────────
    test_x = {col: 0.0 for col in feature_cols}
    proba = arf.predict_proba_one(test_x)
    meta["predict_proba_works"] = (
        proba is not None
        and isinstance(proba, dict)
        and len(proba) > 0
    )

    return arf, meta


# ── Convenience: insert events into replay buffer ─────────────────────────────

def insert_replay_events(events, clickhouse_host=None, clickhouse_port=None):
    """
    Write scored events (feature dicts + label) into the replay buffer
    so the next warm restart can use them.

    Parameters
    ----------
    events : list[dict]
        Each dict must contain all 20 feature keys + 'label' (int 0/1)
        + 'timestamp' (ISO string or datetime) + 'source_type' (str).
    clickhouse_host : str, optional
    clickhouse_port : int, optional
    """
    from clickhouse_driver import Client

    env     = _load_env()
    ch_host = clickhouse_host or env.get("CLICKHOUSE_HOST", DEFAULT_CH_HOST)
    ch_port = int(clickhouse_port or env.get("CLICKHOUSE_PORT", DEFAULT_CH_PORT))

    feature_cols = _load_feature_cols()

    client = Client(host=ch_host, port=ch_port)
    cols   = ["timestamp", "source_type"] + feature_cols + ["label", "label_source"]
    rows   = []
    for ev in events:
        row = [
            ev.get("timestamp", "1970-01-01 00:00:00"),
            ev.get("source_type", "unknown"),
        ]
        for col in feature_cols:
            row.append(float(ev.get(col, 0.0)))
        row.append(int(ev.get("label", 0)))
        row.append(str(ev.get("label_source", "fused_prediction")))
        rows.append(row)

    if rows:
        client.execute(
            f"INSERT INTO arf_replay_buffer ({', '.join(cols)}) VALUES",
            rows,
        )

    return len(rows)


# ── CLI entry point ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 65)
    print("ARF WARM RESTART")
    print("=" * 65)

    force = "--csv" in sys.argv
    arf_model, meta = warm_restart_arf(force_csv=force)

    print(f"\n── Warm Restart Summary ──")
    print(f"  Source:              {meta['source']}")
    print(f"  Rows replayed:      {meta['rows_replayed']:,}")
    print(f"  Drift signals:      {meta['drift_signals']}")
    print(f"  Replay accuracy:    {meta['accuracy']:.4f}" if meta['accuracy'] else
          f"  Replay accuracy:    N/A")
    print(f"  Elapsed:            {meta['elapsed_sec']}s")
    print(f"  predict_proba_one:  {'WORKS' if meta['predict_proba_works'] else 'BROKEN'}")

    # Quick smoke test
    feature_cols = _load_feature_cols()
    test_vectors = [
        {col: 0.0 for col in feature_cols},
        {col: 1.0 for col in feature_cols},
        {col: float(i) for i, col in enumerate(feature_cols)},
    ]
    probas = []
    for x in test_vectors:
        p = arf_model.predict_proba_one(x)
        probas.append(p.get(1, 0.0) if p else 0.0)

    unique_probas = len(set(round(p, 6) for p in probas))
    if unique_probas > 1:
        print(f"\n  PASS: predict_proba_one returns varying values "
              f"({unique_probas} unique across {len(probas)} tests)")
    else:
        print(f"\n  WARNING: predict_proba_one still returning constant values")

    print("\nDone.")
