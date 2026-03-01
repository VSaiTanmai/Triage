"""
Final verification before accepting production traffic.
Every item must be PASS.
From Section 11 of the Triage Agent architecture document.
"""
import os
import json
import sys
import numpy as np
import joblib
import onnxruntime as rt

_print = print
def print(*args, **kwargs):
    kwargs.setdefault('flush', True)
    _print(*args, **kwargs)

BASE   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(BASE, "models")

PASS_COUNT = 0
FAIL_COUNT = 0


def check(name, condition, fix=""):
    global PASS_COUNT, FAIL_COUNT
    symbol = "PASS" if condition else "FAIL"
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
    test_in = np.zeros((1, len(fc)), dtype="float32")
    result = sess.run(None, {sess.get_inputs()[0].name: test_in})
    if isinstance(result[1], list) and isinstance(result[1][0], dict):
        score = result[1][0].get(1, result[1][0].get("1", -1))
    elif isinstance(result[1], np.ndarray) and result[1].ndim == 2:
        score = result[1][0][1]
    else:
        score = float(result[1][0]) if hasattr(result[1], '__len__') else float(result[1])
    check("ONNX runs inference without error",
          len(result) >= 2 and 0 <= score <= 1,
          fix=f"Score={score}")
except Exception as e:
    check("ONNX loads and runs", False, fix=str(e))

print("\n── Drain3 ──")
drain_path = os.path.join(BASE, "drain3_state.bin")
check("drain3_state.bin exists",
      os.path.exists(drain_path),
      "Run: python scripts/05_preseed_drain3.py")
if os.path.exists(drain_path):
    try:
        from drain3 import TemplateMiner
        from drain3.template_miner_config import TemplateMinerConfig
        from drain3.file_persistence import FilePersistence
        config_path = os.path.join(BASE, "config", "drain3.ini")
        cfg = TemplateMinerConfig()
        cfg.load(config_path)
        d = TemplateMiner(persistence_handler=FilePersistence(drain_path), config=cfg)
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
                "source_thresholds", "triage_scores", "arf_replay_buffer"]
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
                "STALENESS_THRESHOLD_SECONDS", "MODEL_MANIFEST_PATH",
                "ARF_REPLAY_HOURS", "ARF_REPLAY_MAX_ROWS", "ARF_WARM_RESTART"]:
        check(f"{var} in .env",
              var in env_content,
              f"Add {var}=<value> to config/.env")

print("\n── ARF Warm Restart ──")
try:
    sys.path.insert(0, os.path.join(BASE, "scripts"))
    from arf_warm_restart import warm_restart_arf
    check("arf_warm_restart.py importable", True)

    arf_model, arf_meta = warm_restart_arf(force_csv=True)
    check(f"ARF warm restart succeeds ({arf_meta['rows_replayed']:,} events)",
          arf_meta['rows_replayed'] > 0,
          fix="Check features_arf_stream_features.csv exists")
    check("ARF predict_proba_one works after warm restart",
          arf_meta['predict_proba_works'],
          fix="Warm restart did not fix proba — check River version")

    # Verify varying probabilities (the core bug fix)
    fc = joblib.load(os.path.join(MODELS, "feature_cols.pkl"))
    test_vecs = [
        {col: 0.0 for col in fc},
        {col: 1.0 for col in fc},
        {col: float(i) for i, col in enumerate(fc)},
    ]
    probas = []
    for x in test_vecs:
        p = arf_model.predict_proba_one(x)
        probas.append(round(p.get(1, 0.0), 6) if p else 0.0)
    check("ARF returns varying probabilities (pickle bug resolved)",
          len(set(probas)) > 1,
          fix=f"Got constant probas {probas} — warm restart may not be working")
except ImportError:
    check("arf_warm_restart.py importable", False,
          fix="scripts/arf_warm_restart.py missing")
except Exception as e:
    check("ARF warm restart functional", False, fix=str(e))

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

# ── Check #39: ARF replay buffer seeded ──────────────────────────────────────
print("\n── ARF Replay Buffer ──")
try:
    from clickhouse_driver import Client as _CHClient39
    _c39 = _CHClient39(host='localhost', port=9000)
    buf_count = _c39.execute("SELECT count() FROM arf_replay_buffer")[0][0]
    check(f"ARF replay buffer seeded (found {buf_count:,} rows, need >= 500)",
          buf_count >= 500,
          "Run: python -u scripts/bootstrap_arf_buffer.py")
except Exception as e:
    check("ARF replay buffer seeded", False,
          f"ClickHouse error: {e}. Run: python -u scripts/bootstrap_arf_buffer.py")

# ── Check #40: template_rarity MV computing live values ──────────────────────
print("\n── Live Feature Signals ──")
try:
    import time as _time40
    import uuid as _uuid40
    from clickhouse_driver import Client as _CHClient40
    _c40 = _CHClient40(host='localhost', port=9000)

    _tag40 = f"chk40_{_uuid40.uuid4().hex[:8]}"
    _test_lines_40 = [
        ("Failed password for root from 10.0.0.99 port 22 ssh2", f"{_tag40}_0"),
        ("GET /admin/login HTTP/1.1 404",                        f"{_tag40}_1"),
        ("kernel: Out of memory: Kill process 9999",             f"{_tag40}_2"),
    ]
    _rows40 = []
    for msg, tid in _test_lines_40:
        _rows40.append([
            "2026-02-28 00:00:00.000", "chk_host", "chk_user", "10.0.0.99",
            "check", "low", "syslog", tid, [], msg,
        ])
    _c40.execute(
        "INSERT INTO logs_raw "
        "(timestamp, host, user, source_ip, action, severity, "
        " source_type, template_id, variables, message_body) VALUES",
        _rows40,
    )
    _time40.sleep(3)
    _tid_in = ", ".join(f"'{_tag40}_{i}'" for i in range(3))
    _mv_rows = _c40.execute(
        f"SELECT template_id, occurrence_count FROM features_template_rarity "
        f"WHERE template_id IN ({_tid_in})"
    )
    _non_zero_40 = [r for r in _mv_rows if r[1] > 0]
    check("template_rarity MV computing live values (not constant 0.5)",
          len(_non_zero_40) >= 2,
          f"Run: python scripts/04_create_schema.py to recreate MVs. "
          f"MV returned {len(_mv_rows)} rows, {len(_non_zero_40)} non-zero.")
    # cleanup
    _c40.execute(
        f"ALTER TABLE logs_raw DELETE WHERE template_id LIKE '{_tag40}%'"
    )
except Exception as e:
    check("template_rarity MV computing live values (not constant 0.5)",
          False, f"Error: {e}. Run: python scripts/04_create_schema.py")

# ── Check #41: threat_intel_flag fires on IOC match ──────────────────────────
try:
    import uuid as _uuid41
    import time as _time41
    from clickhouse_driver import Client as _CHClient41
    _c41 = _CHClient41(host='localhost', port=9000)

    _tag41 = f"chk41_{_uuid41.uuid4().hex[:8]}"
    _test_ip_41 = "198.51.100.99"

    # Insert test IOC
    _c41.execute(
        "INSERT INTO ioc_cache "
        "(ioc_type, ioc_value, source, confidence, threat_type, "
        " first_seen, expires_at) VALUES",
        [["ip", _test_ip_41, "prelaunch_check_41", 90, "test",
          "2026-02-28 00:00:00", "2099-12-31 23:59:59"]],
    )
    # Insert log from that IP
    _c41.execute(
        "INSERT INTO logs_raw "
        "(timestamp, host, user, source_ip, action, severity, "
        " source_type, template_id, variables, message_body) VALUES",
        [["2026-02-28 00:00:02.000", "chk_host41", "chk_user41",
          _test_ip_41, "login", "high", "syslog", _tag41, [],
          f"test event {_tag41}"]],
    )
    _time41.sleep(2)
    _flag_rows = _c41.execute(
        f"SELECT if(ic.ioc_value != '', 1, 0) AS flag "
        f"FROM logs_raw AS lr "
        f"LEFT JOIN ioc_cache AS ic "
        f"  ON lr.source_ip = ic.ioc_value AND ic.ioc_type = 'ip' "
        f"WHERE lr.template_id = '{_tag41}' LIMIT 1"
    )
    _flag_val = int(_flag_rows[0][0]) if _flag_rows else 0
    check("threat_intel_flag fires correctly on IOC match",
          _flag_val == 1,
          f"Flag={_flag_val}. Check ioc_cache population and JOIN logic.")
    # cleanup
    _c41.execute(
        f"ALTER TABLE ioc_cache DELETE WHERE source = 'prelaunch_check_41'"
    )
    _c41.execute(
        f"ALTER TABLE logs_raw DELETE WHERE template_id = '{_tag41}'"
    )
except Exception as e:
    check("threat_intel_flag fires correctly on IOC match",
          False, f"Error: {e}. Check ioc_cache table and JOIN logic.")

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
