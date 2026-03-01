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

create("arf_replay_buffer", """
CREATE TABLE IF NOT EXISTS arf_replay_buffer (
    timestamp           DateTime64(3),
    source_type         String,
    hour_of_day         Float32,
    day_of_week         Float32,
    severity_numeric    Float32,
    source_type_numeric Float32,
    src_bytes           Float32,
    dst_bytes           Float32,
    event_freq_1m       Float32,
    protocol            Float32,
    dst_port            Float32,
    template_rarity     Float32,
    threat_intel_flag   Float32,
    duration            Float32,
    same_srv_rate       Float32,
    diff_srv_rate       Float32,
    serror_rate         Float32,
    rerror_rate         Float32,
    count               Float32,
    srv_count           Float32,
    dst_host_count      Float32,
    dst_host_srv_count  Float32,
    label               UInt8,
    label_source        String DEFAULT 'fused_prediction'
) ENGINE = MergeTree()
PARTITION BY toYYYYMMDD(timestamp)
ORDER BY timestamp
TTL timestamp + INTERVAL 30 DAY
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
