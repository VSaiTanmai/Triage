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
