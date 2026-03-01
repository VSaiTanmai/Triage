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
