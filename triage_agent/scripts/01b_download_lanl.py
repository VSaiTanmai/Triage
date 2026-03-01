import requests
import os

# Ensure you use the actual URL from your LANL approval email
LANL_URL = "https://csr.lanl.gov/data/cyber1/auth.txt.gz" 
headers = {"Range": "bytes=0-52428800"} 

print(f"Connecting to LANL server: {LANL_URL}...")

try:
    # Adding a 60-second timeout in case the server is slow to respond
    response = requests.get(LANL_URL, headers=headers, stream=True, timeout=60)
    response.raise_for_status() 
    
    save_path = "datasets/01_syslog_linux_auth/path_b_eif/normal/LANL_CERT/auth_sample.gz"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    print("Connection successful. Starting 50MB download...")
    
    with open(save_path, "wb") as f:
        dl = 0
        for chunk in response.iter_content(chunk_size=65536):
            if chunk:
                f.write(chunk)
                dl += len(chunk)
                # Print progress every ~5MB
                if dl % (5 * 1024 * 1024) < 65536:
                    print(f"  Downloaded: {dl // (1024 * 1024)}MB / 50MB")
                    
    print(f"\nSUCCESS: File saved to {save_path}")

except Exception as e:
    print(f"\nFAILED: {e}")
    print("Check your URL and internet connection. Ensure the LANL approval is still active.")