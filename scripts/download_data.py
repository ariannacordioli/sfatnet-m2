import argparse
from huggingface_hub import snapshot_download

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="/mnt/asvspoof5")
ap.add_argument("--ignore", nargs="*", default=None, help="pattern da escludere, es. 'flac_E_*'")
a = ap.parse_args()

snapshot_download(repo_id="jungjee/asvspoof5", repo_type="dataset",
                  local_dir=a.out, ignore_patterns=a.ignore, max_workers=8)
