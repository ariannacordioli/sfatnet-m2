#!/usr/bin/env bash
# Ripristina ASVspoof 5 su /mnt dopo una deallocazione della VM.
# Uso:  bash scripts/setup_data.sh        -> protocolli + train + dev
#       bash scripts/setup_data.sh eval   -> aggiunge la partizione eval
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
DATA=/mnt/asvspoof5

sudo mkdir -p "$DATA" && sudo chown "$USER":"$USER" "$DATA"

# 1. download (riprende da dove si era fermato; salta i file completi)
if [ "${1:-}" = "eval" ]; then IGN=(); else IGN=("flac_E_*"); fi
python "$REPO/scripts/download_data.py" --out "$DATA" --ignore "${IGN[@]}"

# 2. estrazione in parallelo (4 archivi alla volta); .done_* segna quelli completati
cd "$DATA"
ls *.tar | xargs -P 4 -I{} bash -c \
  '[ -e ".done_{}" ] || { echo "estraggo {}"; tar -xf {} && touch ".done_{}"; }'

# 3. collegamento usato dai manifest
ln -sfn "$DATA" "$REPO/data/raw/asvspoof5"

echo "file .flac: $(find "$DATA" -name '*.flac' | wc -l)"
df -h /mnt | tail -1
