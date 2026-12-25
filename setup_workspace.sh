#!/bin/bash
# The scripts use absolute /workspace paths. Link this repo there so they run unmodified.
# Refuses to replace anything that already exists.
set -eu
REPO="$(cd "$(dirname "$0")" && pwd)"
WS="${1:-/workspace}"
mkdir -p "$WS"
for pair in scripts:scripts scripts:scripts928 data:data data:data928; do
  src="$REPO/${pair%%:*}"; dst="$WS/${pair##*:}"
  if [ -e "$dst" ] || [ -L "$dst" ]; then echo "skip $dst (exists)"; continue; fi
  ln -s "$src" "$dst"; echo "linked $dst -> $src"
done
