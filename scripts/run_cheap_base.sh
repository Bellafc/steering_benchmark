#!/bin/bash
# Stage Olmo-3 base on /dev/shm and score the antonym mean vector both ways.
set -u
LOG=/workspace/scripts928/cheap_base.log
exec >>"$LOG" 2>&1
echo "$$" > /tmp/cheap_base.pid
echo "[$(date -Is)] START pid $$"
export HF_HUB_DISABLE_XET=1
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HOME=/dev/shm/hf-home
DEST=/dev/shm/olmo-run
mkdir -p "$DEST" /workspace/data/a_icl/results/pair_patch
nshards=$(find "$DEST" -name 'model-*-of-*.safetensors' | wc -l)
if [ "$nshards" -ge 14 ] && [ -f "$DEST/config.json" ]; then
  echo "weights already on shm ($nshards shards), skip download"
else
  rm -rf "$DEST"
  mkdir -p "$DEST"
  python3 - << 'PY'
import os, time
os.environ["HF_HUB_DISABLE_XET"] = "1"
from huggingface_hub import snapshot_download
t0 = time.time()
print("downloading allenai/Olmo-3-1125-32B -> /dev/shm/olmo-run", flush=True)
snapshot_download(
    "allenai/Olmo-3-1125-32B",
    local_dir="/dev/shm/olmo-run",
    max_workers=8,
    ignore_patterns=["*.bin", "*.pt", "*.h5", "*.msgpack", "*.ot", "original/**", "metal/**"],
)
print(f"DOWNLOAD_OK {time.time() - t0:.0f}s", flush=True)
PY
  rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "STAGE_FAIL download exit $rc"
    exit "$rc"
  fi
fi
# Drop the hub blob cache if it is a second copy. local_dir hardlinks stay.
if [ -d /dev/shm/hf-home/hub ]; then
  du -sh /dev/shm/olmo-run /dev/shm/hf-home 2>/dev/null || true
fi
for mode in legacy aligned; do
  echo "[$(date -Is)] RUN $mode"
  python3 -u /workspace/scripts928/run_pair_patch.py \
    --model "$DEST" \
    --tag base \
    --model-name allenai/Olmo-3-1125-32B \
    --tasks antonym \
    --cheap \
    --position-mode "$mode"
  rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "STAGE_FAIL $mode exit $rc"
    exit "$rc"
  fi
done
echo "PIPELINE_DONE"
