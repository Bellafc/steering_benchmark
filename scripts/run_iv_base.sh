#!/bin/bash
set -u
LOG=/workspace/scripts928/iv_patch_base.log
exec >>"$LOG" 2>&1
echo "$$" > /tmp/iv_patch_base.pid
echo "[$(date -Is)] START pid $$"
export PYTHONPATH=/workspace/scripts928
export HF_HUB_DISABLE_XET=1
export HF_HUB_ENABLE_HF_TRANSFER=0
if [ ! -f /dev/shm/olmo-run/config.json ]; then
  echo "STAGE_FAIL missing /dev/shm/olmo-run"
  exit 1
fi
python3 -u /workspace/scripts928/run_iv_patch.py \
  --model /dev/shm/olmo-run \
  --tag base \
  --model-name allenai/Olmo-3-1125-32B \
  --tasks antonym,synonym,english-french,english-spanish,present-past \
  --n-dev 100 \
  --n-test 400 \
  --batch-size 16
rc=$?
if [ "$rc" -ne 0 ]; then
  echo "STAGE_FAIL exit $rc"
  exit "$rc"
fi
echo "PIPELINE_DONE"
