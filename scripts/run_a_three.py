#!/usr/bin/env python3
"""Three more Hendel task-vector tasks, one Olmo checkpoint at a time."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time

os.environ.pop("HF_HUB_ENABLE_HF_TRANSFER", None)
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HOME"] = "/dev/shm/hf-home"

STAGES = [
    ("base", "allenai/Olmo-3-1125-32B"),
    ("sft", "allenai/Olmo-3-32B-Think-SFT"),
    ("dpo", "allenai/Olmo-3-32B-Think-DPO"),
    ("rlvr", "allenai/Olmo-3-32B-Think"),
    ("olmo31", "allenai/Olmo-3.1-32B-Think"),
]
TASKS = "synonym,english-spanish,present-past"
DEST = "/dev/shm/olmo-run"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def free_weights() -> None:
    if os.path.isdir(DEST):
        shutil.rmtree(DEST)
    hub = "/dev/shm/hf-home/hub"
    if os.path.isdir(hub):
        shutil.rmtree(hub)


def main() -> None:
    from huggingface_hub import snapshot_download

    free_weights()
    for tag, repo in STAGES:
        log(f"===== {tag} {repo} =====")
        free_weights()
        downloaded = False
        for attempt in range(6):
            try:
                snapshot_download(
                    repo,
                    local_dir=DEST,
                    max_workers=2,
                    ignore_patterns=["*.bin", "*.pt", "*.h5", "*.msgpack", "*.ot"],
                )
                downloaded = True
                break
            except Exception as exc:
                log(f"download attempt {attempt + 1} failed: {type(exc).__name__}: {exc}")
                time.sleep(20)
        if not downloaded:
            log(f"STAGE_FAIL {tag} download")
            raise SystemExit(1)
        hub = "/dev/shm/hf-home/hub"
        if os.path.isdir(hub):
            shutil.rmtree(hub)
        log("running three task vectors")
        rc = subprocess.call(
            [
                sys.executable,
                "-u",
                "/workspace/scripts/run_base_abc.py",
                "--model",
                DEST,
                "--tag",
                tag,
                "--model-name",
                repo,
                "--tasks",
                TASKS,
            ]
        )
        if rc != 0:
            log(f"STAGE_FAIL {tag} exit {rc}")
        else:
            log(f"STAGE_OK {tag}")
        free_weights()
    log("PIPELINE_DONE")


if __name__ == "__main__":
    main()
