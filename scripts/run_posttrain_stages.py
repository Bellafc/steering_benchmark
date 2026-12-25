#!/usr/bin/env python3
"""Download one Olmo Think checkpoint at a time, run a/b/c, then delete the weights."""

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
    ("sft", "allenai/Olmo-3-32B-Think-SFT"),
    ("dpo", "allenai/Olmo-3-32B-Think-DPO"),
    ("rlvr", "allenai/Olmo-3-32B-Think"),
    ("olmo31", "allenai/Olmo-3.1-32B-Think"),
]
DEST = "/dev/shm/olmo-run"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def free_weights() -> None:
    for path in (DEST, "/dev/shm/olmo-base"):
        if os.path.isdir(path):
            log(f"removing {path}")
            shutil.rmtree(path)
    hub = "/dev/shm/hf-home/hub"
    if os.path.isdir(hub):
        shutil.rmtree(hub)


def main() -> None:
    import argparse

    from huggingface_hub import snapshot_download

    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="sft", choices=[tag for tag, _ in STAGES])
    parser.add_argument("--resume", action="store_true", help="Keep a partial download of the first stage.")
    args = parser.parse_args()
    start_i = [tag for tag, _ in STAGES].index(args.start)
    if not args.resume:
        free_weights()
    for i, (tag, repo) in enumerate(STAGES[start_i:]):
        log(f"===== {tag} {repo} =====")
        if not (args.resume and i == 0):
            free_weights()
        log("downloading")
        # Safetensors only. Bin copies and xet staging overflow the RAM disk.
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
        # Drop the hub cache copy so the next download fits in the RAM disk.
        hub = "/dev/shm/hf-home/hub"
        if os.path.isdir(hub):
            shutil.rmtree(hub)
        log("running a/b/c")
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
                "--only",
                "abc",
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
