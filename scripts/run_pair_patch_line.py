#!/usr/bin/env python3
"""Download each Olmo-3 32B Think checkpoint, run the two-layer patch, free it."""

from __future__ import annotations

import json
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
DEST = "/dev/shm/olmo-run"
OUT = "/workspace/data/a_icl/results/pair_patch"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def free_weights() -> None:
    if os.path.isdir(DEST):
        shutil.rmtree(DEST)
    hub = "/dev/shm/hf-home"
    if os.path.isdir(hub):
        shutil.rmtree(hub)


def stage_done(tag: str) -> bool:
    """Skip a stage only when both tasks already have the 400-item test."""
    for task in ("antonym", "english_french"):
        path = os.path.join(OUT, f"{task}_{tag}.json")
        if not os.path.exists(path):
            return False
        with open(path) as f:
            n_test = json.load(f).get("n_test", 0)
        if n_test < 200:
            return False
    return True


def main() -> None:
    from huggingface_hub import snapshot_download

    only = set(sys.argv[1:]) if len(sys.argv) > 1 else None
    for tag, repo in STAGES:
        if only and tag not in only:
            continue
        if stage_done(tag):
            log(f"skip finished {tag}")
            continue
        log(f"===== {tag} {repo} =====")
        free_weights()
        os.makedirs(DEST, exist_ok=True)
        downloaded = False
        for attempt in range(6):
            try:
                snapshot_download(
                    repo,
                    local_dir=DEST,
                    max_workers=4,
                    ignore_patterns=["*.bin", "*.pt", "*.h5", "*.msgpack", "*.ot", "original/**", "metal/**"],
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
        log("running pair patch")
        rc = subprocess.call(
            [
                sys.executable,
                "-u",
                "/workspace/scripts/run_pair_patch.py",
                "--model",
                DEST,
                "--tag",
                tag,
                "--model-name",
                repo,
                "--n-dev",
                "100",
                "--n-test",
                "400",
                "--force",
            ]
        )
        if rc != 0:
            log(f"STAGE_FAIL {tag} exit {rc}")
            raise SystemExit(rc)
        log(f"STAGE_OK {tag}")
        free_weights()
    log("PIPELINE_DONE")


if __name__ == "__main__":
    main()
