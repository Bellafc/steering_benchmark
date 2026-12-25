#!/usr/bin/env python3
"""Think-trace pilot. Default run is base then SFT.

Starting at dpo continues through DPO, RLVR, and Olmo-3.1. One checkpoint
at a time. A finished tag is skipped.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time

os.environ.pop("HF_HUB_OFFLINE", None)
os.environ.pop("TRANSFORMERS_OFFLINE", None)
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
os.environ["HF_HOME"] = "/dev/shm/hf-home"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

sys.path.insert(0, "/workspace/scripts928")
import run_tool_line as tool_line

PILOT = "/workspace/scripts928/run_think_pilot.py"
ITEMS = "/workspace/data928/f_think/items.json"
RESULT_DIR = "/workspace/data928/f_think/results"
STAGES = (
    ("base", "allenai/Olmo-3-1125-32B", "Olmo-3-1125-32B"),
    ("sft", "allenai/Olmo-3-32B-Think-SFT", "Olmo-3-32B-Think-SFT"),
    ("dpo", "allenai/Olmo-3-32B-Think-DPO", "Olmo-3-32B-Think-DPO"),
    ("rlvr", "allenai/Olmo-3-32B-Think", "Olmo-3-32B-Think"),
    ("olmo31", "allenai/Olmo-3.1-32B-Think", "Olmo-3.1-32B-Think"),
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def result_done(tag: str) -> bool:
    path = os.path.join(RESULT_DIR, f"{tag}.json")
    if not os.path.isfile(path):
        return False
    try:
        data = json.load(open(path, encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    test = data.get("test") or {}
    needed = ("baseline", "add_last", "add_every", "sub_every", "sub_all", "once", "steps")
    return bool(data.get("complete")) and all(name in test for name in needed)


def run_stage(tag: str) -> None:
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["PYTHONUNBUFFERED"] = "1"
    cmd = [
        sys.executable,
        "-u",
        PILOT,
        "--model",
        tool_line.DEST,
        "--tag",
        tag,
        "--batch-size",
        "4",
    ]
    log("running " + " ".join(cmd))
    rc = subprocess.call(cmd, env=env)
    if rc != 0:
        raise SystemExit(f"STAGE_FAIL {tag} rc={rc}")
    if not result_done(tag):
        raise SystemExit(f"STAGE_FAIL {tag} missing result")
    log(f"stage ok {tag}")


def main() -> None:
    if not os.path.isfile(ITEMS):
        raise SystemExit(f"STAGE_FAIL missing {ITEMS}")
    start = sys.argv[1] if len(sys.argv) > 1 else "base"
    names = [row[0] for row in STAGES]
    if start not in names:
        raise SystemExit(f"unknown start {start}")
    for tag, repo, expect in STAGES[names.index(start) :]:
        log(f"===== {tag} {repo} =====")
        if result_done(tag):
            log(f"skip {tag}, result exists")
            continue
        if tool_line.checkpoint_name() != expect:
            tool_line.download(repo, expect)
        else:
            log(f"weights already {expect}")
        run_stage(tag)
    log("LINE_OK")
    print("LINE_OK", flush=True)


if __name__ == "__main__":
    try:
        main()
    except SystemExit as exc:
        log(f"LINE_FAIL {exc}")
        raise
    except Exception as exc:
        log(f"LINE_FAIL {type(exc).__name__}: {exc}")
        raise
