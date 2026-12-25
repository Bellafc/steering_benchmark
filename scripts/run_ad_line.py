#!/usr/bin/env python3
"""Download one Olmo checkpoint at a time and run the three unfinished a/d cells."""

from __future__ import annotations

import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_ad_cells as cells
import run_tool_line as tool_line

CELLS = "/workspace/scripts928/run_ad_cells.py"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def stage_done(tag: str) -> bool:
    return all(cells.a_done(task, tag) for task in cells.SPLIT_A) and cells.d_done(tag)


def run_stage(tag: str, model_name: str, use_chat: bool) -> None:
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["PYTHONUNBUFFERED"] = "1"
    cmd = [
        sys.executable,
        "-u",
        CELLS,
        "--model",
        tool_line.DEST,
        "--tag",
        tag,
        "--model-name",
        model_name,
        "--batch-size",
        "8",
        "--gen-batch",
        "4",
    ]
    if use_chat:
        cmd.append("--use-chat")
    log("running " + " ".join(cmd))
    rc = subprocess.call(cmd, env=env)
    if rc != 0:
        raise SystemExit(f"STAGE_FAIL {tag} rc={rc}")
    if not stage_done(tag):
        raise SystemExit(f"STAGE_FAIL {tag} missing result")
    log(f"stage ok {tag}")


def main() -> None:
    start = sys.argv[1] if len(sys.argv) > 1 else "base"
    names = [row[0] for row in tool_line.STAGES]
    if start not in names:
        raise SystemExit(f"unknown start {start}")
    begin = names.index(start)
    for tag, repo, expect, use_chat in tool_line.STAGES[begin:]:
        log(f"===== {tag} {repo} =====")
        if stage_done(tag):
            log(f"skip {tag}, result exists")
            continue
        if tool_line.checkpoint_name() != expect:
            tool_line.download(repo, expect)
        else:
            log(f"weights already {expect}")
        run_stage(tag, expect, use_chat)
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
