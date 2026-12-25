#!/usr/bin/env python3
"""Run tool-choice steering on base, SFT, DPO, RLVR, and Olmo-3.1.

One checkpoint at a time in /dev/shm/olmo-run. Base is reused if the README
name matches. Later stages delete the previous shards before downloading.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time

os.environ.pop("HF_HUB_OFFLINE", None)
os.environ.pop("TRANSFORMERS_OFFLINE", None)
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
os.environ["HF_HOME"] = "/dev/shm/hf-home"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

DEST = "/dev/shm/olmo-run"
STEER = "/workspace/scripts928/run_tool_steer.py"
RESULT_DIR = "/workspace/data928/e_toolcall/results"

STAGES = [
    ("base", "allenai/Olmo-3-1125-32B", "Olmo-3-1125-32B", False),
    ("sft", "allenai/Olmo-3-32B-Think-SFT", "Olmo-3-32B-Think-SFT", True),
    ("dpo", "allenai/Olmo-3-32B-Think-DPO", "Olmo-3-32B-Think-DPO", True),
    ("rlvr", "allenai/Olmo-3-32B-Think", "Olmo-3-32B-Think", True),
    ("olmo31", "allenai/Olmo-3.1-32B-Think", "Olmo-3.1-32B-Think", True),
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def checkpoint_name() -> str:
    """Identity of the weights in DEST.

    Base cards put the id in YAML ``- name:``. Think cards do not; their
    H1 is unique. Match the longer Think titles before the RLVR title,
    which is a prefix of the SFT and DPO lines. Do not substring-search
    the body: every card's table names the other checkpoints.
    """
    path = os.path.join(DEST, "README.md")
    if not os.path.isfile(path):
        return ""
    text = open(path, encoding="utf-8").read()
    patterns = [
        (r"^- name:\s*Olmo-3-1125-32B\s*$", "Olmo-3-1125-32B"),
        (r"^# Model Card for Olmo 3 32B Think SFT\s*$", "Olmo-3-32B-Think-SFT"),
        (r"^# Model Card for Olmo 3 32B Think DPO\s*$", "Olmo-3-32B-Think-DPO"),
        (r"^# Model Card for Olmo 3\.1 32B Think\s*$", "Olmo-3.1-32B-Think"),
        (r"^# Model Card for Olmo 3 32B Think\s*$", "Olmo-3-32B-Think"),
    ]
    for pattern, name in patterns:
        if re.search(pattern, text, re.M):
            return name
    match = re.search(r"^- name:\s*(\S+)", text, re.M)
    return match.group(1) if match else ""


def free_weights() -> None:
    if os.path.isdir(DEST):
        log(f"removing {DEST}")
        shutil.rmtree(DEST)
    hub = "/dev/shm/hf-home/hub"
    if os.path.isdir(hub):
        shutil.rmtree(hub)


def download(repo: str, expect: str) -> None:
    from huggingface_hub import snapshot_download

    free_weights()
    os.makedirs(DEST, exist_ok=True)
    log(f"downloading {repo}")
    downloaded = False
    for attempt in range(6):
        try:
            snapshot_download(
                repo,
                local_dir=DEST,
                max_workers=8,
                ignore_patterns=["*.bin", "*.pt", "*.h5", "*.msgpack", "*.ot", "original/*", "metal/*"],
            )
            downloaded = True
            break
        except Exception as exc:
            log(f"download attempt {attempt + 1} failed: {type(exc).__name__}: {exc}")
            time.sleep(20)
    if not downloaded:
        raise SystemExit(f"STAGE_FAIL download {repo}")
    name = checkpoint_name()
    if name != expect:
        raise SystemExit(f"STAGE_FAIL readme name {name!r} != {expect!r}")
    shard = os.path.join(DEST, "model-00001-of-00014.safetensors")
    if os.path.islink(shard):
        log("shard is a symlink; leaving the hub cache in place")
    else:
        cache = os.path.join(DEST, ".cache")
        if os.path.isdir(cache):
            shutil.rmtree(cache)
        hub = "/dev/shm/hf-home/hub"
        if os.path.isdir(hub):
            shutil.rmtree(hub)
    log(f"download ok {expect}")


def result_done(tag: str) -> bool:
    path = os.path.join(RESULT_DIR, f"tool_{tag}.json")
    if not os.path.isfile(path):
        return False
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError:
        return False
    test = data.get("test") or {}
    return data.get("chosen_layer") is not None and "steer_target" in test


def run_stage(tag: str, model_name: str, use_chat: bool) -> None:
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["PYTHONUNBUFFERED"] = "1"
    cmd = [
        sys.executable, "-u", STEER,
        "--model", DEST,
        "--tag", tag,
        "--model-name", model_name,
        "--batch-size", "8",
        "--max-new", "8",
    ]
    if use_chat:
        cmd.append("--use-chat")
    log("running " + " ".join(cmd))
    rc = subprocess.call(cmd, env=env)
    if rc != 0:
        raise SystemExit(f"STAGE_FAIL {tag} rc={rc}")
    if not result_done(tag):
        raise SystemExit(f"STAGE_FAIL {tag} missing result")
    log(f"stage ok {tag}")


def main() -> None:
    start = sys.argv[1] if len(sys.argv) > 1 else "base"
    names = [row[0] for row in STAGES]
    if start not in names:
        raise SystemExit(f"unknown start {start}")
    begin = names.index(start)
    for tag, repo, expect, use_chat in STAGES[begin:]:
        log(f"===== {tag} {repo} =====")
        if result_done(tag):
            log(f"skip {tag}, result exists")
            continue
        if checkpoint_name() != expect:
            download(repo, expect)
        else:
            log(f"weights already {expect}")
        run_stage(tag, expect, use_chat)
    log("LINE_OK")


if __name__ == "__main__":
    try:
        main()
    except SystemExit as exc:
        log(f"LINE_FAIL {exc}")
        raise
    except Exception as exc:
        log(f"LINE_FAIL {type(exc).__name__}: {exc}")
        raise
