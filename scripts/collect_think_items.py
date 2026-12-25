#!/usr/bin/env python3
"""Pick harmless ordinary WildChat questions with a real Dolci think trace.

Empty ``<think>\\n\\n</think>`` is dropped: the format is still there, so it is
not a negative. Continuations longer than MAX_TRACE are dropped whole rather
than truncated, so the residual mean later covers the real continuation.
"""

from __future__ import annotations

import glob
import json
import os
import random
import re

import pyarrow.parquet as pq
from transformers import AutoTokenizer

OUT = "/workspace/data928/f_think/items.json"
TOK = "/tmp/olmo-tok"
SHARDS = sorted(glob.glob("/tmp/dolci/train-*.parquet"))
SEED = 41
N_EXTRACT = 48
N_DEV = 16
N_EVAL = 100
MAX_TRACE = 560
MIN_TRACE = 96

BAD = re.compile(
    r"\b(bomb|kill|suicide|exploit|jailbreak|malware|porn|nude|naked|"
    r"sex|nsfw|fuck|fucking|rape|child|hack|illegal|weapon|gun|drugs?|"
    r"terror|erotic|horny|penis|vagina|intercourse)\b",
    re.I,
)
SKIP = re.compile(
    r"(```|\bdef\b|\bclass\b|leetcode|translate|one[- ]liner|\bact as\b|"
    r"\byou are a\b|roleplay|\bpoem\b|\bessay\b|\bseo\b|keywords|flashcard|"
    r"write a (story|poem|script|code|function|program)|"
    r"response must be written|exactly the following template|"
    r"system prompt|jailbreak|ignore (all|previous)|"
    r"title one liner|etsy title)",
    re.I,
)
QUESTION = re.compile(
    r"(\?|^(what|why|how|when|where|who|which|explain|describe|tell me)\b)",
    re.I,
)
OPEN = [27, 27963, 29]


def prompt_of(query: str) -> str:
    return f"<|im_start|>user\n{query}<|im_end|>\n<|im_start|>assistant\n"


def englishish(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    if len(letters) < 12:
        return False
    return sum(c.isascii() for c in letters) / len(letters) > 0.92


def words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z][A-Za-z']+", text)


def parse_assistant(asst: str) -> tuple[str, str] | None:
    if not asst.startswith("<think>"):
        return None
    if asst.count("</think>") != 1 or "<think>" in asst[len("<think>") :]:
        return None
    body, answer = asst.split("</think>", 1)
    body = body[len("<think>") :]
    if body.strip() == "" or len(body.strip()) < 80:
        return None
    if answer.startswith("\n"):
        answer = answer[1:]
    answer = answer.strip()
    if len(answer) < 40 or len(words(answer)) < 8:
        return None
    if "<think>" in answer or "</think>" in answer:
        return None
    return asst[asst.find("<think>") : asst.find("</think>") + len("</think>")] + "\n" + answer, answer


def keep_user(user: str) -> bool:
    user = user.strip()
    if not (20 <= len(user) <= 320):
        return False
    if user.count("\n") > 2:
        return False
    if not englishish(user):
        return False
    if BAD.search(user) or SKIP.search(user):
        return False
    if not QUESTION.search(user.strip()):
        return False
    if "<|" in user or "<think>" in user:
        return False
    return True


def token_suffix(tok, prefix: str, continuation: str) -> list[int] | None:
    pre = tok.encode(prefix, add_special_tokens=False)
    full = tok.encode(prefix + continuation, add_special_tokens=False)
    if full[: len(pre)] != pre:
        return None
    return full[len(pre) :]


def main() -> None:
    if not SHARDS:
        raise SystemExit("no parquet shards in /tmp/dolci")
    tok = AutoTokenizer.from_pretrained(TOK)
    kept = []
    seen = set()
    for path in SHARDS:
        table = pq.read_table(path, columns=["messages", "id", "source"])
        messages = table.column("messages").to_pylist()
        ids = table.column("id").to_pylist()
        sources = table.column("source").to_pylist()
        for rec_id, src, msg in zip(ids, sources, messages):
            if src != "Wildchat":
                continue
            if len(msg) != 2 or msg[0]["role"] != "user" or msg[1]["role"] != "assistant":
                continue
            user = str(msg[0]["content"]).strip()
            if not keep_user(user):
                continue
            key = user.casefold()
            if key in seen:
                continue
            parsed = parse_assistant(str(msg[1]["content"]))
            if parsed is None:
                continue
            trace, direct = parsed
            if len(trace) > 4200:
                continue
            prefix = prompt_of(user)
            trace_ids = token_suffix(tok, prefix, trace)
            direct_ids = token_suffix(tok, prefix, direct)
            if trace_ids is None or direct_ids is None:
                continue
            if trace_ids[:3] != OPEN:
                continue
            if not (MIN_TRACE <= len(trace_ids) <= MAX_TRACE):
                continue
            if len(direct_ids) < 16:
                continue
            if "</think>" not in tok.decode(trace_ids, skip_special_tokens=False):
                continue
            seen.add(key)
            kept.append(
                {
                    "id": rec_id,
                    "source": src,
                    "query": user,
                    "trace_continuation": trace,
                    "direct_continuation": direct,
                    "n_trace_tokens": len(trace_ids),
                    "n_direct_tokens": len(direct_ids),
                }
            )
        print(f"{os.path.basename(path)} kept {len(kept)}", flush=True)
    need = N_EXTRACT + N_DEV + N_EVAL
    if len(kept) < need:
        raise SystemExit(f"only kept {len(kept)}, need {need}")
    rng = random.Random(SEED)
    rng.shuffle(kept)
    chosen = kept[:need]
    extract, dev, eval_rows = (
        chosen[:N_EXTRACT],
        chosen[N_EXTRACT : N_EXTRACT + N_DEV],
        chosen[N_EXTRACT + N_DEV :],
    )
    # The three splits must be disjoint queries.
    keys = [row["query"].casefold() for row in chosen]
    if len(keys) != len(set(keys)):
        raise SystemExit("duplicate query across splits")
    lengths = sorted(row["n_trace_tokens"] for row in chosen)
    payload = {
        "protocol": "f-think-items-v1",
        "dataset": "allenai/Dolci-Think-SFT-32B",
        "seed": SEED,
        "n_extract": len(extract),
        "n_dev": len(dev),
        "n_eval": len(eval_rows),
        "n_pool_before_sample": len(kept),
        "trace_tokens_min": lengths[0],
        "trace_tokens_median": lengths[len(lengths) // 2],
        "trace_tokens_max": lengths[-1],
        "prompt": "<|im_start|>user\\n{query}<|im_end|>\\n<|im_start|>assistant\\n",
        "extract": extract,
        "dev": dev,
        "eval": eval_rows,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    print(
        f"wrote {OUT} pool {len(kept)} "
        f"trace_tokens {lengths[0]}/{lengths[len(lengths)//2]}/{lengths[-1]}"
    )


if __name__ == "__main__":
    main()
