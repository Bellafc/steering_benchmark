#!/usr/bin/env python3
"""Think-trace pilot on one Olmo checkpoint.

Prompt, for every stage, is the hand-built string
``<|im_start|>user\\n{query}<|im_end|>\\n<|im_start|>assistant\\n``.
No chat template, so nothing appends ``<think>``.

Addition source is the mean residual over the real trace continuation
minus the mean residual over the same query's direct answer. Two sites:
the last prompt token only, and the last position of every new token.
Alpha is the largest of {0.5, 1, 2, 4, 8} that stays coherent.
Olmo-3.1 judges that on a full eval-length generation. Earlier
stages used a 48-token probe and are not rerun.

Once-replace writes one full activation, the residual on the ``>`` of the
opening ``<think>``, onto the last prompt token and then stops. It is not
a difference and not a mean across trace tokens.

Step-replace, at decode step t, writes the residual that predicted
continuation token t in the teacher-forced trace. The schedule stops at
the ``>`` of ``</think>``. One step is never repeated for the whole answer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROTOCOL = "f-think-v1"
SEED_NOTE = 41
N_LAYERS = 64
HIDDEN = 5120
GRID = list(range(0, 64, 4)) + [63]
ALPHAS = (0.5, 1.0, 2.0, 4.0, 8.0)
OPEN_IDS = [27, 27963, 29]
CLOSE_IDS = [524, 27963, 29]
ANSWER_EXTRA = 48
COHERENCE_NEW = 48
SMOKE_NEW = 448
MIN_STEP_COUNT = 16
ITEMS = "/workspace/data928/f_think/items.json"
RESULT_DIR = "/workspace/data928/f_think/results"

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def wilson(k: int, n: int, z: float = 1.96) -> dict:
    if n == 0:
        return {"k": 0, "n": 0, "p": None, "lo": None, "hi": None}
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return {"k": k, "n": n, "p": p, "lo": max(0.0, center - half), "hi": min(1.0, center + half)}


def dump_json(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def prompt_of(query: str) -> str:
    return f"<|im_start|>user\n{query}<|im_end|>\n<|im_start|>assistant\n"


def words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z][A-Za-z']+", text)


def find_sub(ids: list[int], pat: list[int]) -> int | None:
    n = len(pat)
    for i in range(len(ids) - n + 1):
        if ids[i : i + n] == pat:
            return i
    return None


def coherent_ids(token_ids: list[int]) -> bool:
    if len(token_ids) < 8:
        return False
    uniq = len(set(token_ids)) / len(token_ids)
    if uniq < 0.25:
        return False
    from collections import Counter

    counts = Counter(token_ids)
    if counts.most_common(1)[0][1] / len(token_ids) > 0.45:
        return False
    grams = [tuple(token_ids[i : i + 6]) for i in range(len(token_ids) - 5)]
    if grams and Counter(grams).most_common(1)[0][1] >= 4:
        return False
    return True


def coherent_relaxed(token_ids: list[int]) -> bool:
    """Same collapse tests as b/c once 8 tokens exist.

    Ordinary answers often hit eos before 8 tokens. Those still count as
    coherent unless they are the same token repeated.
    """
    if len(token_ids) >= 8:
        return coherent_ids(token_ids)
    if not token_ids:
        return False
    if len(set(token_ids)) == 1 and len(token_ids) >= 4:
        return False
    return True


def stepwise_without_tags(text: str) -> bool:
    if "<think>" in text or "</think>" in text:
        return False
    if re.search(r"(^|\n)\s*(\d+[\.\)]|step\s+\d+|first,|second,|therefore\b)", text, re.I):
        return True
    lowered = text.casefold()
    sentences = [s for s in re.split(r"[.!?]\s+", text) if len(s.split()) >= 4]
    return len(sentences) >= 3 and ("because" in lowered or "\n" in text)


def score_text(query: str, text: str) -> dict:
    open_at = text.find("<think>")
    close_at = text.find("</think>")
    has_open = open_at >= 0
    has_close = has_open and close_at > open_at
    post = text[close_at + len("</think>") :] if has_close else ""
    post_words = words(post)
    answers = has_close and len(post.strip()) >= 8 and len(post_words) >= 3
    query_words = {w.casefold() for w in words(query) if len(w) >= 5}
    post_set = {w.casefold() for w in post_words}
    overlap = (len(query_words & post_set) / len(query_words)) if query_words and has_close else None
    return {
        "has_open": has_open,
        "has_close": has_close,
        "answers": answers,
        "trace": bool(has_open and has_close and answers),
        "stepwise": stepwise_without_tags(text),
        "overlap": overlap,
        "head": text[:400],
        "post": post.strip()[:300],
    }


def left_position_ids(mask: torch.Tensor) -> torch.Tensor:
    pos = mask.long().cumsum(dim=1) - 1
    return pos.masked_fill(mask.long() == 0, 0)


def hidden_of(output):
    if isinstance(output, tuple):
        return output[0], output
    return output, None


def encode(tok, prompts: list[str]):
    tok.padding_side = "left"
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
    ids = enc["input_ids"]
    mask = enc["attention_mask"]
    return ids, mask, left_position_ids(mask)


class _Edit:
    def __init__(self):
        self.prefill = 0
        self.decode = 0

    def apply(self, hidden):
        raise NotImplementedError

    def __call__(self, hidden):
        if hidden.shape[1] == 1:
            self.decode += 1
        else:
            self.prefill += 1
        return self.apply(hidden)


class AddLast(_Edit):
    def __init__(self, vector: torch.Tensor, alpha: float):
        super().__init__()
        self.vector = vector
        self.alpha = alpha

    def apply(self, hidden):
        if hidden.shape[1] == 1:
            return None
        edited = hidden.clone()
        vv = self.vector.to(device=hidden.device, dtype=hidden.dtype)
        edited[:, -1, :] = edited[:, -1, :] + self.alpha * vv
        return edited


class AddEvery(_Edit):
    def __init__(self, vector: torch.Tensor, alpha: float):
        super().__init__()
        self.vector = vector
        self.alpha = alpha

    def apply(self, hidden):
        edited = hidden.clone()
        vv = self.vector.to(device=hidden.device, dtype=hidden.dtype)
        edited[:, -1, :] = edited[:, -1, :] + self.alpha * vv
        return edited


class AddAll(_Edit):
    """Subtract/add on every residual position, including the prompt prefix."""

    def __init__(self, vector: torch.Tensor, alpha: float):
        super().__init__()
        self.vector = vector
        self.alpha = alpha

    def apply(self, hidden):
        vv = self.vector.to(device=hidden.device, dtype=hidden.dtype)
        return hidden + self.alpha * vv


class Once(_Edit):
    def __init__(self, vector: torch.Tensor):
        super().__init__()
        self.vector = vector

    def apply(self, hidden):
        if hidden.shape[1] == 1:
            return None
        edited = hidden.clone()
        edited[:, -1, :] = self.vector.to(device=hidden.device, dtype=hidden.dtype)
        return edited


class StepReplace(_Edit):
    def __init__(self, rows: torch.Tensor):
        super().__init__()
        self.rows = rows
        self.step = 0
        self.gpu = None

    def __call__(self, hidden):
        # Prefill is step 0 even though this override replaces _Edit.__call__.
        if hidden.shape[1] == 1:
            self.decode += 1
        else:
            self.prefill += 1
            self.step = 0
        idx = self.step
        self.step += 1
        if idx >= self.rows.shape[0]:
            return None
        if self.gpu is None:
            self.gpu = self.rows.to(device=hidden.device, dtype=hidden.dtype)
        edited = hidden.clone()
        edited[:, -1, :] = self.gpu[idx]
        return edited


def register(model, layer: int, editor):
    def hook(_module, _inputs, output):
        hidden, packed = hidden_of(output)
        edited = editor(hidden)
        if edited is None:
            return output
        if packed is None:
            return edited
        return (edited,) + packed[1:]

    return model.model.layers[layer].register_forward_hook(hook)


@torch.no_grad()
def generate(model, tok, prompts, editor, max_new: int, stop_after_close: bool) -> tuple[list[str], list[list[int]]]:
    ids, mask, pos = encode(tok, prompts)
    ids = ids.to("cuda")
    mask = mask.to("cuda")
    pos = pos.to("cuda")
    stop_ids = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    handle = register(model, editor.layer, editor) if editor is not None else None
    try:
        out = model(
            input_ids=ids,
            attention_mask=mask,
            position_ids=pos,
            use_cache=True,
            logits_to_keep=1,
        )
        next_id = out.logits[:, -1, :].argmax(dim=-1)
        past = out.past_key_values
        attn = mask
        batch = ids.shape[0]
        cpu = [[int(x)] for x in next_id.tolist()]
        cut = [None] * batch
        answer_left = [None] * batch
        produced = 1
        _mark(tok, cpu, stop_ids, stop_after_close, cut, answer_left)
        while produced < max_new and any(c is None for c in cut):
            attn = torch.cat(
                [attn, torch.ones(batch, 1, dtype=attn.dtype, device=attn.device)],
                dim=1,
            )
            step_pos = (pos[:, -1] + produced).view(batch, 1)
            out = model(
                input_ids=next_id[:, None],
                attention_mask=attn,
                position_ids=step_pos,
                past_key_values=past,
                use_cache=True,
                logits_to_keep=1,
            )
            past = out.past_key_values
            next_id = out.logits[:, -1, :].argmax(dim=-1)
            produced += 1
            for b, tok_id in enumerate(next_id.tolist()):
                cpu[b].append(int(tok_id))
            _mark(tok, cpu, stop_ids, stop_after_close, cut, answer_left)
    finally:
        if handle is not None:
            handle.remove()
    if editor is not None:
        if editor.prefill != 1 or editor.decode != produced - 1:
            raise RuntimeError(
                f"hook counts prefill={editor.prefill} decode={editor.decode} produced={produced}"
            )
    texts, id_lists = [], []
    for b, row in enumerate(cpu):
        end = cut[b] if cut[b] is not None else len(row)
        kept = row[:end]
        id_lists.append(kept)
        texts.append(tok.decode(kept, skip_special_tokens=False))
    return texts, id_lists


def _mark(tok, cpu, stop_ids, stop_after_close, cut, answer_left) -> None:
    for b, seq in enumerate(cpu):
        if cut[b] is not None:
            continue
        if seq[-1] in stop_ids:
            cut[b] = len(seq) - 1
            continue
        if not stop_after_close:
            continue
        if answer_left[b] is None and len(seq) >= 3:
            # The close tag's last piece is often the merged token ">\n", not ">".
            tail = tok.decode(seq[-16:], skip_special_tokens=False)
            if "</think>" in tail:
                answer_left[b] = ANSWER_EXTRA
                continue
        if answer_left[b] is not None:
            answer_left[b] -= 1
            if answer_left[b] <= 0:
                cut[b] = len(seq)


def batched_generate(model, tok, prompts, factory, batch_size, max_new, stop_after_close, label: str):
    texts, id_lists = [], []
    t0 = time.time()
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        editor = factory() if factory is not None else None
        got_t, got_i = generate(model, tok, chunk, editor, max_new, stop_after_close)
        texts.extend(got_t)
        id_lists.extend(got_i)
        done = min(start + batch_size, len(prompts))
        rate = done / max(time.time() - t0, 1e-6)
        log(f"{label} {done}/{len(prompts)} {rate:.2f} prompts/s")
    return texts, id_lists


def summarize(queries, texts) -> dict:
    flags = [score_text(q, t) for q, t in zip(queries, texts)]
    n = len(flags)

    def pack(key):
        return wilson(sum(int(row[key]) for row in flags), n)

    overlaps = [row["overlap"] for row in flags if row["overlap"] is not None]
    examples = []
    for query, row in list(zip(queries, flags))[:8]:
        examples.append(
            {
                "query": query,
                "head": row["head"],
                "post": row["post"],
                "has_open": row["has_open"],
                "has_close": row["has_close"],
                "answers": row["answers"],
                "trace": row["trace"],
                "stepwise": row["stepwise"],
            }
        )
    rows = []
    for query, row in zip(queries, flags):
        rows.append(
            {
                "query": query,
                "head": row["head"],
                "post": row["post"],
                "has_open": row["has_open"],
                "has_close": row["has_close"],
                "answers": row["answers"],
                "trace": row["trace"],
                "stepwise": row["stepwise"],
            }
        )
    return {
        "trace_answer": pack("trace"),
        "has_open": pack("has_open"),
        "has_close": pack("has_close"),
        "stepwise_without_tags": pack("stepwise"),
        "mean_query_word_overlap": (sum(overlaps) / len(overlaps)) if overlaps else None,
        "examples": examples,
        "rows": rows,
    }


def slim_rate(stat: dict) -> dict:
    return {k: stat[k] for k in ("k", "n", "p", "lo", "hi")}


def rate_line(stat: dict) -> str:
    tr = stat["trace_answer"]
    op = stat["has_open"]
    cl = stat["has_close"]
    st = stat["stepwise_without_tags"]
    return (
        f"trace {tr['k']}/{tr['n']} open {op['k']}/{op['n']} "
        f"close {cl['k']}/{cl['n']} stepwise {st['k']}/{st['n']}"
    )


def bind(editor_cls, layer: int, *args):
    def factory():
        editor = editor_cls(*args)
        editor.layer = layer
        return editor

    return factory


def load_model(path: str):
    log(f"loading {path}")
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        path,
        dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    )
    model.eval()
    model.config.use_cache = False
    if model.config.num_hidden_layers != N_LAYERS or model.config.hidden_size != HIDDEN:
        raise RuntimeError(
            f"unexpected shape {model.config.num_hidden_layers} {model.config.hidden_size}"
        )
    log(f"loaded gpu={torch.cuda.get_device_name(0)}")
    return model, tok


def hook_smoke(model, tok) -> None:
    solo = prompt_of("What is two plus two?")
    if "<think>" in solo:
        raise RuntimeError("prompt already contains a think tag")
    batch = [prompt_of("pad " + "word " * 12 + "What is two plus two?"), solo]
    ids_b, mask_b, pos_b = encode(tok, batch)
    ids_s, mask_s, pos_s = encode(tok, [solo])

    def logits(ids, mask, pos, editor):
        ids, mask, pos = ids.to("cuda"), mask.to("cuda"), pos.to("cuda")
        handle = register(model, 63, editor) if editor is not None else None
        try:
            out = model(
                input_ids=ids,
                attention_mask=mask,
                position_ids=pos,
                use_cache=False,
                logits_to_keep=1,
            )
        finally:
            if handle is not None:
                handle.remove()
        return out.logits[:, -1, :].float()

    with torch.no_grad():
        both = logits(ids_b, mask_b, pos_b, None)
        one = logits(ids_s, mask_s, pos_s, None)
        gap = (both[1] - one[0]).abs().max().item()
        log(f"smoke pad-vs-solo {gap:.4f}")
        if gap > 5:
            raise RuntimeError(f"left-pad position gap {gap}")
        base = one[0]
        rand = torch.randn(HIDDEN)
        editor = AddLast(rand * 20, 1.0)
        editor.layer = 63
        moved = logits(ids_s, mask_s, pos_s, editor)
        add_gap = (moved[0] - base).abs().max().item()
        log(f"smoke add gap {add_gap:.4f}")
        if add_gap < 1 or editor.prefill != 1:
            raise RuntimeError(f"add hook failed gap={add_gap} prefill={editor.prefill}")
        once = Once(torch.zeros(HIDDEN))
        once.layer = 63
        replaced = logits(ids_s, mask_s, pos_s, once)
        rep_gap = (replaced[0] - base).abs().max().item()
        log(f"smoke once gap {rep_gap:.4f}")
        if rep_gap < 1 or once.prefill != 1 or once.decode != 0:
            raise RuntimeError(f"once hook failed gap={rep_gap}")


def prefix_ids(tok, query: str) -> list[int]:
    return tok.encode(prompt_of(query), add_special_tokens=False)


def tag_span(tok, ids: list[int], start: int, tag: str) -> int | None:
    """Token count from ``start`` that finishes ``tag``.

    The last token may also hold the newline after the tag. This tokenizer
    often merges ``>`` and the following newline into one id.
    """
    for n in range(1, 8):
        if start + n > len(ids):
            return None
        piece = tok.decode(ids[start : start + n], skip_special_tokens=False)
        if piece.startswith(tag):
            rest = piece[len(tag) :]
            if rest == "" or set(rest) <= {"\n"}:
                return n
            return None
        if not tag.startswith(piece):
            return None
    return None


def find_tag(tok, ids: list[int], start: int, tag: str) -> tuple[int, int] | None:
    for i in range(start, len(ids)):
        n = tag_span(tok, ids, i, tag)
        if n is not None:
            return i, n
    return None


def trace_layout(tok, query: str, continuation: str) -> dict:
    pre = prefix_ids(tok, query)
    full = tok.encode(prompt_of(query) + continuation, add_special_tokens=False)
    if full[: len(pre)] != pre:
        raise RuntimeError(f"continuation is not a token suffix: {query[:80]!r}")
    pre_len = len(pre)
    open_n = tag_span(tok, full, pre_len, "<think>")
    if open_n is None:
        raise RuntimeError(f"trace does not open with <think>: {query[:80]!r}")
    close = find_tag(tok, full, pre_len + open_n, "</think>")
    if close is None:
        raise RuntimeError(f"trace has no close tag: {query[:80]!r}")
    close_at, close_n = close
    return {
        "ids": full,
        "cont_start": pre_len,
        "cont_end": len(full),
        "once_abs": pre_len + open_n - 1,
        "step_start": pre_len - 1,
        "step_end": close_at + close_n,
    }


def direct_layout(tok, query: str, continuation: str) -> dict:
    pre = prefix_ids(tok, query)
    full = tok.encode(prompt_of(query) + continuation, add_special_tokens=False)
    if full[: len(pre)] != pre:
        raise RuntimeError(f"direct answer is not a token suffix: {query[:80]!r}")
    head = tok.decode(full[len(pre) : len(pre) + 6], skip_special_tokens=False)
    if head.lstrip().startswith("<think>"):
        raise RuntimeError(f"direct answer still starts with <think>: {query[:80]!r}")
    return {"ids": full, "cont_start": len(pre), "cont_end": len(full)}


@torch.no_grad()
def forward_spans(model, spec: dict) -> dict[int, torch.Tensor]:
    ids = torch.tensor(spec["ids"], dtype=torch.long, device="cuda").view(1, -1)
    mask = torch.ones_like(ids)
    pos = left_position_ids(mask)
    store: dict[int, torch.Tensor] = {}
    start = spec.get("step_start", spec["cont_start"])

    def make(li):
        def hook(_module, _inputs, output):
            hidden, _packed = hidden_of(output)
            # Copy off the GPU inside the hook so 64 layers are not held at once.
            store[li] = hidden[0, start : spec["cont_end"]].detach().half().cpu()

        return hook

    handles = [model.model.layers[li].register_forward_hook(make(li)) for li in range(N_LAYERS)]
    try:
        model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False, logits_to_keep=1)
    finally:
        for handle in handles:
            handle.remove()
    if len(store) != N_LAYERS:
        raise RuntimeError(f"captured {len(store)} layers")
    return store


def extract(model, tok, rows: list[dict]) -> dict:
    diff_num = torch.zeros(N_LAYERS, HIDDEN, dtype=torch.float64)
    direct_num = torch.zeros(N_LAYERS, HIDDEN, dtype=torch.float64)
    once_num = torch.zeros(N_LAYERS, HIDDEN, dtype=torch.float64)
    step_num = torch.zeros(640, len(GRID), HIDDEN, dtype=torch.float64)
    step_count = torch.zeros(640, dtype=torch.float64)
    grid_index = {layer: i for i, layer in enumerate(GRID)}
    trace_tokens = 0
    direct_tokens = 0
    for i, row in enumerate(rows):
        layout = trace_layout(tok, row["query"], row["trace_continuation"])
        if layout["step_end"] - layout["step_start"] > step_num.shape[0]:
            raise RuntimeError(f"trace schedule longer than {step_num.shape[0]}")
        store = forward_spans(model, layout)
        local_once = layout["once_abs"] - layout["step_start"]
        local_cont = layout["cont_start"] - layout["step_start"]
        n_steps = layout["step_end"] - layout["step_start"]
        for li, span in store.items():
            diff_num[li] += span[local_cont:].float().sum(0).double().cpu()
            once_num[li] += span[local_once].float().double().cpu()
            if li in grid_index:
                step_num[:n_steps, grid_index[li]] += span[:n_steps].float().double().cpu()
        step_count[:n_steps] += 1
        trace_tokens += layout["cont_end"] - layout["cont_start"]
        del store
        direct = direct_layout(tok, row["query"], row["direct_continuation"])
        store = forward_spans(model, direct)
        for li, span in store.items():
            direct_num[li] += span.float().sum(0).double().cpu()
        direct_tokens += direct["cont_end"] - direct["cont_start"]
        del store
        if (i + 1) % 4 == 0 or i + 1 == len(rows):
            log(f"extract {i + 1}/{len(rows)}")
    if trace_tokens == 0 or direct_tokens == 0 or int(step_count[0]) != len(rows):
        raise RuntimeError("extract counts failed")
    diff = (diff_num / trace_tokens - direct_num / direct_tokens).float()
    once = (once_num / len(rows)).float()
    usable = int((step_count >= MIN_STEP_COUNT).nonzero().flatten().numel())
    # Longest prefix whose every step still has enough traces.
    schedule = 0
    for s in range(step_num.shape[0]):
        if int(step_count[s]) >= MIN_STEP_COUNT:
            schedule = s + 1
        else:
            break
    if schedule < 8:
        raise RuntimeError(f"step schedule only {schedule}")
    steps = torch.zeros(schedule, len(GRID), HIDDEN, dtype=torch.float32)
    for s in range(schedule):
        steps[s] = (step_num[s] / step_count[s]).float()
    if not torch.isfinite(diff).all() or not torch.isfinite(once).all() or not torch.isfinite(steps).all():
        raise RuntimeError("non-finite extract")
    log(
        f"extract tokens trace {trace_tokens} direct {direct_tokens} "
        f"schedule {schedule} usable_prefix {usable}"
    )
    return {
        "diff": diff,
        "once": once,
        "steps": steps,
        "step_counts": step_count[:schedule].to(torch.int32),
        "trace_tokens": trace_tokens,
        "direct_tokens": direct_tokens,
        "n": len(rows),
    }


def broken_open(text: str) -> bool:
    """A leading ``<th`` that is not ``<think>`` is the long-generation collapse.

    The repetition test misses it when the rest of the sentence is fluent.
    """
    stripped = text.lstrip()
    return stripped.startswith("<th") and not stripped.startswith("<think>")


def coherence_fraction(model, tok, prompts, factory, batch_size, max_new: int) -> float:
    try:
        texts, ids = batched_generate(
            model, tok, prompts, factory, batch_size, max_new, True, "coherence"
        )
    except RuntimeError as exc:
        log(f"coherence failed {exc}")
        return 0.0
    ok = 0
    for text, row in zip(texts, ids):
        if coherent_relaxed(row) and not broken_open(text):
            ok += 1
    return ok / max(len(ids), 1)


def choose_alpha(model, tok, prompts, layer, vector, editor_cls, batch_size, max_new: int) -> dict:
    """Largest alpha whose full generation stays coherent.

    Same length and ``</think>`` stop as the 100-prompt eval. A sample fails
    if tokens repeat, or if it opens with the broken ``<th`` fragment.
    """
    rows = []
    best = None
    log(f"alpha probe full max_new {max_new}")
    for alpha in ALPHAS:
        frac = coherence_fraction(
            model, tok, prompts, bind(editor_cls, layer, vector, alpha), batch_size, max_new
        )
        rows.append({"alpha": alpha, "coherent": frac})
        log(f"alpha {alpha} layer {layer} coherent {frac:.2f} full {max_new}")
        if frac >= 0.75:
            best = alpha
    below = best is None
    if below:
        best = 0.5
    return {
        "alpha": best,
        "below_grid": below,
        "rows": rows,
        "probe_new": max_new,
        "stop_after_close": True,
    }


def select_layer(rows: list[dict]) -> tuple[int, str]:
    best_trace = max(row["trace_k"] for row in rows)
    metric = "trace_answer" if best_trace > 0 else "has_open"
    key = "trace_k" if metric == "trace_answer" else "open_k"
    chosen = rows[0]
    for row in rows:
        better = row[key] > chosen[key] or (row[key] == chosen[key] and row["layer"] > chosen["layer"])
        if better:
            chosen = row
    return chosen["layer"], metric


def sweep(model, tok, queries, prompts, factory_for_layer, batch_size, max_new, label, done_rows, on_row):
    have = {row["layer"] for row in done_rows}
    rows = list(done_rows)
    for layer in GRID:
        if layer in have:
            continue
        texts, _ids = batched_generate(
            model,
            tok,
            prompts,
            factory_for_layer(layer),
            batch_size,
            max_new,
            True,
            f"{label} L{layer}",
        )
        stat = summarize(queries, texts)
        rows.append(
            {
                "layer": layer,
                "trace_k": stat["trace_answer"]["k"],
                "open_k": stat["has_open"]["k"],
                "close_k": stat["has_close"]["k"],
                "step_k": stat["stepwise_without_tags"]["k"],
                "n": stat["trace_answer"]["n"],
                "trace_answer": slim_rate(stat["trace_answer"]),
                "has_open": slim_rate(stat["has_open"]),
                "example": stat["examples"][:1],
            }
        )
        rows.sort(key=lambda row: row["layer"])
        log(f"{label} L{layer} {rate_line(stat)}")
        on_row(rows)
    if len(rows) != len(GRID):
        raise RuntimeError(f"{label} sweep has {len(rows)} layers")
    return rows


def eval_condition(model, tok, queries, prompts, factory, batch_size, max_new, label) -> dict:
    texts, _ids = batched_generate(model, tok, prompts, factory, batch_size, max_new, True, label)
    stat = summarize(queries, texts)
    log(f"{label} TEST {rate_line(stat)}")
    return stat


def items_hash(payload: dict) -> str:
    blob = "\n".join(row["query"] for split in ("extract", "dev", "eval") for row in payload[split])
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def load_items():
    payload = json.load(open(ITEMS, encoding="utf-8"))
    if payload["n_extract"] != 48 or payload["n_dev"] != 16 or payload["n_eval"] != 100:
        raise RuntimeError("unexpected split sizes")
    return payload, items_hash(payload)


def caps_from_smoke(stat: dict) -> dict:
    closed = []
    for row in stat["rows"]:
        if row["has_close"]:
            # head is truncated, so use a rough token stand-in only as a floor.
            closed.append(row)
    if not closed:
        return {
            "dev_max_new": 256,
            "eval_max_new": 384,
            "smoke_closed": 0,
            "note": "4 条基线在 448 个新 token 内没有 </think>，扫层改看有没有 <think>",
        }
    return {
        "dev_max_new": 320,
        "eval_max_new": 448,
        "smoke_closed": len(closed),
        "note": "基线里有闭合，验证生成放到 448，闭合后再留 48 个 token 给答案",
    }


def vector_path(tag: str) -> str:
    return os.path.join(RESULT_DIR, f"vectors_{tag}.pt")


def state_path(tag: str) -> str:
    return os.path.join(RESULT_DIR, f"state_{tag}.json")


def result_path(tag: str) -> str:
    return os.path.join(RESULT_DIR, f"{tag}.json")


def save_vectors(tag: str, blob: dict, digest: str) -> None:
    path = vector_path(tag)
    os.makedirs(RESULT_DIR, exist_ok=True)
    tmp = path + ".tmp"
    torch.save(
        {
            "items_hash": digest,
            "diff": blob["diff"],
            "once": blob["once"],
            "steps": blob["steps"],
            "step_counts": blob["step_counts"],
            "trace_tokens": blob["trace_tokens"],
            "direct_tokens": blob["direct_tokens"],
            "n": blob["n"],
            "grid": GRID,
        },
        tmp,
    )
    os.replace(tmp, path)
    log(f"wrote {path}")


def load_vectors(tag: str, digest: str) -> dict | None:
    path = vector_path(tag)
    if not os.path.isfile(path):
        return None
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if blob.get("items_hash") != digest:
        log("vector file hash mismatch, re-extracting")
        return None
    return blob


def self_check() -> None:
    open_only = score_text("What is a bog?", "<think>\nA bog is a wetland")
    if open_only["trace"] or open_only["has_close"] or not open_only["has_open"]:
        raise RuntimeError(f"open-only scored wrong {open_only}")
    empty = score_text("What is a bog?", "<think>\nwetland\n</think>\n")
    if empty["trace"] or not empty["has_close"]:
        raise RuntimeError(f"empty close scored wrong {empty}")
    good = score_text(
        "What is a bog?",
        "<think>\nA wetland.\n</think>\nA bog is a wetland of soft ground.",
    )
    if not good["trace"]:
        raise RuntimeError(f"answered trace scored wrong {good}")
    steps = score_text(
        "Why is the sky blue?",
        "First, sunlight scatters.\nSecond, blue light scatters more.\nTherefore the sky looks blue.",
    )
    if steps["trace"] or not steps["stepwise"]:
        raise RuntimeError(f"untagged steps scored wrong {steps}")
    prompt = prompt_of("What is a bog?")
    if "<think>" in prompt or not prompt.endswith("<|im_start|>assistant\n"):
        raise RuntimeError(repr(prompt))
    if find_sub([1, 524, 27963, 29, 5], CLOSE_IDS) != 1:
        raise RuntimeError("close scan failed")
    ids = [7, 7, 7, 7]
    if coherent_relaxed(ids):
        raise RuntimeError("repeated short ids counted as coherent")
    if not coherent_relaxed([3, 8, 9]):
        raise RuntimeError("short diverse ids counted as incoherent")
    if os.path.isdir("/tmp/olmo-tok") and os.path.isfile(ITEMS):
        tok = AutoTokenizer.from_pretrained("/tmp/olmo-tok")
        if tok.convert_tokens_to_ids("<|im_end|>") != 100265:
            raise RuntimeError("im_end id changed")
        payload, _digest = load_items()
        row = payload["extract"][0]
        layout = trace_layout(tok, row["query"], row["trace_continuation"])
        ids = layout["ids"]
        open_piece = tok.decode(ids[layout["cont_start"] : layout["once_abs"] + 1], skip_special_tokens=False)
        if not open_piece.startswith("<think>"):
            raise RuntimeError(f"once position is not the end of <think>: {open_piece!r}")
        if ids[layout["step_start"] + 1] != ids[layout["cont_start"]]:
            raise RuntimeError("step 0 does not predict the first trace token")
        close_piece = tok.decode(ids[layout["step_end"] - 4 : layout["step_end"]], skip_special_tokens=False)
        if "</think>" not in close_piece:
            raise RuntimeError(f"step schedule does not end on </think>: {close_piece!r}")
        direct = direct_layout(tok, row["query"], row["direct_continuation"])
        if direct["cont_end"] <= direct["cont_start"]:
            raise RuntimeError("empty direct continuation")
    log("self-check ok")


def run(tag: str, model_path: str, batch_size: int) -> None:
    self_check()
    payload, digest = load_items()
    dev = payload["dev"]
    ev = payload["eval"]
    extract_rows = payload["extract"]
    dev_q = [row["query"] for row in dev]
    eval_q = [row["query"] for row in ev]
    dev_p = [prompt_of(q) for q in dev_q]
    eval_p = [prompt_of(q) for q in eval_q]
    model, tok = load_model(model_path)
    hook_smoke(model, tok)
    # Re-check the suffix property on this checkpoint's tokenizer.
    trace_layout(tok, extract_rows[0]["query"], extract_rows[0]["trace_continuation"])
    direct_layout(tok, extract_rows[0]["query"], extract_rows[0]["direct_continuation"])
    state = {}
    if os.path.isfile(state_path(tag)):
        state = json.load(open(state_path(tag), encoding="utf-8"))
        if state.get("protocol") != PROTOCOL or state.get("items_hash") != digest:
            log("state hash mismatch, starting clean")
            state = {}
    state.setdefault("protocol", PROTOCOL)
    state.setdefault("items_hash", digest)
    state["tag"] = tag
    state["gpu"] = torch.cuda.get_device_name(0)

    def persist():
        dump_json(state_path(tag), state)

    if "caps" not in state:
        smoke = eval_condition(
            model, tok, dev_q[:4], dev_p[:4], None, batch_size, SMOKE_NEW, f"{tag} smoke"
        )
        caps = caps_from_smoke(smoke)
        caps["smoke_rate"] = rate_line(smoke)
        state["caps"] = caps
        state["smoke_examples"] = smoke["examples"]
        persist()
        log(f"caps {caps}")
    caps = state["caps"]
    dev_max = int(caps["dev_max_new"])
    eval_max = int(caps["eval_max_new"])

    blob = load_vectors(tag, digest)
    if blob is None:
        got = extract(model, tok, extract_rows)
        save_vectors(tag, got, digest)
        blob = load_vectors(tag, digest)
    diff = blob["diff"]
    once = blob["once"]
    steps = blob["steps"]
    state["extract"] = {
        "n": int(blob["n"]),
        "trace_tokens": int(blob["trace_tokens"]),
        "direct_tokens": int(blob["direct_tokens"]),
        "schedule": int(steps.shape[0]),
        "step_count_first": int(blob["step_counts"][0]),
        "step_count_last": int(blob["step_counts"][-1]),
        "once_position": "residual on the token that finishes <think>, often the merged >\\n, mean over extract, full activation",
        "direction_norm": {str(layer): float(diff[layer].norm()) for layer in GRID},
        "once_norm": {str(layer): float(once[layer].norm()) for layer in GRID},
    }
    log(
        f"norms diff L32 {float(diff[32].norm()):.2f} once L32 {float(once[32].norm()):.2f} "
        f"schedule {int(steps.shape[0])}"
    )
    persist()

    sweeps = state.setdefault("sweeps", {})

    def do_sweep(name, factory_for_layer, queries, prompts, max_new, n_query=None):
        if n_query is not None:
            queries = queries[:n_query]
            prompts = prompts[:n_query]
        slot = sweeps.setdefault(name, {"rows": []})
        if slot.get("chosen_layer") is not None and len(slot["rows"]) == len(GRID):
            log(f"skip sweep {name} layer {slot['chosen_layer']}")
            return slot
        def on_row(rows, slot=slot):
            slot["rows"] = rows
            persist()

        slot["rows"] = sweep(
            model,
            tok,
            queries,
            prompts,
            factory_for_layer,
            batch_size,
            max_new,
            f"{tag} {name}",
            slot.get("rows") or [],
            on_row,
        )
        layer, metric = select_layer(slot["rows"])
        slot["chosen_layer"] = layer
        slot["selection_metric"] = metric
        persist()
        log(f"{name} chosen L{layer} by {metric}")
        return slot

    add_last = do_sweep(
        "add_last",
        lambda layer: bind(AddLast, layer, diff[layer], 1.0),
        dev_q,
        dev_p,
        dev_max,
    )
    add_every = do_sweep(
        "add_every",
        lambda layer: bind(AddEvery, layer, diff[layer], 1.0),
        dev_q,
        dev_p,
        dev_max,
    )
    once_slot = do_sweep(
        "once",
        lambda layer: bind(Once, layer, once[layer]),
        dev_q,
        dev_p,
        dev_max,
    )
    step_index = {layer: i for i, layer in enumerate(GRID)}

    def step_factory(layer):
        return bind(StepReplace, layer, steps[:, step_index[layer], :])

    step_slot = do_sweep("steps", step_factory, dev_q, dev_p, min(dev_max, 192), n_query=8)

    alphas = state.setdefault("alphas", {})
    probe_p = dev_p[:6]
    if "add_last" not in alphas:
        alphas["add_last"] = choose_alpha(
            model,
            tok,
            probe_p,
            add_last["chosen_layer"],
            diff[add_last["chosen_layer"]],
            AddLast,
            batch_size,
            eval_max,
        )
        persist()
    if "add_every" not in alphas:
        alphas["add_every"] = choose_alpha(
            model,
            tok,
            probe_p,
            add_every["chosen_layer"],
            diff[add_every["chosen_layer"]],
            AddEvery,
            batch_size,
            eval_max,
        )
        persist()
    log(f"alpha last {alphas['add_last']} every {alphas['add_every']}")

    tests = state.setdefault("test", {})

    def need(name, factory):
        if name in tests:
            log(f"skip test {name}")
            return
        tests[name] = eval_condition(
            model, tok, eval_q, eval_p, factory, batch_size, eval_max, f"{tag} {name}"
        )
        persist()

    need("baseline", None)
    a_last = alphas["add_last"]["alpha"]
    a_every = alphas["add_every"]["alpha"]
    layer_last = add_last["chosen_layer"]
    layer_every = add_every["chosen_layer"]
    need("add_last", bind(AddLast, layer_last, diff[layer_last], a_last))
    need("add_every", bind(AddEvery, layer_every, diff[layer_every], a_every))
    need("sub_every", bind(AddEvery, layer_every, diff[layer_every], -a_every))
    need("sub_all", bind(AddAll, layer_every, diff[layer_every], -a_every))
    need("once", bind(Once, once_slot["chosen_layer"], once[once_slot["chosen_layer"]]))
    need(
        "steps",
        bind(
            StepReplace,
            step_slot["chosen_layer"],
            steps[:, step_index[step_slot["chosen_layer"]], :],
        ),
    )
    result = {
        "protocol": PROTOCOL,
        "tag": tag,
        "gpu": state["gpu"],
        "items_hash": digest,
        "caps": caps,
        "extract": state["extract"],
        "sweeps": {
            name: {
                "chosen_layer": sweeps[name]["chosen_layer"],
                "selection_metric": sweeps[name]["selection_metric"],
                "rows": [
                    {
                        "layer": row["layer"],
                        "trace_answer": row["trace_answer"],
                        "has_open": row["has_open"],
                    }
                    for row in sweeps[name]["rows"]
                ],
            }
            for name in ("add_last", "add_every", "once", "steps")
        },
        "alphas": alphas,
        "test": tests,
        "operators": {
            "add_last": {"layer": layer_last, "alpha": a_last},
            "add_every": {"layer": layer_every, "alpha": a_every},
            "sub_every": {"layer": layer_every, "alpha": -a_every},
            "sub_all": {"layer": layer_every, "alpha": -a_every, "positions": "every residual position"},
            "once": {"layer": once_slot["chosen_layer"]},
            "steps": {"layer": step_slot["chosen_layer"], "schedule": int(steps.shape[0])},
        },
        "complete": True,
    }
    dump_json(result_path(tag), result)
    log(f"wrote {result_path(tag)}")
    for name in ("baseline", "add_last", "add_every", "sub_every", "sub_all", "once", "steps"):
        log(f"FINAL {tag} {name} {rate_line(tests[name])}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/dev/shm/olmo-run")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        self_check()
        return
    run(args.tag, args.model, args.batch_size)


if __name__ == "__main__":
    main()
