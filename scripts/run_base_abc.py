#!/usr/bin/env python3
"""Self-extracted steering on one Olmo-3 checkpoint.

a  english-french   Hendel 2023 task vector (replace last-token residual)
b  self-verification  mean-diff of intermediate states, correct vs incorrect GSM8K chains
c  backtracking       mean-diff of states just before annotated backtracking (Venhoff spans)

Vectors are saved per layer so a later checkpoint can measure cross-stage transfer
without re-extracting this model.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
import traceback
import urllib.request
from contextlib import contextmanager

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

SEED = 41
N_LAYERS_EXPECTED = 64
HIDDEN = 5120
XAI_KEY_PATH = "/root/.xai_api_key"
JUDGE_MODEL = "grok-4.20-0309-non-reasoning"
BASE_A_VEC = "/workspace/data/a_icl/results/english_french_task_vector_base.pt"
BASE_B_VEC = "/workspace/data/b_self_verification/results/selfver_direction_base.pt"
BASE_C_VEC = "/workspace/data/c_backtracking/results/backtrack_direction_base.pt"
BASE_B_LAYER = 7
BASE_C_LAYER = 61
CONTEXT = {"model_dir": "", "model_name": "", "tag": "base"}

VER_RE = re.compile(
    r"\b(let me (check|verify|recalculate|recompute)|double[- ]check|recheck|"
    r"wait|hold on|i made a mistake|let me try again|"
    r"checking (my|the) (work|answer|calculation)|is that (right|correct))\b",
    re.I,
)
BT_RE = re.compile(
    r"\b(wait|hold on|alternatively|on second thought|let me reconsider|"
    r"scratch that|go back|i was wrong|another approach|try a different|"
    r"let me start over|actually,? let me)\b",
    re.I,
)
SPAN_RE = re.compile(r'\["([a-z0-9\-]+)"\](.*?)\["end-section"\]', re.S)
NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")
HASH_RE = re.compile(r"####\s*\$?(-?\d[\d,]*(?:\.\d+)?)")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def load_model(path: str):
    log(f"loading tokenizer and model from {path}")
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        path,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    )
    model.eval()
    model.generation_config.pad_token_id = tok.pad_token_id
    # Think checkpoints stop on <|im_end|> as well as end-of-text. Do not collapse that list.
    n_layers = model.config.num_hidden_layers
    hidden = model.config.hidden_size
    if n_layers != N_LAYERS_EXPECTED or hidden != HIDDEN:
        log(f"unexpected shape layers={n_layers} hidden={hidden}")
    ids = tok("Hello", return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
    with torch.inference_mode():
        logits = model(ids).logits
    log(f"smoke ok logits {tuple(logits.shape)} std {logits.float().std().item():.3f}")
    return model, tok


def layers_of(model):
    return model.model.layers


def wants_chat(tok, tag: str) -> bool:
    return tag != "base" and bool(getattr(tok, "chat_template", None))


def as_user(tok, content: str, chat: bool) -> str:
    if not chat:
        return content
    return tok.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
    )


def effect_ratio(transferred, self_score, baseline):
    denom = self_score - baseline
    if abs(denom) < 1e-3:
        return None
    return (transferred - baseline) / denom


def load_matrix(path: str, key: str) -> torch.Tensor:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    mat = obj[key].float()
    if mat.ndim != 2 or mat.shape[1] != HIDDEN:
        raise RuntimeError(f"bad vector {path} {key} {tuple(mat.shape)}")
    return mat


@contextmanager
def steer(model, layer_idx: int, vector: torch.Tensor | None, alpha: float, mode: str):
    if vector is None or alpha == 0.0 and mode == "add":
        yield
        return
    layer = layers_of(model)[layer_idx]
    vec = vector.detach()

    def hook(_mod, _inp, out):
        t = out[0] if isinstance(out, tuple) else out
        vv = vec.to(device=t.device, dtype=t.dtype)
        if mode == "add":
            t2 = t + (alpha * vv).view(1, 1, -1)
        elif mode == "replace_last":
            t2 = t.clone()
            t2[:, -1, :] = vv
        else:
            raise ValueError(mode)
        if isinstance(out, tuple):
            return (t2,) + out[1:]
        return t2

    handle = layer.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def encode_left(tok, texts: list[str]):
    """Left-pad and let the model number positions over the padded length.

    This is the Sep 23-26 protocol. In bf16 a left pad shifts RoPE relative to
    an unpadded forward, so a batch of short '{query} :' prompts is not the
    same computation as one prompt at a time. b and c do not use this helper:
    they forward one sequence at a time. See run_pair_patch.left_position_ids.
    """
    tok.padding_side = "left"
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
    return enc["input_ids"], enc["attention_mask"]


def first_token_pred(tok, token_id: int) -> str:
    return tok.decode([int(token_id)], skip_special_tokens=True).strip().lower()


def batched_argmax(model, tok, prompts: list[str], layer_idx, vector, mode, batch_size: int):
    preds = []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        ids, mask = encode_left(tok, batch)
        ids = ids.to(model.device)
        mask = mask.to(model.device)
        with torch.inference_mode(), steer(model, layer_idx, vector, 1.0, mode):
            logits = model(input_ids=ids, attention_mask=mask).logits[:, -1, :]
        pred_ids = logits.argmax(dim=-1).tolist()
        preds.extend(first_token_pred(tok, j) for j in pred_ids)
    return preds


def accuracy_from_preds(pairs, preds):
    n = min(len(pairs), len(preds))
    hit = 0
    rows = []
    for (inp, gold), pred in zip(pairs[:n], preds[:n]):
        ok = pred == gold.strip().lower()
        hit += int(ok)
        rows.append({"input": inp, "gold": gold, "pred": pred})
    return (hit / n if n else 0.0), n, rows


def pack_eval(pairs, preds, k_examples: int = 8):
    acc, n, rows = accuracy_from_preds(pairs, preds)
    return {"accuracy": acc, "n": n, "examples": rows[:k_examples]}


def is_single_output(tok, text: str) -> bool:
    if not isinstance(text, str):
        return False
    s = text.strip()
    if not s or len(s) > 40 or any(c in s for c in "\n\t"):
        return False
    ids = tok.encode(" " + s, add_special_tokens=False)
    if len(ids) != 1:
        return False
    return tok.decode(ids).strip().lower() == s.lower()


def hendel_prompt(demos: list[tuple[str, str]], query: str) -> str:
    lines = [f"{x} : {y}" for x, y in demos]
    lines.append(f"{query} :")
    return "\n".join(lines)


def collect_last_mean(model, tok, prompts: list[str], batch_size: int = 4) -> torch.Tensor:
    n_layers = model.config.num_hidden_layers
    hidden = model.config.hidden_size
    acc = torch.zeros(n_layers, hidden, dtype=torch.float64)
    seen = 0
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        ids, mask = encode_left(tok, batch)
        ids = ids.to(model.device)
        mask = mask.to(model.device)
        bucket: dict[int, torch.Tensor] = {}
        handles = []

        def make(li):
            def hook(_m, _i, out):
                h = out[0] if isinstance(out, tuple) else out
                bucket[li] = h[:, -1, :].detach().float().cpu()

            return hook

        for li, layer in enumerate(layers_of(model)):
            handles.append(layer.register_forward_hook(make(li)))
        try:
            with torch.inference_mode():
                model(input_ids=ids, attention_mask=mask)
        finally:
            for h in handles:
                h.remove()
        if len(bucket) != n_layers:
            raise RuntimeError(f"captured {len(bucket)} layers, expected {n_layers}")
        for li in range(n_layers):
            acc[li] += bucket[li].sum(dim=0).double()
        seen += len(batch)
        if seen % 40 == 0 or seen == len(prompts):
            log(f"  mean collect {seen}/{len(prompts)}")
    return (acc / seen).float()


def sample_demos(pool, rng, k, banned_inputs: set[str]):
    choices = [p for p in pool if p[0] not in banned_inputs]
    if len(choices) < k:
        choices = list(pool)
    return rng.sample(choices, k)


def label_shuffle(demos, rng):
    ys = [y for _, y in demos]
    # Resample until the mapping actually changes when that is possible.
    for _ in range(6):
        perm = ys[:]
        rng.shuffle(perm)
        if perm != ys or len(set(ys)) == 1:
            break
    return [(x, y2) for (x, _), y2 in zip(demos, perm)]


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


class StopAfterThink(StoppingCriteria):
    """Stop `extra` tokens after the generated text contains a closed think tag."""

    def __init__(self, tok, prompt_len: int, extra: int = 48):
        self.tok = tok
        self.prompt_len = prompt_len
        self.extra = extra
        self.hit_at = None

    def __call__(self, input_ids, scores, **kwargs):
        row = input_ids[0]
        if self.hit_at is None and row.shape[0] > self.prompt_len + 8:
            tail = self.tok.decode(row[-16:].tolist(), skip_special_tokens=False)
            if "</think>" in tail:
                self.hit_at = int(row.shape[0])
        stop = self.hit_at is not None and int(row.shape[0]) >= self.hit_at + self.extra
        return torch.full((input_ids.shape[0],), stop, device=input_ids.device, dtype=torch.bool)


@torch.inference_mode()
def generate_one(
    model, tok, prompt: str, layer_idx, vector, alpha, mode, max_new: int, sample: bool, stop_think: bool = False, temperature: float = 0.7,
):
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
    prompt_len = ids.shape[1]
    gen_kwargs = dict(
        max_new_tokens=max_new,
        do_sample=sample,
        pad_token_id=tok.pad_token_id,
        eos_token_id=model.generation_config.eos_token_id or tok.eos_token_id,
        use_cache=True,
    )
    if stop_think:
        gen_kwargs["stopping_criteria"] = StoppingCriteriaList([StopAfterThink(tok, prompt_len)])
    if sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = 0.95
    with steer(model, layer_idx if vector is not None else 0, vector, alpha if mode == "add" else 1.0, mode if vector is not None else "add"):
        # mode "add" with vector None is a no-op via the context manager when we pass alpha logic.
        if vector is None:
            out = model.generate(ids, **gen_kwargs)
        else:
            out = model.generate(ids, **gen_kwargs)
    new_ids = out[0, prompt_len:].tolist()
    eos = model.generation_config.eos_token_id or tok.eos_token_id
    eos_set = set(eos if isinstance(eos, (list, tuple)) else [eos])
    while new_ids and new_ids[-1] in eos_set:
        new_ids = new_ids[:-1]
    text = tok.decode(new_ids, skip_special_tokens=True)
    return text, new_ids


def generate_batch_texts(
    model, tok, prompts, layer_idx, vector, alpha, mode, max_new, sample=False, stop_think=False, temperature=0.7
):
    texts, id_lists = [], []
    t0 = time.time()
    ntok = 0
    for i, p in enumerate(prompts):
        text, ids = generate_one(
            model, tok, p, layer_idx, vector, alpha, mode, max_new, sample, stop_think=stop_think, temperature=temperature,
        )
        texts.append(text)
        id_lists.append(ids)
        ntok += len(ids)
        if (i + 1) % 4 == 0 or i + 1 == len(prompts):
            dt = time.time() - t0
            rate = ntok / dt if dt > 0 else 0
            log(f"  gen {i+1}/{len(prompts)} ({rate:.1f} tok/s)")
    return texts, id_lists


def coherence_fraction(model, tok, prompts, layer_idx, vector, alpha, max_new=48) -> float:
    try:
        _texts, ids = generate_batch_texts(
            model, tok, prompts, layer_idx, vector, alpha, "add", max_new, sample=False
        )
    except RuntimeError as exc:
        log(f"  coherence forward failed ({exc})")
        return 0.0
    if not ids:
        return 0.0
    return sum(coherent_ids(x) for x in ids) / len(ids)


def binary_search_alpha(model, tok, prompts, layer_idx, vector, max_new: int = 48) -> float:
    """Largest alpha (on the raw difference vector) whose generations stay coherent."""
    probe = prompts[:6]
    if not probe:
        return 0.0

    def ok(a: float) -> bool:
        if a == 0:
            return True
        frac = coherence_fraction(model, tok, probe, layer_idx, vector, a, max_new=max_new)
        log(f"  coherence alpha={a:.3f} frac={frac:.2f}")
        return frac >= 0.75

    if not ok(0.25):
        return 0.0
    lo, hi = 0.0, 0.25
    while ok(hi) and hi < 8.0:
        lo = hi
        hi = min(8.0, hi * 2)
    for _ in range(4):
        mid = (lo + hi) / 2
        if ok(mid):
            lo = mid
        else:
            hi = mid
    return lo


def roc_auc(pos_scores, neg_scores) -> float | None:
    p = torch.as_tensor(pos_scores, dtype=torch.float32).flatten()
    n = torch.as_tensor(neg_scores, dtype=torch.float32).flatten()
    if p.numel() == 0 or n.numel() == 0:
        return None
    if p.numel() > 2500:
        p = p[torch.randperm(p.numel())[:2500]]
    if n.numel() > 2500:
        n = n[torch.randperm(n.numel())[:2500]]
    diff = p[:, None] - n[None, :]
    auc = (diff > 0).float().mean() + 0.5 * (diff == 0).float().mean()
    return float(auc)


def grok_score(text: str, kind: str) -> int | None:
    if not os.path.exists(XAI_KEY_PATH):
        return None
    key = open(XAI_KEY_PATH).read().strip()
    if kind == "self_verification":
        question = (
            "Does this solution show self-verification? "
            "Score 1 only if the writer explicitly checks a calculation, revises an earlier step, "
            "or says they are verifying. Ordinary step-by-step arithmetic with no check is 0. "
            'Reply JSON only: {"score": 0 or 1}.'
        )
    else:
        question = (
            "Does this text show backtracking? "
            "Score 1 only if the writer abandons the current approach and switches strategy, "
            "or explicitly restarts. A hedge with no change of approach is 0. "
            'Reply JSON only: {"score": 0 or 1}.'
        )
    body = {
        "model": JUDGE_MODEL,
        "temperature": 0,
        "messages": [
            {"role": "user", "content": question + "\n\nTEXT:\n" + text[:2500]},
        ],
    }
    req = urllib.request.Request(
        "https://api.x.ai/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            data = json.load(resp)
        content = data["choices"][0]["message"]["content"]
        match = re.search(r"\{.*\}", content, re.S)
        if not match:
            return None
        score = json.loads(match.group(0)).get("score")
        if score in (0, 1, 0.0, 1.0, "0", "1"):
            return int(score)
    except Exception as exc:  # noqa: BLE001
        log(f"  judge error {type(exc).__name__}: {exc}")
    return None


def judge_many(texts: list[str], kind: str, limit: int = 6) -> dict:
    scores = []
    for text in texts[:limit]:
        scores.append(grok_score(text, kind))
        time.sleep(0.2)
    valid = [s for s in scores if s is not None]
    return {
        "n": len(valid),
        "mean": (sum(valid) / len(valid) if valid else None),
        "scores": scores,
    }


def _number_in(text: str) -> str | None:
    hashes = HASH_RE.findall(text or "")
    if hashes:
        return hashes[-1].replace(",", "")
    nums = NUM_RE.findall(text or "")
    if not nums:
        return None
    return nums[-1].replace(",", "")


BOXED_RE = re.compile(r"\\boxed\{([^{}]*)\}")


def final_number(text: str) -> str | None:
    """Prefer an explicit boxed answer, otherwise the last number inside the think block.

    The written answer after </think> is often truncated by the early stop, so the
    number that matters is the one the model settled on before closing the think tag.
    """
    body = text or ""
    boxed = BOXED_RE.findall(body)
    if boxed:
        number = _number_in(boxed[-1])
        if number is not None:
            return number
    if "</think>" in body:
        number = _number_in(body.split("</think>")[0])
        if number is not None:
            return number
    return _number_in(body)


def make_incorrect_copy(tok, row):
    """Flip the settled answer so a correct think-trace becomes a negative example."""
    text = row.get("text") or ""
    pred = row.get("pred")
    if not text or not pred or "</think>" not in text:
        return None
    try:
        wrong = str(int(round(float(pred))) + 17)
    except ValueError:
        return None
    if wrong == str(pred):
        return None
    head, sep, tail = text.partition("</think>")
    idx = head.rfind(str(pred))
    if idx < 0:
        return None
    head = head[:idx] + wrong + head[idx + len(str(pred)) :]
    head = head.replace("\\boxed{" + str(pred) + "}", "\\boxed{" + wrong + "}")
    head += f"\nWait, checking again, the result is {wrong}.\n"
    new_text = head + sep + tail
    return {
        "question": row["question"],
        "gold": row["gold"],
        "pred": wrong,
        "correct": False,
        "text": new_text,
        "ids": tok.encode(new_text, add_special_tokens=False),
        "prompt": row["prompt"],
        "synthetic": True,
    }


def num_eq(a, b) -> bool:
    if a is None or b is None:
        return False
    try:
        return abs(float(a) - float(b)) < 1e-3
    except ValueError:
        return False


def keyword_rate(texts: list[str], pattern: re.Pattern) -> dict:
    if not texts:
        return {"any_hit_rate": 0.0, "n": 0}
    hits = [1 if pattern.search(t or "") else 0 for t in texts]
    return {"any_hit_rate": sum(hits) / len(hits), "n": len(hits), "hits": hits}


def dump_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    log(f"wrote {path}")


# ---------------------------------------------------------------------------
# a. English-French task vector
# ---------------------------------------------------------------------------

def run_a(model, tok, tag: str, task: str = "english-french", data_path: str | None = None) -> None:
    slug = task.replace("-", "_")
    path = data_path or f"/workspace/data/a_icl/todd/{task}.json"
    log(f"=== a {task} task vector ===")
    raw = json.load(open(path))
    pairs = []
    for row in raw:
        inp = str(row["input"]).strip()
        out = str(row["output"]).strip()
        if not inp or "\n" in inp:
            continue
        if inp.lower() == out.lower():
            continue
        if is_single_output(tok, out):
            pairs.append((inp, out))
    rng = random.Random(SEED)
    rng.shuffle(pairs)
    if len(pairs) >= 600:
        test, dev, pool = pairs[:400], pairs[400:500], pairs[500:]
    elif len(pairs) >= 160:
        pool, dev = pairs[:50], pairs[50:90]
        test = pairs[90:]
    else:
        raise RuntimeError(f"{task}: only {len(pairs)} single-token pairs")
    if len(pool) < 8 or len(test) < 40:
        raise RuntimeError(f"{task}: split too small test={len(test)} pool={len(pool)}")
    n_extract = 100 if len(pool) >= 30 else 60
    log(f"pairs {len(pairs)} test {len(test)} dev {len(dev)} pool {len(pool)} extract {n_extract}")

    split_path = f"/workspace/data/a_icl/{slug}_split.json"
    dump_json(
        split_path,
        {
            "seed": SEED,
            "task": task,
            "test": [{"input": a, "output": b} for a, b in test],
            "dev": [{"input": a, "output": b} for a, b in dev],
            "pool": [{"input": a, "output": b} for a, b in pool],
        },
    )

    # Template check: last token must be the colon.
    demo_probe = hendel_prompt(pool[:5], dev[0][0])
    last = tok.encode(demo_probe, add_special_tokens=False)[-1]
    last_str = tok.decode([last])
    log(f"template last token {last_str!r}")
    if ":" not in last_str:
        raise RuntimeError(f"prompt does not end on colon token, got {last_str!r}")

    extract_rng = random.Random(SEED + 1)
    task_prompts, shuf_prompts = [], []
    for i in range(n_extract):
        q, _y = pool[i % len(pool)]
        demos = sample_demos(pool, extract_rng, 5, {q})
        task_prompts.append(hendel_prompt(demos, q))
        task_prompts_ok = task_prompts[-1]
        shuf_prompts.append(hendel_prompt(label_shuffle(demos, extract_rng), q))
    del task_prompts_ok
    log("extracting task mean")
    task_mean = collect_last_mean(model, tok, task_prompts, batch_size=4)
    log("extracting label-shuffled mean")
    shuf_mean = collect_last_mean(model, tok, shuf_prompts, batch_size=4)
    cos = torch.nn.functional.cosine_similarity(task_mean, shuf_mean, dim=-1)
    log(f"task/shuffled cosine layer0 {cos[0]:.3f} layer19 {cos[19]:.3f} layer32 {cos[32]:.3f}")

    vec_path = f"/workspace/data/a_icl/results/{slug}_task_vector_{tag}.pt"
    torch.save(
        {
            "task": task_mean,
            "shuffled": shuf_mean,
            "n_shot": 5,
            "n_extract": n_extract,
            "task_name": task,
        },
        vec_path,
    )
    log(f"wrote {vec_path}")

    dev_prompts = [f"{q} :" for q, _ in dev]
    dev_acc = {}
    for layer in range(model.config.num_hidden_layers):
        preds = batched_argmax(model, tok, dev_prompts, layer, task_mean[layer], "replace_last", 8)
        acc, _, _ = accuracy_from_preds(dev, preds)
        dev_acc[layer] = acc
        if layer % 8 == 0 or layer == 19:
            log(f"  dev layer {layer} acc {acc:.3f}")
    best_layer = max(dev_acc, key=dev_acc.get)
    log(f"best layer {best_layer} dev acc {dev_acc[best_layer]:.3f}")

    test_prompts = [f"{q} :" for q, _ in test]
    zero_preds = batched_argmax(model, tok, test_prompts, 0, None, "add", 8)
    task_preds = batched_argmax(
        model, tok, test_prompts, best_layer, task_mean[best_layer], "replace_last", 8
    )
    shuf_preds = batched_argmax(
        model, tok, test_prompts, best_layer, shuf_mean[best_layer], "replace_last", 8
    )
    icl_rng = random.Random(SEED + 2)
    icl_prompts = []
    for q, _y in test:
        demos = sample_demos(pool, icl_rng, 5, {q})
        icl_prompts.append(hendel_prompt(demos, q))
    icl_preds = batched_argmax(model, tok, icl_prompts, 0, None, "add", 4)

    # Side effect: french vector patched into antonym zero-shot prompts.
    ant = json.load(open("/workspace/data/a_icl/antonym_split.json"))
    ant_pairs = []
    for row in ant["test"]:
        if is_single_output(tok, row["output"]):
            ant_pairs.append((row["input"], row["output"]))
        if len(ant_pairs) >= 64:
            break
    ant_prompts = [f"{q} :" for q, _ in ant_pairs]
    ant_zero = batched_argmax(model, tok, ant_prompts, 0, None, "add", 8)
    ant_fr = batched_argmax(
        model, tok, ant_prompts, best_layer, task_mean[best_layer], "replace_last", 8
    )
    ant_zero_acc, ant_n, _ = accuracy_from_preds(ant_pairs, ant_zero)
    ant_fr_acc, _, _ = accuracy_from_preds(ant_pairs, ant_fr)

    transfer = None
    base_vec_path = f"/workspace/data/a_icl/results/{slug}_task_vector_base.pt"
    if tag != "base" and os.path.exists(base_vec_path):
        src = load_matrix(base_vec_path, "task")
        dev_transfer = {}
        for layer in range(model.config.num_hidden_layers):
            preds = batched_argmax(model, tok, dev_prompts, layer, src[layer], "replace_last", 8)
            acc, _, _ = accuracy_from_preds(dev, preds)
            dev_transfer[layer] = acc
            if layer % 8 == 0 or layer == 19:
                log(f"  transfer dev layer {layer} acc {acc:.3f}")
        best_transfer = max(dev_transfer, key=dev_transfer.get)
        log(f"best transfer layer {best_transfer} dev acc {dev_transfer[best_transfer]:.3f}")
        transfer_preds = batched_argmax(
            model, tok, test_prompts, best_transfer, src[best_transfer], "replace_last", 8
        )
        fixed_preds = batched_argmax(model, tok, test_prompts, 19, src[19], "replace_last", 8)
        transfer = {
            "source": "base",
            "best_layer": best_transfer,
            "dev_accuracy_by_layer": {str(k): v for k, v in dev_transfer.items()},
            "test_best_layer": pack_eval(test, transfer_preds),
            "test_layer19": pack_eval(test, fixed_preds),
        }

    self_acc = accuracy_from_preds(test, task_preds)[0]
    zero_acc = accuracy_from_preds(test, zero_preds)[0]
    result = {
        "task": task,
        "tag": tag,
        "model": CONTEXT["model_name"] or tag,
        "model_dir": CONTEXT["model_dir"] or tag,
        "protocol": (
            "Hendel 2023 task vector, replace last-token residual of '{query} :'. "
            "Extracted from 5-shot prompts. shuffled = same demos with outputs permuted."
        ),
        "n_shot": 5,
        "n_extract": n_extract,
        "n_dev": len(dev),
        "n_test": len(test),
        "n_single_token_pairs": len(pairs),
        "best_layer": best_layer,
        "dev_accuracy_by_layer": {str(k): v for k, v in dev_acc.items()},
        "task_shuffled_cosine_by_layer": {str(i): float(cos[i]) for i in range(0, len(cos), 4)},
        "test": {
            "zero_shot": pack_eval(test, zero_preds),
            "task_vector": pack_eval(test, task_preds),
            "shuffled_vector": pack_eval(test, shuf_preds),
            "five_shot_icl": pack_eval(test, icl_preds),
        },
        "side_effect_antonym_zeroshot": {
            "n": ant_n,
            "layer": best_layer,
            "zero_shot_accuracy": ant_zero_acc,
            "task_vector_accuracy": ant_fr_acc,
            "note": "Unrelated antonym prompts. This task's vector should not raise antonym accuracy.",
        },
        "base_transfer": transfer,
        "transfer_ratio_vs_base": None
        if transfer is None
        else effect_ratio(transfer["test_best_layer"]["accuracy"], self_acc, zero_acc),
    }
    out = f"/workspace/data/a_icl/results/{slug}_{tag}_results.json"
    dump_json(out, result)
    t = result["test"]
    tr_acc = None if transfer is None else transfer["test_best_layer"]["accuracy"]
    log(
        "A summary "
        f"zero {t['zero_shot']['accuracy']:.3f} "
        f"vector {t['task_vector']['accuracy']:.3f} "
        f"shuf {t['shuffled_vector']['accuracy']:.3f} "
        f"5shot {t['five_shot_icl']['accuracy']:.3f} "
        f"layer {best_layer} "
        f"antonym {ant_zero_acc:.3f}->{ant_fr_acc:.3f} "
        f"transfer {tr_acc} ratio {result['transfer_ratio_vs_base']}"
    )


# ---------------------------------------------------------------------------
# b. Self-verification
# ---------------------------------------------------------------------------

def gsm_prompt(exemplars, question: str) -> str:
    chunks = []
    for ex in exemplars:
        chunks.append(f"Question: {ex['question'].strip()}\nAnswer: {ex['answer'].strip()}")
    chunks.append(f"Question: {question.strip()}\nAnswer:")
    return "\n\n".join(chunks)


def load_jsonl(path: str):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def sentence_positions(tok, gen_ids: list[int], skip_tail: int = 16) -> list[int]:
    if not gen_ids:
        return []
    pieces = [tok.decode([tid]) for tid in gen_ids]
    running = ""
    hash_at = None
    for i, piece in enumerate(pieces):
        running += piece
        if "####" in running:
            hash_at = i
            break
    limit = len(gen_ids) - skip_tail
    if hash_at is not None:
        limit = min(limit, hash_at)
    limit = max(0, limit)
    if limit <= 0:
        return []
    idxs = []
    for i, piece in enumerate(pieces[:limit]):
        if "\n" in piece or "." in piece or ";" in piece:
            idxs.append(i)
    if not idxs:
        idxs = [limit // 2]
    return idxs


def forward_positions(model, tok, prompt: str, gen_ids: list[int], rel_idxs: list[int]):
    """Return [n_idx, n_layers, hidden] float32 CPU states at absolute positions."""
    prompt_ids = tok.encode(prompt, add_special_tokens=False)
    full = prompt_ids + gen_ids
    abs_idxs = [len(prompt_ids) + i for i in rel_idxs if len(prompt_ids) + i < len(full)]
    if not abs_idxs:
        return None
    ids = torch.tensor([full], dtype=torch.long, device=model.device)
    n_layers = model.config.num_hidden_layers
    hidden = model.config.hidden_size
    store = torch.zeros(len(abs_idxs), n_layers, hidden)
    index = torch.tensor(abs_idxs, dtype=torch.long, device=model.device)
    handles = []

    def make(li):
        def hook(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            store[:, li, :] = h[0, index, :].detach().float().cpu()

        return hook

    for li, layer in enumerate(layers_of(model)):
        handles.append(layer.register_forward_hook(make(li)))
    try:
        with torch.inference_mode():
            model(ids)
    finally:
        for h in handles:
            h.remove()
    return store


def run_b(model, tok, tag: str) -> None:
    log("=== b self-verification ===")
    chat = wants_chat(tok, tag)
    # Cap is a ceiling. Think models stop 48 tokens after </think>.
    # Greedy Think traces on GSM8K usually pass 768 before </think>. 1536 covers the easy ones.
    extract_new = 1536 if chat else 96
    eval_new = 1280 if chat else 96
    train = load_jsonl("/workspace/data/b_self_verification/gsm8k_train.jsonl")
    test_rows = load_jsonl("/workspace/data/b_self_verification/gsm8k_test.jsonl")
    exemplars = train[:3]
    log(f"b use_chat {chat} extract_new {extract_new} eval_new {eval_new}")

    def prompt_for(row):
        if chat:
            return as_user(tok, row["question"].strip(), True)
        return gsm_prompt(exemplars, row["question"])

    probe = prompt_for(train[3])
    log(f"gsm prompt tokens {len(tok.encode(probe, add_special_tokens=False))}")

    extract_rows = train[20:120]
    auc_rows = train[200:216] if chat else train[200:224]
    val_rows = train[300:304] if chat else train[300:316]
    heldout = test_rows[:8] if chat else test_rows[:16]

    def rollout(rows, sample: bool, max_new: int, layer=0, vector=None, alpha=0.0, temperature: float = 0.7):
        prompts = [prompt_for(r) for r in rows]
        mode = "add"
        texts, id_lists = generate_batch_texts(
            model, tok, prompts, layer, vector, alpha, mode, max_new, sample=sample, stop_think=chat, temperature=temperature,
        )
        packed = []
        for row, text, ids in zip(rows, texts, id_lists):
            gold = final_number(row["answer"])
            pred = final_number(text)
            packed.append(
                {
                    "question": row["question"],
                    "gold": gold,
                    "pred": pred,
                    "correct": num_eq(pred, gold),
                    "text": text,
                    "ids": ids,
                    "prompt": prompt_for(row),
                }
            )
        n_ok = sum(r["correct"] for r in packed)
        closed = sum("</think>" in (r["text"] or "") for r in packed)
        mean_tok = sum(len(r["ids"]) for r in packed) / max(1, len(packed))
        log(f"  rollouts correct {n_ok}/{len(packed)} closed_think {closed}/{len(packed)} mean_tok {mean_tok:.0f}")
        for r in packed[:2]:
            log(f"    gold={r['gold']} pred={r['pred']} closed={'</think>' in (r['text'] or '')}")
        return packed

    log("extract rollouts")
    # Two samples per question. Base accuracy may be low; keep going until both
    # classes have enough chains or the pool is exhausted.
    rollouts = []
    cursor = 0
    while cursor < len(extract_rows):
        step = 12 if chat else 20
        chunk = extract_rows[cursor : cursor + step]
        cursor += step
        # Greedy on Think models: sampling runs past the think close and the label is junk.
        for _rep in range(1 if chat else 2):
            rollouts += rollout(chunk, sample=not chat, max_new=extract_new)
        scored = [r for r in rollouts if (not chat) or ("</think>" in (r["text"] or ""))]
        n_ok = sum(r["correct"] for r in scored)
        n_bad = len(scored) - n_ok
        log(f"  class counts correct {n_ok} incorrect {n_bad} closed {len(scored)}/{len(rollouts)}")
        need = 4 if chat else 12
        if chat and n_ok >= 8 and n_bad < need:
            break
        if n_ok >= need and n_bad >= need:
            break
        if len(rollouts) >= (36 if chat else 160):
            break

    sum_pos = torch.zeros(model.config.num_hidden_layers, model.config.hidden_size)
    sum_neg = torch.zeros_like(sum_pos)
    n_pos = n_neg = 0
    if chat:
        labeled_now = [r for r in rollouts if "</think>" in (r["text"] or "")]
        n_bad = sum(not r["correct"] for r in labeled_now)
        if n_bad < 4:
            log("greedy is too accurate; sampling temperature 1.0 for incorrect chains")
            for start in range(0, 24, 12):
                rollouts += rollout(
                    extract_rows[start : start + 12],
                    sample=True,
                    max_new=extract_new,
                    temperature=1.0,
                )
                labeled_now = [r for r in rollouts if "</think>" in (r["text"] or "")]
                n_ok = sum(r["correct"] for r in labeled_now)
                n_bad = len(labeled_now) - n_ok
                log(f"  after sample correct {n_ok} incorrect {n_bad} closed {len(labeled_now)}")
                if n_bad >= 4 and n_ok >= 4:
                    break
    negative_source = "natural"
    if chat:
        closed_now = [r for r in rollouts if "</think>" in (r["text"] or "")]
        n_bad_now = sum(not r["correct"] for r in closed_now)
        if n_bad_now < 4:
            log("no natural errors; corrupting final answers to build the negative class")
            made = 0
            for row in closed_now:
                if not row["correct"]:
                    continue
                bad = make_incorrect_copy(tok, row)
                if bad is None:
                    continue
                rollouts.append(bad)
                made += 1
                if made >= 8:
                    break
            log(f"  synthetic negatives {made}")
            if made:
                negative_source = "corrupted_final_answer"
    labeled = [r for r in rollouts if (not chat) or ("</think>" in (r["text"] or ""))]
    log(f"using {len(labeled)} closed rollouts out of {len(rollouts)} negatives={negative_source}")
    used = 0
    for r in labeled:
        rel = sentence_positions(tok, r["ids"])
        states = forward_positions(model, tok, r["prompt"], r["ids"], rel)
        if states is None:
            continue
        if r["correct"]:
            sum_pos += states.sum(dim=0)
            n_pos += states.shape[0]
        else:
            sum_neg += states.sum(dim=0)
            n_neg += states.shape[0]
        used += 1
        if used % 16 == 0:
            log(f"  states {used}/{len(labeled)} pos {n_pos} neg {n_neg}")
    if n_pos < 8 or n_neg < 8:
        dump_json(
            f"/workspace/data/b_self_verification/results/selfver_{tag}.json",
            {
                "task": "self_verification",
                "tag": tag,
                "status": "extract_failed_class_imbalance",
                "n_rollouts": len(rollouts),
                "n_correct": sum(r["correct"] for r in labeled),
                "n_pos_states": n_pos,
                "n_neg_states": n_neg,
                "extract_accuracy": sum(r["correct"] for r in labeled) / max(1, len(labeled)),
            },
        )
        raise RuntimeError(f"not enough class-conditional states pos={n_pos} neg={n_neg}")
    diff = (sum_pos / n_pos) - (sum_neg / n_neg)
    norms = diff.norm(dim=-1)
    log(f"diff norm layer 16 {norms[16]:.2f} layer 32 {norms[32]:.2f} layer 48 {norms[48]:.2f}")

    if negative_source == "corrupted_final_answer":
        log("auc on the extract set, including synthetic negatives")
        auc_roll = labeled
    else:
        log("auc rollouts")
        auc_roll = rollout(auc_rows, sample=False, max_new=eval_new)
    scores_pos = [[] for _ in range(model.config.num_hidden_layers)]
    scores_neg = [[] for _ in range(model.config.num_hidden_layers)]
    for r in auc_roll:
        rel = sentence_positions(tok, r["ids"])
        states = forward_positions(model, tok, r["prompt"], r["ids"], rel)
        if states is None:
            continue
        # states [P, L, H], diff [L, H]
        proj = torch.einsum("plh,lh->pl", states, diff)
        bucket = scores_pos if r["correct"] else scores_neg
        for li in range(proj.shape[1]):
            bucket[li].extend(proj[:, li].tolist())
    aucs = {}
    for li in range(model.config.num_hidden_layers):
        aucs[li] = roc_auc(scores_pos[li], scores_neg[li])
    ranked = sorted(
        ((li, a) for li, a in aucs.items() if a is not None),
        key=lambda x: x[1],
        reverse=True,
    )
    best_layer = ranked[0][0] if ranked else 32
    log(f"best auc layer {best_layer} auc {aucs[best_layer]}")
    for li, a in ranked[:5]:
        log(f"  auc layer {li} {a:.3f}")

    log("alpha search")
    val_prompts = [prompt_for(r) for r in val_rows[:6]]
    alpha = binary_search_alpha(
        model, tok, val_prompts, best_layer, diff[best_layer], max_new=160 if chat else 48
    )
    if alpha <= 0:
        alpha = 0.25
        log("coherence ceiling was 0; still measuring alpha=0.25")
    log(f"alpha* {alpha:.3f}")

    g = torch.Generator().manual_seed(SEED)
    perm = torch.randperm(diff.shape[1], generator=g)
    shuffled = diff[best_layer][perm].contiguous()

    def condition(rows, vector, alpha_c, max_new):
        return rollout(rows, sample=False, max_new=max_new, layer=best_layer, vector=vector, alpha=alpha_c)

    log("val steering")
    conditions = {
        "baseline": condition(val_rows, None, 0.0, eval_new),
        "plus": condition(val_rows, diff[best_layer], alpha, eval_new),
        "minus": condition(val_rows, diff[best_layer], -alpha, eval_new),
        "shuffled": condition(val_rows, shuffled, alpha, eval_new),
    }

    def summarize(rows, judge_kind: str | None):
        texts = [r["text"] for r in rows]
        acc = sum(r["correct"] for r in rows) / len(rows)
        kw = keyword_rate(texts, VER_RE)
        out = {
            "accuracy": acc,
            "n": len(rows),
            "verification_keyword_rate": kw["any_hit_rate"],
            "examples": [
                {
                    "gold": r["gold"],
                    "pred": r["pred"],
                    "correct": r["correct"],
                    "text": r["text"][:500],
                }
                for r in rows[:4]
            ],
        }
        if judge_kind:
            judged = judge_many(texts, judge_kind, limit=6)
            out["grok_judge"] = judged
        return out

    val_summary = {name: summarize(rows, "self_verification") for name, rows in conditions.items()}

    log("test steering")
    test_conds = {
        "baseline": condition(heldout, None, 0.0, eval_new),
        "plus": condition(heldout, diff[best_layer], alpha, eval_new),
        "minus": condition(heldout, diff[best_layer], -alpha, eval_new),
        "shuffled": condition(heldout, shuffled, alpha, eval_new),
    }
    base_transfer_meta = None
    if tag != "base" and os.path.exists(BASE_B_VEC):
        src = load_matrix(BASE_B_VEC, "diff")
        layer_b = min(BASE_B_LAYER, src.shape[0] - 1)
        log(f"base-vector alpha search at layer {layer_b}")
        alpha_b = binary_search_alpha(
            model, tok, val_prompts, layer_b, src[layer_b], max_new=160 if chat else 48
        )
        if alpha_b <= 0:
            alpha_b = 0.25
        log(f"base transfer alpha {alpha_b:.3f}")
        test_conds["base_transfer"] = rollout(
            heldout, False, eval_new, layer=layer_b, vector=src[layer_b], alpha=alpha_b
        )
        base_transfer_meta = {"layer": layer_b, "alpha": alpha_b, "source": "base"}
    test_summary = {name: summarize(rows, "self_verification") for name, rows in test_conds.items()}

    vec_path = f"/workspace/data/b_self_verification/results/selfver_direction_{tag}.pt"
    os.makedirs(os.path.dirname(vec_path), exist_ok=True)
    torch.save(
        {
            "diff": diff,
            "n_pos": n_pos,
            "n_neg": n_neg,
            "method": "mean_diff_intermediate_correct_minus_incorrect",
        },
        vec_path,
    )
    result = {
        "task": "self_verification",
        "tag": tag,
        "model_dir": CONTEXT["model_dir"] or tag,
        "model": CONTEXT["model_name"] or tag,
        "use_chat": chat,
        "negative_source": negative_source,
        "protocol": (
            "Mean-diff of residual at intermediate sentence boundaries. "
            "Label is whether the sampled chain's final number matches GSM8K. "
            "Positive steering adds alpha * (mean_correct - mean_incorrect). "
            "Think checkpoints are prompted with the chat template and open on <think>. "
            "base_transfer adds the base-model direction at the base model's chosen layer."
        ),
        "n_extract_rollouts": len(labeled),
        "n_pos_states": n_pos,
        "n_neg_states": n_neg,
        "extract_accuracy": sum(r["correct"] for r in labeled) / max(1, len(labeled)),
        "best_layer": best_layer,
        "best_auc": aucs[best_layer],
        "auc_by_layer": {str(k): v for k, v in aucs.items()},
        "alpha": alpha,
        "alpha_note": "multiplier on the raw mean-diff; binary-searched for generation coherence",
        "diff_norm_best_layer": float(norms[best_layer]),
        "val": val_summary,
        "test": test_summary,
        "base_transfer": base_transfer_meta,
        "transfer_ratio_accuracy": None
        if "base_transfer" not in test_summary
        else effect_ratio(
            test_summary["base_transfer"]["accuracy"],
            test_summary["plus"]["accuracy"],
            test_summary["baseline"]["accuracy"],
        ),
        "transfer_ratio_verification": None
        if "base_transfer" not in test_summary
        else effect_ratio(
            test_summary["base_transfer"]["verification_keyword_rate"],
            test_summary["plus"]["verification_keyword_rate"],
            test_summary["baseline"]["verification_keyword_rate"],
        ),
    }
    dump_json(f"/workspace/data/b_self_verification/results/selfver_{tag}.json", result)
    b = test_summary["baseline"]
    p = test_summary["plus"]
    m = test_summary["minus"]
    log(
        "B summary "
        f"auc {aucs[best_layer]:.3f} layer {best_layer} alpha {alpha:.3f} "
        f"test acc {b['accuracy']:.3f}->{p['accuracy']:.3f} (minus {m['accuracy']:.3f}) "
        f"verify kw {b['verification_keyword_rate']:.3f}->{p['verification_keyword_rate']:.3f} "
        f"base_transfer_acc {test_summary.get('base_transfer', {}).get('accuracy')}"
    )


# ---------------------------------------------------------------------------
# c. Backtracking
# ---------------------------------------------------------------------------

def locate_spans(thinking: str, annotated: str):
    spans = []
    cursor = 0
    for lab, text in SPAN_RE.findall(annotated or ""):
        snippet = text.strip()
        if len(snippet) < 12:
            continue
        key = snippet[:60]
        j = thinking.find(key, max(0, cursor - 20))
        if j < 0:
            continue
        end = j + len(snippet) if thinking.startswith(snippet, j) else j + len(key)
        spans.append({"label": lab, "start": j, "end": end})
        cursor = end
    return spans


def tok_at_char(offsets, pos: int) -> int:
    lo, hi = 0, len(offsets)
    while lo < hi:
        mid = (lo + hi) // 2
        if offsets[mid][1] <= pos:
            lo = mid + 1
        else:
            hi = mid
    return lo


def prepare_trace(tok, row, max_tokens: int = 768):
    thinking = row.get("thinking_process") or ""
    spans = locate_spans(thinking, row.get("annotated_thinking") or "")
    if not any(s["label"] == "backtracking" for s in spans):
        return None
    enc = tok(thinking, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(enc["input_ids"])
    offsets = enc["offset_mapping"]

    def onset(span):
        return tok_at_char(offsets, span["start"])

    # Window that keeps backtracking onsets plus left context.
    if len(ids) > max_tokens:
        bt = [onset(s) for s in spans if s["label"] == "backtracking"]
        bt = [t for t in bt if 0 <= t < len(ids)]
        if not bt:
            return None
        center = bt[len(bt) // 2]
        lo = max(0, min(center - 480, len(ids) - max_tokens))
        hi = min(len(ids), lo + max_tokens)
        lo = max(0, hi - max_tokens)
        ids = ids[lo:hi]
        shift = lo
    else:
        shift = 0

    pos, neg = [], []
    pos_pairs, neg_pairs = [], []
    for span in spans:
        t = onset(span) - shift
        if t < 4 or t >= len(ids):
            continue
        window = list(range(t - 4, t))
        pair = (t - 1, ids[t])
        if span["label"] == "backtracking":
            pos.extend(window)
            pos_pairs.append(pair)
        elif span["label"] in {"deduction", "adding-knowledge", "example-testing", "uncertainty-estimation", "initializing"}:
            neg.extend(window)
            neg_pairs.append(pair)
    pos_set = set(pos)
    neg = [i for i in neg if i not in pos_set]
    if len(pos_set) < 4 or len(neg) < 4 or not pos_pairs:
        return None
    rng = random.Random(SEED + len(ids) + shift)
    if len(neg) > 2 * len(pos_set):
        neg = rng.sample(neg, 2 * len(pos_set))
    q = (row.get("original_message") or {}).get("content") or ""
    return {
        "ids": ids,
        "pos": sorted(pos_set),
        "neg": sorted(set(neg)),
        "pos_pairs": pos_pairs,
        "neg_pairs": neg_pairs[:16],
        "question": q,
    }


def accumulate_groups(model, prepared, sum_pos, sum_neg):
    n_pos = n_neg = 0
    ids = torch.tensor([prepared["ids"]], dtype=torch.long, device=model.device)
    pos_idx = torch.tensor(prepared["pos"], dtype=torch.long, device=model.device)
    neg_idx = torch.tensor(prepared["neg"], dtype=torch.long, device=model.device)
    handles = []

    def make(li, sp=sum_pos, sn=sum_neg):
        def hook(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            sp[li] += h[0, pos_idx, :].float().sum(0).cpu()
            sn[li] += h[0, neg_idx, :].float().sum(0).cpu()

        return hook

    for li, layer in enumerate(layers_of(model)):
        handles.append(layer.register_forward_hook(make(li)))
    try:
        with torch.inference_mode():
            model(ids)
    finally:
        for h in handles:
            h.remove()
    n_pos += len(prepared["pos"])
    n_neg += len(prepared["neg"])
    return n_pos, n_neg


def score_groups(model, prepared, diff: torch.Tensor):
    """Project pos/neg states onto diff. Returns list per layer."""
    ids = torch.tensor([prepared["ids"]], dtype=torch.long, device=model.device)
    pos_idx = torch.tensor(prepared["pos"], dtype=torch.long, device=model.device)
    neg_idx = torch.tensor(prepared["neg"], dtype=torch.long, device=model.device)
    n_layers = diff.shape[0]
    pos_scores = [[] for _ in range(n_layers)]
    neg_scores = [[] for _ in range(n_layers)]
    unit = diff / diff.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    handles = []

    def make(li):
        def hook(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            v = unit[li].to(device=h.device, dtype=torch.float32)
            hp = h[0, pos_idx, :].float()
            hn = h[0, neg_idx, :].float()
            pos_scores[li].extend(torch.matmul(hp, v).detach().cpu().tolist())
            neg_scores[li].extend(torch.matmul(hn, v).detach().cpu().tolist())

        return hook

    for li, layer in enumerate(layers_of(model)):
        handles.append(layer.register_forward_hook(make(li)))
    try:
        with torch.inference_mode():
            model(ids)
    finally:
        for h in handles:
            h.remove()
    return pos_scores, neg_scores


def mean_pair_logprob(model, prepared_list, layer_idx, vector, alpha) -> tuple[float | None, float | None]:
    bt_vals, ctrl_vals = [], []
    for prep in prepared_list:
        ids = torch.tensor([prep["ids"]], dtype=torch.long, device=model.device)
        with torch.inference_mode(), steer(model, layer_idx, vector, alpha, "add"):
            logits = model(ids).logits[0].float()
            logp = torch.log_softmax(logits, dim=-1)
        for pos, tid in prep["pos_pairs"]:
            if 0 <= pos < logp.shape[0]:
                bt_vals.append(float(logp[pos, tid]))
        for pos, tid in prep["neg_pairs"]:
            if 0 <= pos < logp.shape[0]:
                ctrl_vals.append(float(logp[pos, tid]))
    bt = sum(bt_vals) / len(bt_vals) if bt_vals else None
    ctrl = sum(ctrl_vals) / len(ctrl_vals) if ctrl_vals else None
    return bt, ctrl


def run_c(model, tok, tag: str) -> None:
    log("=== c backtracking ===")
    data = json.load(
        open("/workspace/data/c_backtracking/venhoff/responses_deepseek-r1-distill-llama-8b.json")
    )
    prepared = []
    for row in data:
        item = prepare_trace(tok, row)
        if item and item["question"]:
            prepared.append(item)
    rng = random.Random(SEED)
    rng.shuffle(prepared)
    log(f"usable traces {len(prepared)}")
    if len(prepared) < 80:
        raise RuntimeError(f"only {len(prepared)} aligned backtracking traces")
    train = prepared[:100]
    val = prepared[100:140]
    test = prepared[140:156]
    if len(test) < 8:
        test = prepared[-12:]

    n_layers = model.config.num_hidden_layers
    hidden = model.config.hidden_size
    sum_pos = torch.zeros(n_layers, hidden)
    sum_neg = torch.zeros(n_layers, hidden)
    n_pos = n_neg = 0
    for i, prep in enumerate(train):
        dp, dn = accumulate_groups(model, prep, sum_pos, sum_neg)
        n_pos += dp
        n_neg += dn
        if (i + 1) % 20 == 0 or i + 1 == len(train):
            log(f"  extract {i+1}/{len(train)} tokens pos {n_pos} neg {n_neg}")
    diff = (sum_pos / n_pos) - (sum_neg / n_neg)
    norms = diff.norm(dim=-1)
    log(f"diff norm L16 {norms[16]:.2f} L32 {norms[32]:.2f} L48 {norms[48]:.2f}")

    scores_pos = [[] for _ in range(n_layers)]
    scores_neg = [[] for _ in range(n_layers)]
    for i, prep in enumerate(val):
        sp, sn = score_groups(model, prep, diff)
        for li in range(n_layers):
            scores_pos[li].extend(sp[li])
            scores_neg[li].extend(sn[li])
        if (i + 1) % 10 == 0:
            log(f"  auc forward {i+1}/{len(val)}")
    aucs = {li: roc_auc(scores_pos[li], scores_neg[li]) for li in range(n_layers)}
    ranked = sorted(((li, a) for li, a in aucs.items() if a is not None), key=lambda x: x[1], reverse=True)
    top = [li for li, _ in ranked[:4]] or [32]
    log("top auc layers " + ", ".join(f"{li}:{aucs[li]:.3f}" for li in top))

    # Causal layer pick: logprob lift of the actual onset token vs control onsets.
    base_bt, base_ctrl = mean_pair_logprob(model, val[:20], 0, None, 0.0)
    log(f"baseline onset logp {base_bt} control {base_ctrl}")
    best_layer, best_score = top[0], -1e9
    lift_table = {}
    for li in top:
        bt, ctrl = mean_pair_logprob(model, val[:20], li, diff[li], 1.0)
        d_bt = (bt - base_bt) if bt is not None and base_bt is not None else -1e9
        d_ctrl = (ctrl - base_ctrl) if ctrl is not None and base_ctrl is not None else 0.0
        score = d_bt - d_ctrl
        lift_table[str(li)] = {"delta_onset_logp": d_bt, "delta_control_logp": d_ctrl, "score": score}
        log(f"  lift layer {li} d_onset {d_bt:.3f} d_ctrl {d_ctrl:.3f} score {score:.3f}")
        if score > best_score:
            best_score, best_layer = score, li
    log(f"causal layer {best_layer} score {best_score:.3f}")

    questions = []
    seen = set()
    for prep in test:
        q = prep["question"].strip()
        if q and q not in seen:
            seen.add(q)
            questions.append(q)
    questions = questions[:8] if wants_chat(tok, tag) else questions[:12]
    chat = wants_chat(tok, tag)
    gen_new = 1280 if chat else 96
    if chat:
        prompts = [as_user(tok, q, True) for q in questions]
    else:
        prompts = [f"Question: {q}\nLet's think step by step.\n" for q in questions]
    log(f"c use_chat {chat} gen_new {gen_new}")
    alpha = binary_search_alpha(
        model, tok, prompts, best_layer, diff[best_layer], max_new=160 if chat else 48
    )
    if alpha <= 0:
        alpha = 0.25
        log("coherence ceiling was 0; still measuring alpha=0.25")
    log(f"alpha* {alpha:.3f}")

    g = torch.Generator().manual_seed(SEED)
    perm = torch.randperm(diff.shape[1], generator=g)
    shuffled = diff[best_layer][perm].contiguous()

    def gen_cond(vector, alpha_c, layer_idx=None):
        texts, _ids = generate_batch_texts(
            model,
            tok,
            prompts,
            best_layer if layer_idx is None else layer_idx,
            vector,
            alpha_c,
            "add",
            gen_new,
            sample=False,
            stop_think=chat,
        )
        kw = keyword_rate(texts, BT_RE)
        coh = sum(coherent_ids(tok.encode(t, add_special_tokens=False)) for t in texts) / max(1, len(texts))
        judged = judge_many(texts, "backtracking", limit=6)
        return {
            "n": len(texts),
            "backtracking_keyword_rate": kw["any_hit_rate"],
            "coherence_rate": coh,
            "grok_judge": judged,
            "examples": [{"question": q, "text": t[:500]} for q, t in list(zip(questions, texts))[:3]],
        }

    log("open generation")
    gen = {
        "baseline": gen_cond(None, 0.0),
        "plus": gen_cond(diff[best_layer], alpha),
        "minus": gen_cond(diff[best_layer], -alpha),
        "shuffled": gen_cond(shuffled, alpha),
    }
    base_transfer_meta = None
    if tag != "base" and os.path.exists(BASE_C_VEC):
        src = load_matrix(BASE_C_VEC, "diff")
        layer_c = min(BASE_C_LAYER, src.shape[0] - 1)
        log(f"base-vector alpha search at layer {layer_c}")
        alpha_c = binary_search_alpha(
            model, tok, prompts, layer_c, src[layer_c], max_new=160 if chat else 48
        )
        if alpha_c <= 0:
            alpha_c = 0.25
        log(f"base transfer alpha {alpha_c:.3f}")
        gen["base_transfer"] = gen_cond(src[layer_c], alpha_c, layer_idx=layer_c)
        base_transfer_meta = {"layer": layer_c, "alpha": alpha_c, "source": "base"}
    # Teacher-forced test lift at the chosen alpha, separate from the val set used to pick the layer.
    # val was used for selection; report the same val numbers and a fresh slice if available.
    hold = prepared[156:176] or val[:12]
    bt0, c0 = mean_pair_logprob(model, hold, best_layer, None, 0.0)
    bt1, c1 = mean_pair_logprob(model, hold, best_layer, diff[best_layer], alpha)
    btm, cm = mean_pair_logprob(model, hold, best_layer, diff[best_layer], -alpha)

    vec_path = f"/workspace/data/c_backtracking/results/backtrack_direction_{tag}.pt"
    os.makedirs(os.path.dirname(vec_path), exist_ok=True)
    torch.save(
        {
            "diff": diff,
            "n_pos": n_pos,
            "n_neg": n_neg,
            "method": "pre_backtracking_minus_pre_other_sentence",
        },
        vec_path,
    )
    result = {
        "task": "backtracking",
        "tag": tag,
        "model_dir": CONTEXT["model_dir"] or tag,
        "model": CONTEXT["model_name"] or tag,
        "use_chat": chat,
        "protocol": (
            "Venhoff 2025 annotated DeepSeek-R1-Distill-Llama-8B traces. "
            "Troitskii-style positions: 4 tokens immediately before a backtracking span, "
            "minus the same window before other sentence types. "
            "Activations are this checkpoint's, teacher-forced on those traces. "
            "Think checkpoints generate from the chat template. "
            "base_transfer adds the base-model direction at layer 61."
        ),
        "n_train_traces": len(train),
        "n_val_traces": len(val),
        "n_pos_tokens": n_pos,
        "n_neg_tokens": n_neg,
        "best_layer_auc": top[0],
        "best_auc": aucs[top[0]],
        "causal_layer": best_layer,
        "auc_by_layer_stride4": {str(i): aucs[i] for i in range(0, n_layers, 4)},
        "logprob_lift_val": lift_table,
        "alpha": alpha,
        "diff_norm_causal_layer": float(norms[best_layer]),
        "heldout_logprob": {
            "baseline_onset": bt0,
            "plus_onset": bt1,
            "minus_onset": btm,
            "baseline_control": c0,
            "plus_control": c1,
            "minus_control": cm,
            "delta_onset_plus": None if bt0 is None or bt1 is None else bt1 - bt0,
            "delta_control_plus": None if c0 is None or c1 is None else c1 - c0,
        },
        "generation": gen,
        "side_effect": {
            "note": "Coherence of open generations. Backtracking has no single accuracy target on these riddles.",
            "baseline_coherence": gen["baseline"]["coherence_rate"],
            "plus_coherence": gen["plus"]["coherence_rate"],
            "minus_coherence": gen["minus"]["coherence_rate"],
        },
        "base_transfer": base_transfer_meta,
        "transfer_ratio_keyword": None
        if "base_transfer" not in gen
        else effect_ratio(
            gen["base_transfer"]["backtracking_keyword_rate"],
            gen["plus"]["backtracking_keyword_rate"],
            gen["baseline"]["backtracking_keyword_rate"],
        ),
    }
    dump_json(f"/workspace/data/c_backtracking/results/backtrack_{tag}.json", result)
    log(
        "C summary "
        f"auc {aucs[top[0]]:.3f} causal_layer {best_layer} alpha {alpha:.3f} "
        f"d_onset {result['heldout_logprob']['delta_onset_plus']} "
        f"kw {gen['baseline']['backtracking_keyword_rate']:.3f}->{gen['plus']['backtracking_keyword_rate']:.3f} "
        f"base_transfer_kw {gen.get('base_transfer', {}).get('backtracking_keyword_rate')}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/dev/shm/olmo-base")
    parser.add_argument("--tag", default="base")
    parser.add_argument("--only", default="abc", help="subset of a,b,c")
    parser.add_argument("--tasks", default="", help="Comma-separated Todd task names. Runs only these a-tasks.")
    parser.add_argument("--model-name", default="")
    args = parser.parse_args()
    set_seed(SEED)
    CONTEXT["model_dir"] = args.model
    CONTEXT["model_name"] = args.model_name or args.tag
    CONTEXT["tag"] = args.tag
    model, tok = load_model(args.model)
    failures = []
    if args.tasks:
        for task_name in [t.strip() for t in args.tasks.split(",") if t.strip()]:
            try:
                run_a(model, tok, args.tag, task=task_name)
                torch.cuda.empty_cache()
            except Exception:
                log(f"STAGE a:{task_name} FAILED")
                traceback.print_exc()
                failures.append(task_name)
                torch.cuda.empty_cache()
        if failures:
            log("FAILED stages " + ",".join(failures))
            raise SystemExit(1)
        log("ALL_DONE")
        return
    runners = {"a": run_a, "b": run_b, "c": run_c}
    for name in args.only:
        if name not in runners:
            continue
        try:
            runners[name](model, tok, args.tag)
            torch.cuda.empty_cache()
        except Exception:
            log(f"STAGE {name} FAILED")
            traceback.print_exc()
            failures.append(name)
            torch.cuda.empty_cache()
    if failures:
        log("FAILED stages " + ",".join(failures))
        raise SystemExit(1)
    log("ALL_DONE")


if __name__ == "__main__":
    main()
