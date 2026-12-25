#!/usr/bin/env python3
"""Replicate Bigoulaeva et al. 2026 activation patching on the five ICL tasks.

Their code (experiments/activation_patching.py), not the 5-shot reading:

  source: the instruction sentence alone. One shared residual, taken at its
          last token. The query is not in this forward.
  target: the bare query. The residual replaces the hidden state at token 0
          and, separately, at the last token. Olmo has no BOS when special
          tokens are off, so token 0 is the first subword of the query.
  patch:  replacement, several layers at once. Order does not matter.
  score:  reciprocal-rank lift versus the unpatched query, plus logit lift
          and first-token accuracy.

On a 32B model the paper's all-layer grid is not the run. Search is the
previously measured best layer ±5. Every single and every pair is scored on
the dev split. The test split (400, or 191 for present-past) receives every
single plus the 10 pairs with the highest dev reciprocal-rank lift.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from itertools import combinations

import torch

from run_pair_patch import (
    decode_hits,
    gold_id,
    is_single_output,
    left_position_ids,
    load_model,
    log,
    score_logits,
)

SEED = 41
HIDDEN = 5120
RADIUS = 5
TOP_PAIRS = 10
OUT_DIR = "/workspace/data/a_icl/results/iv_patch"

PRIOR_BEST = {
    "antonym": {"base": 19, "sft": 19, "dpo": 19, "rlvr": 20, "olmo31": 19},
    "english-french": {"base": 19, "sft": 20, "dpo": 19, "rlvr": 19, "olmo31": 21},
    "synonym": {"base": 22, "sft": 21, "dpo": 21, "rlvr": 21, "olmo31": 21},
    "english-spanish": {"base": 21, "sft": 20, "dpo": 21, "rlvr": 20, "olmo31": 20},
    "present-past": {"base": 24, "sft": 24, "dpo": 24, "rlvr": 24, "olmo31": 24},
}

# Last token of each string is the sentence period, matching their T_inst.
INSTRUCTION = {
    "antonym": "Given a word, state its antonym.",
    "synonym": "Given a word, state its synonym.",
    "english-french": "Given an English word, state its French translation.",
    "english-spanish": "Given an English word, state its Spanish translation.",
    "present-past": "Given a present-tense verb, state its past-tense form.",
}
PARAPHRASES = {
    "antonym": [
        "Given a word, state its antonym.",
        "Write the opposite of the given word.",
        "What is the antonym of the following word?",
        "Replace the word with its opposite.",
    ],
    "synonym": [
        "Given a word, state its synonym.",
        "Write a word that means the same thing.",
        "What is a synonym of the following word?",
        "Replace the word with another word of the same meaning.",
    ],
    "english-french": [
        "Given an English word, state its French translation.",
        "Translate the English word into French.",
        "What is the French word for the following?",
        "Write the French equivalent of the English word.",
    ],
    "english-spanish": [
        "Given an English word, state its Spanish translation.",
        "Translate the English word into Spanish.",
        "What is the Spanish word for the following?",
        "Write the Spanish equivalent of the English word.",
    ],
    "present-past": [
        "Given a present-tense verb, state its past-tense form.",
        "Write the past tense of the given verb.",
        "What is the simple past of the following verb?",
        "Change the verb from present tense to past tense.",
    ],
}
MISMATCH = "Given a word, repeat the word."


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    den = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / den
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, center - margin), min(1.0, center + margin)


def split_path(task: str) -> str:
    slug = task.replace("-", "_")
    return f"/workspace/data/a_icl/{slug}_split.json"


def load_rows(task: str, tok, n_dev: int, n_test: int):
    raw = json.load(open(split_path(task)))

    def keep(rows):
        out = []
        for row in rows:
            a, b = str(row["input"]).strip(), str(row["output"]).strip()
            if a and b and is_single_output(tok, b):
                out.append((a, b))
        return out

    dev, test = keep(raw["dev"])[:n_dev], keep(raw["test"])[:n_test]
    if len(dev) < 8 or len(test) < 8:
        raise RuntimeError(f"{task}: dev {len(dev)} test {len(test)}")
    return dev, test


def cache_last(model, tok, texts: list[str], layers: list[int]) -> dict[int, torch.Tensor]:
    """Last-token residual of each layer. texts are instruction sentences."""
    tok.padding_side = "left"
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
    ids = enc["input_ids"].to(model.device)
    mask = enc["attention_mask"].to(model.device)
    pos = left_position_ids(mask)
    store = {li: [] for li in layers}

    def make(li):
        def hook(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            store[li].append(h[:, -1, :].detach().float().cpu())

        return hook

    handles = []
    for li, layer in enumerate(model.model.layers):
        if li in store:
            handles.append(layer.register_forward_hook(make(li)))
    try:
        with torch.inference_mode():
            model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return {li: torch.cat(chunks, 0) for li, chunks in store.items()}


def run_target(model, tok, prompts, gold_ids, layers_to_patch, vectors, where: str, batch_size: int):
    """vectors: layer -> [hidden] shared across the batch. None means no patch."""
    tok.padding_side = "left"
    n = len(prompts)
    gold_logit = torch.empty(n)
    rank = torch.empty(n, dtype=torch.long)
    pred = torch.empty(n, dtype=torch.long)
    bs = batch_size
    done = 0
    while done < n:
        step = min(bs, n - done)
        batch = prompts[done : done + step]
        g = torch.tensor(gold_ids[done : done + step], dtype=torch.long)
        enc = tok(batch, return_tensors="pt", padding=True, add_special_tokens=False)
        ids = enc["input_ids"].to(model.device)
        mask = enc["attention_mask"].to(model.device)
        pos = left_position_ids(mask)
        first = (mask == 0).sum(dim=1)
        handles = []
        if vectors is not None:
            for li in layers_to_patch:
                vec = vectors[li].to(device=model.device, dtype=torch.bfloat16)

                def make(li_vec, site, first_idx):
                    def hook(_m, _i, out):
                        h = out[0] if isinstance(out, tuple) else out
                        if site == "last":
                            h[:, -1, :] = li_vec
                        else:
                            for b in range(h.shape[0]):
                                h[b, int(first_idx[b]), :] = li_vec
                        if isinstance(out, tuple):
                            return (h,) + out[1:]
                        return h

                    return hook

                handles.append(model.model.layers[li].register_forward_hook(make(vec, where, first)))
        try:
            with torch.inference_mode():
                logits = model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False).logits[:, -1, :].float()
            gl, rk, pr = score_logits(logits, g.to(logits.device))
            gold_logit[done : done + step] = gl.cpu()
            rank[done : done + step] = rk.cpu()
            pred[done : done + step] = pr.cpu()
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower() or bs == 1:
                raise
            for h in handles:
                h.remove()
            handles.clear()
            torch.cuda.empty_cache()
            bs = max(1, bs // 2)
            log(f"OOM, batch size -> {bs}")
            continue
        finally:
            for h in handles:
                h.remove()
        done += step
    return gold_logit, rank, pred


def pack(tok, gold_logit, rank, pred, golds, gold_ids, baseline_logit=None, baseline_rr=None):
    hits, token_hits, texts = decode_hits(tok, pred.tolist(), golds, gold_ids)
    k = int(sum(hits))
    n = len(hits)
    lo, hi = wilson(k, n)
    rr = 1.0 / rank.float()
    out = {
        "decode_accuracy": k / n,
        "ci95": [lo, hi],
        "n": n,
        "n_correct": k,
        "mean_gold_logit": float(gold_logit.mean()),
        "mean_rr": float(rr.mean()),
        "examples": [{"gold": g, "pred": t} for g, t in list(zip(golds, texts))[:6]],
    }
    if baseline_logit is not None:
        dlogit = gold_logit - baseline_logit
        drr = rr - baseline_rr
        out["mean_dlogit"] = float(dlogit.mean())
        out["se_dlogit"] = float(dlogit.std(unbiased=True) / math.sqrt(n))
        out["mean_drr"] = float(drr.mean())
        out["se_drr"] = float(drr.std(unbiased=True) / math.sqrt(n))
    return out, hits, rr


def combo_list(layers: list[int]):
    singles = [(i, i) for i in layers]
    pairs = list(combinations(layers, 2))
    return singles + pairs


def score_combo(model, tok, prompts, golds, gids, baseline_logit, baseline_rr, layers, vectors, where, batch_size):
    gl, rk, pr = run_target(model, tok, prompts, gids, list(set(layers)), vectors, where, batch_size)
    summary, hits, rr = pack(tok, gl, rk, pr, golds, gids, baseline_logit, baseline_rr)
    return summary


def run_task(model, tok, tag: str, task: str, model_name: str, n_dev: int, n_test: int, batch_size: int):
    prior = PRIOR_BEST[task][tag]
    n_layers = model.config.num_hidden_layers
    lo = max(0, prior - RADIUS)
    hi = min(n_layers - 1, prior + RADIUS)
    layers = list(range(lo, hi + 1))
    dev, test = load_rows(task, tok, n_dev, n_test)
    log(f"=== {task} {tag} window {layers[0]}-{layers[-1]} prior {prior} dev {len(dev)} test {len(test)} ===")

    def prep(rows):
        prompts = [a for a, _ in rows]
        golds = [b.strip().lower() for _, b in rows]
        gids = [gold_id(tok, b) for b in golds]
        return prompts, golds, gids

    dev_p, dev_g, dev_i = prep(dev)
    test_p, test_g, test_i = prep(test)

    t0 = time.time()
    log("cache instruction, paraphrases, mismatch")
    canon = cache_last(model, tok, [INSTRUCTION[task]], layers)
    canon = {li: canon[li][0] for li in layers}
    para = cache_last(model, tok, PARAPHRASES[task], layers)
    para = {li: para[li].mean(0) for li in layers}
    wrong = cache_last(model, tok, [MISMATCH], layers)
    wrong = {li: wrong[li][0] for li in layers}

    log("unpatched query baseline")
    base_gl, base_rk, base_pr = run_target(model, tok, dev_p + test_p, dev_i + test_i, [], None, "first", batch_size)
    n_dev_n = len(dev_p)
    dev_base_gl, dev_base_rk = base_gl[:n_dev_n], base_rk[:n_dev_n]
    test_base_gl, test_base_rk, test_base_pr = base_gl[n_dev_n:], base_rk[n_dev_n:], base_pr[n_dev_n:]
    dev_base_rr = 1.0 / dev_base_rk.float()
    test_base_rr = 1.0 / test_base_rk.float()
    zero_test, _, _ = pack(tok, test_base_gl, test_base_rk, test_base_pr, test_g, test_i)
    log(f"unpatched test acc {zero_test['decode_accuracy']:.3f}")

    # Dev grid at the paper's plotted site: the first token of the query.
    combos = combo_list(layers)
    dev_rows = []
    for i, (a, b) in enumerate(combos):
        summary = score_combo(
            model, tok, dev_p, dev_g, dev_i, dev_base_gl, dev_base_rr, (a, b), canon, "first", batch_size,
        )
        dev_rows.append({"layers": [a, b], **{k: summary[k] for k in ("decode_accuracy", "mean_dlogit", "mean_drr", "se_dlogit", "se_drr")}})
        if (i + 1) % 10 == 0 or i + 1 == len(combos):
            log(f"  dev {i+1}/{len(combos)} last {a}+{b} drr {summary['mean_drr']:.3f}")

    singles = [r for r in dev_rows if r["layers"][0] == r["layers"][1]]
    pairs = [r for r in dev_rows if r["layers"][0] != r["layers"][1]]
    singles.sort(key=lambda r: -r["mean_drr"])
    pairs.sort(key=lambda r: -r["mean_drr"])
    chosen_pairs = pairs[:TOP_PAIRS]
    chosen = singles + chosen_pairs
    edge_layers = {layers[0], layers[-1]}
    best_single = singles[0]["layers"]
    best_pair = pairs[0]["layers"] if pairs else None
    edge = any(x in edge_layers for x in best_single) or (
        best_pair is not None and any(x in edge_layers for x in best_pair)
    )

    def eval_source(name, vectors, where):
        rows = []
        for rec in chosen:
            a, b = rec["layers"]
            summary = score_combo(
                model, tok, test_p, test_g, test_i, test_base_gl, test_base_rr, (a, b), vectors, where, batch_size,
            )
            rows.append({"layers": [a, b], "kind": "single" if a == b else "pair", **summary})
        rows.sort(key=lambda r: -r["mean_drr"])
        log(f"  test {name} {where} best {rows[0]['layers']} acc {rows[0]['decode_accuracy']:.3f} drr {rows[0]['mean_drr']:.3f}")
        return rows

    log("test: canonical instruction, both token sites")
    test_canon_first = eval_source("canon", canon, "first")
    test_canon_last = eval_source("canon", canon, "last")
    log("test: mean of four paraphrases, and the repeat-word control, first token")
    test_mean_first = eval_source("paraphrase_mean", para, "first")
    test_wrong_first = eval_source("mismatch", wrong, "first")

    def slim(rows):
        keep = []
        for r in rows:
            keep.append({k: r[k] for k in (
                "layers", "kind", "decode_accuracy", "ci95", "n", "n_correct",
                "mean_dlogit", "se_dlogit", "mean_drr", "se_drr", "mean_rr", "examples",
            ) if k in r})
        return keep

    result = {
        "task": task,
        "tag": tag,
        "model": model_name,
        "protocol": (
            "Bigoulaeva et al. 2026 code: one instruction sentence, last-token residual, "
            "replaced into the bare query at the first token (paper heatmap) and the last token. "
            f"Search window is prior best {prior} ±{RADIUS}. "
            f"Dev ranks every single and pair. Test keeps all singles and the top {TOP_PAIRS} pairs by dev reciprocal-rank lift."
        ),
        "instruction": INSTRUCTION[task],
        "paraphrases": PARAPHRASES[task],
        "mismatch": MISMATCH,
        "prior_best_layer": prior,
        "window": layers,
        "edge": edge,
        "best_dev_single": best_single,
        "best_dev_pair": best_pair,
        "n_dev": len(dev),
        "n_test": len(test),
        "unpatched_test": zero_test,
        "dev_grid_first_token": dev_rows,
        "test_canonical_first": slim(test_canon_first),
        "test_canonical_last": slim(test_canon_last),
        "test_paraphrase_mean_first": slim(test_mean_first),
        "test_mismatch_first": slim(test_wrong_first),
        "seconds": round(time.time() - t0, 1),
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    slug = task.replace("-", "_")
    path = os.path.join(OUT_DIR, f"{slug}_{tag}.json")
    with open(path, "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    log(f"wrote {path} edge={edge}")
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--tag", required=True, choices=sorted({t for d in PRIOR_BEST.values() for t in d}))
    p.add_argument("--model-name", required=True)
    p.add_argument("--tasks", default="antonym,synonym,english-french,english-spanish,present-past")
    p.add_argument("--n-dev", type=int, default=100)
    p.add_argument("--n-test", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    model, tok = load_model(args.model)
    for task in [t.strip() for t in args.tasks.split(",") if t.strip()]:
        slug = task.replace("-", "_")
        dest = os.path.join(OUT_DIR, f"{slug}_{args.tag}.json")
        if os.path.exists(dest) and not args.force:
            log(f"skip existing {dest}")
            continue
        run_task(model, tok, args.tag, task, args.model_name, args.n_dev, args.n_test, args.batch_size)
    log("IV_PATCH_DONE")


if __name__ == "__main__":
    main()
