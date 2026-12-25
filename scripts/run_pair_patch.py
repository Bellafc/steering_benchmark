#!/usr/bin/env python3
"""Two-layer activation patching for ICL task vectors.

Adapts Bigoulaeva et al. 2026 (Patches of Nonlinearity) to the Hendel
prompt used in experiment a. For each query we run one clean 5-shot
forward and one zero-shot forward. We do not average those activations
into a single task vector. The clean last-token residual (the colon
after the query, which is where the 5-shot demos are read) is patched
into the zero-shot forward.

Search is restricted to the previously measured best layer ± RADIUS.
Singles (i, i) and unordered pairs (i, j) are patched simultaneously:
both residuals are replaced by the clean-run values at the last token.
The best single and the best pair are chosen on the dev split by mean
gold-token logit lift, then scored on a held-out test slice.

A label-shuffled 5-shot cache is the control. The saved Hendel mean
vector is scored on the same items as a bridge to the earlier experiment.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from itertools import combinations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SEED = 41
RADIUS = 5
HIDDEN = 5120
N_LAYERS = 64

# Self-extracted best layer from the earlier single-layer replace-last sweep.
PRIOR_BEST = {
    "antonym": {"base": 19, "sft": 19, "dpo": 19, "rlvr": 20, "olmo31": 19},
    "english-french": {"base": 19, "sft": 20, "dpo": 19, "rlvr": 19, "olmo31": 21},
}
SPLIT = {
    "antonym": "/workspace/data/a_icl/antonym_split.json",
    "english-french": "/workspace/data/a_icl/english_french_split.json",
}
OUT_DIR = "/workspace/data/a_icl/results/pair_patch"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def hendel_prompt(demos: list[tuple[str, str]], query: str) -> str:
    lines = [f"{x} : {y}" for x, y in demos]
    lines.append(f"{query} :")
    return "\n".join(lines)


def sample_demos(pool, rng, k, banned: set[str]):
    choices = [p for p in pool if p[0] not in banned]
    if len(choices) < k:
        choices = list(pool)
    return rng.sample(choices, k)


def label_shuffle(demos, rng):
    ys = [y for _, y in demos]
    for _ in range(8):
        perm = ys[:]
        rng.shuffle(perm)
        if perm != ys or len(set(ys)) == 1:
            break
    return [(x, y2) for (x, _), y2 in zip(demos, perm)]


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


def gold_id(tok, text: str) -> int:
    return tok.encode(" " + text.strip(), add_special_tokens=False)[0]


def load_split(task: str, tok, n_dev: int, n_test: int):
    raw = json.load(open(SPLIT[task]))
    def rows(key):
        out = []
        for row in raw[key]:
            a, b = str(row["input"]).strip(), str(row["output"]).strip()
            if a and b and is_single_output(tok, b):
                out.append((a, b))
        return out

    pool, dev, test = rows("pool"), rows("dev"), rows("test")
    if len(pool) < 8:
        raise RuntimeError(f"{task}: pool too small ({len(pool)})")
    dev, test = dev[:n_dev], test[:n_test]
    if len(dev) < 4 or len(test) < 4:
        raise RuntimeError(f"{task}: dev {len(dev)} test {len(test)}")
    return pool, dev, test


def build_items(pool, dev, test):
    items = []
    for split, rows in (("dev", dev), ("test", test)):
        for idx, (query, gold) in enumerate(rows):
            rng = random.Random(SEED + (0 if split == "dev" else 50_000) + idx)
            demos = sample_demos(pool, rng, 5, {query})
            shuf = label_shuffle(demos, random.Random(SEED + 90_000 + (0 if split == "dev" else 50_000) + idx))
            items.append(
                {
                    "split": split,
                    "idx": idx,
                    "query": query,
                    "gold": gold.strip().lower(),
                    "clean": hendel_prompt(demos, query),
                    "shuffled": hendel_prompt(shuf, query),
                    "zero": f"{query} :",
                }
            )
    return items


def load_model(path: str):
    log(f"loading {path}")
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
    model.config.use_cache = False
    n_layers = model.config.num_hidden_layers
    hidden = model.config.hidden_size
    if n_layers != N_LAYERS or hidden != HIDDEN:
        log(f"unexpected shape layers={n_layers} hidden={hidden}")
    return model, tok


def layers_of(model):
    return model.model.layers


def left_position_ids(mask: torch.Tensor) -> torch.Tensor:
    """RoPE ids for a left-padded batch.

    Real tokens occupy 0..L-1, the same ids an unpadded forward uses.
    Pad slots are filled with 0; the attention mask keeps them out of the sum.
    Olmo 3's YaRN is not a free absolute offset in bf16, so leaving the
    model's default arange (pads consume positions) changes short-prompt logits.
    """
    pos = mask.long().cumsum(dim=1) - 1
    return pos.masked_fill(mask.long() == 0, 0)


def encode(tok, texts: list[str], position_mode: str = "aligned"):
    tok.padding_side = "left"
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
    ids = enc["input_ids"]
    mask = enc["attention_mask"]
    if position_mode == "legacy":
        # Sep 23-26 runs. Pads shift RoPE. Matches run_base_abc.encode_left.
        return ids, mask, None
    if position_mode == "aligned":
        return ids, mask, left_position_ids(mask)
    raise ValueError(position_mode)


def hidden_of(out):
    return out[0] if isinstance(out, tuple) else out


def score_logits(logits: torch.Tensor, gold_ids: torch.Tensor):
    """logits [B,V] float, gold_ids [B] on the same device."""
    gold_logit = logits.gather(1, gold_ids[:, None]).squeeze(1)
    rank = (logits > gold_logit[:, None]).sum(dim=-1) + 1
    pred = logits.argmax(dim=-1)
    return gold_logit, rank, pred


def decode_hits(tok, pred_ids: list[int], golds: list[str], gold_ids: list[int]):
    table = {}
    hits, token_hits, texts = [], [], []
    for pid, gold, gid in zip(pred_ids, golds, gold_ids):
        if pid not in table:
            table[pid] = tok.decode([pid], skip_special_tokens=True).strip().lower()
        text = table[pid]
        texts.append(text)
        hits.append(int(text == gold))
        token_hits.append(int(pid == gid))
    return hits, token_hits, texts


def run_forward(
    model,
    tok,
    prompts,
    gold_ids,
    batch_size: int,
    cache_layers: list[int] | None,
    patch: dict | None,
    patch_at: str = "last",
    position_mode: str = "aligned",
):
    """Return gold_logit, rank, pred_id, and optional cached last-token residuals.

    patch maps layer index -> float CPU tensor [N, H] aligned with prompts.
    The cached vector is always the clean prompt's last token. patch_at says
    where that vector is written in the corrupt forward: "last" or "first".
    """
    n = len(prompts)
    hidden = model.config.hidden_size
    gold_logit = torch.empty(n, dtype=torch.float32)
    rank = torch.empty(n, dtype=torch.int32)
    pred = torch.empty(n, dtype=torch.long)
    cached = None
    if cache_layers is not None:
        cached = {li: torch.empty(n, hidden, dtype=torch.float32) for li in cache_layers}

    handles = []
    bucket: dict[int, torch.Tensor] = {}

    def make_cache(li):
        def hook(_m, _i, out):
            h = hidden_of(out)
            # Copy now. The activation buffer is reused after the layer returns.
            bucket[li] = h[:, -1, :].detach().to(dtype=torch.float32, device="cpu")

        return hook

    def make_patch(li, vec, where):
        def hook(_m, _i, out):
            h = hidden_of(out)
            vv = vec.to(device=h.device, dtype=h.dtype)
            h2 = h.clone()
            if where == "last":
                h2[:, -1, :] = vv
            elif where == "add_last":
                vv = vv.to(dtype=h2.dtype)
                h2[:, -1, :] = h2[:, -1, :] + vv
            else:
                # where is the first real token of each row. Later tokens can read it.
                b = torch.arange(h2.shape[0], device=h2.device)
                h2[b, where, :] = vv
            if isinstance(out, tuple):
                return (h2,) + out[1:]
            return h2

        return hook

    if cache_layers is not None:
        for li in cache_layers:
            handles.append(layers_of(model)[li].register_forward_hook(make_cache(li)))

    bs = batch_size
    done = 0
    while done < n:
        step = min(bs, n - done)
        batch = prompts[done : done + step]
        gids = torch.tensor(gold_ids[done : done + step], dtype=torch.long, device=model.device)
        ids, mask, pos = encode(tok, batch, position_mode)
        ids = ids.to(model.device)
        mask = mask.to(model.device)
        if pos is not None:
            pos = pos.to(model.device)
        patch_handles = []
        if patch is not None:
            if patch_at == "first":
                where = (mask == 0).sum(dim=1).to(model.device)
            elif patch_at in ("last", "add_last"):
                where = patch_at
            else:
                raise ValueError(patch_at)
            for li, mat in patch.items():
                vec = mat[done : done + step]
                patch_handles.append(layers_of(model)[li].register_forward_hook(make_patch(li, vec, where)))
        try:
            kw = dict(input_ids=ids, attention_mask=mask, use_cache=False)
            if pos is not None:
                kw["position_ids"] = pos
            with torch.inference_mode():
                logits = model(**kw).logits[:, -1, :].float()
            gl, rk, pr = score_logits(logits, gids)
            gold_logit[done : done + step] = gl.detach().cpu()
            rank[done : done + step] = rk.detach().cpu().to(torch.int32)
            pred[done : done + step] = pr.detach().cpu()
            if cached is not None:
                if len(bucket) != len(cache_layers):
                    raise RuntimeError(f"captured {len(bucket)} layers, expected {len(cache_layers)}")
                for li in cache_layers:
                    cached[li][done : done + step] = bucket[li]
                bucket.clear()
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            for h in patch_handles:
                h.remove()
            patch_handles.clear()
            bucket.clear()
            torch.cuda.empty_cache()
            if bs == 1:
                raise
            bs = max(1, bs // 2)
            log(f"OOM, batch size -> {bs}")
            continue
        finally:
            for h in patch_handles:
                h.remove()
        done += step
    for h in handles:
        h.remove()
    return gold_logit, rank, pred, cached


def pack_metrics(gold_logit, rank, pred, golds, gold_ids, tok, baseline_logit=None, baseline_rr=None):
    hits, token_hits, texts = decode_hits(tok, pred.tolist(), golds, gold_ids)
    rr = 1.0 / rank.float()
    out = {
        "decode_accuracy": float(sum(hits) / len(hits)),
        "token_accuracy": float(sum(token_hits) / len(token_hits)),
        "mean_gold_logit": float(gold_logit.mean()),
        "mean_rr": float(rr.mean()),
        "mean_rank": float(rank.float().mean()),
        "n": len(hits),
    }
    if baseline_logit is not None:
        dlogit = gold_logit - baseline_logit
        drr = rr - baseline_rr
        out["mean_dlogit"] = float(dlogit.mean())
        out["se_dlogit"] = float(dlogit.std(unbiased=True) / (len(dlogit) ** 0.5))
        out["mean_drr"] = float(drr.mean())
        out["se_drr"] = float(drr.std(unbiased=True) / (len(drr) ** 0.5))
    out["examples"] = [
        {"gold": g, "pred": t} for g, t in list(zip(golds, texts))[:6]
    ]
    return out, hits, token_hits, rr


def combo_key(i: int, j: int) -> str:
    a, b = (i, j) if i <= j else (j, i)
    return f"{a}+{b}"


def window_layers(best: int, n_layers: int, radius: int) -> list[int]:
    lo = max(0, best - radius)
    hi = min(n_layers - 1, best + radius)
    return list(range(lo, hi + 1))


def summarize_side(keys, dlogit, drr, hits, token_hits, dev_idx, test_idx, layers, center: int):
    """dlogit/drr/hits: tensors [C, N]."""

    def mean_on(idx, vec):
        return float(vec[idx].mean())

    def se_on(idx, vec):
        sl = vec[idx]
        return float(sl.std(unbiased=True) / (len(sl) ** 0.5))

    dev_d = {k: mean_on(dev_idx, dlogit[c]) for c, k in enumerate(keys)}
    singles = [k for k in keys if k.split("+")[0] == k.split("+")[1]]
    pairs = [k for k in keys if k.split("+")[0] != k.split("+")[1]]

    def choose(cands, scores):
        return max(cands, key=lambda k: (scores[k], -int(k.split("+")[0]), -int(k.split("+")[1])))

    best_single = choose(singles, dev_d)
    best_pair = choose(pairs, dev_d)
    test_d = {k: mean_on(test_idx, dlogit[c]) for c, k in enumerate(keys)}
    oracle_pair = choose(pairs, test_d)

    def block(key):
        c = keys.index(key)
        i, j = (int(x) for x in key.split("+"))
        return {
            "layers": [i, j],
            "dev_dlogit": dev_d[key],
            "test_dlogit": mean_on(test_idx, dlogit[c]),
            "test_dlogit_se": se_on(test_idx, dlogit[c]),
            "test_drr": mean_on(test_idx, drr[c]),
            "test_drr_se": se_on(test_idx, drr[c]),
            "test_decode_accuracy": mean_on(test_idx, hits[c].float()),
            "test_token_accuracy": mean_on(test_idx, token_hits[c].float()),
            "dev_decode_accuracy": mean_on(dev_idx, hits[c].float()),
        }

    single_block = block(best_single)
    pair_block = block(best_pair)
    i, j = pair_block["layers"]
    di = block(combo_key(i, i))
    dj = block(combo_key(j, j))
    pair_block["members_test_dlogit"] = {str(i): di["test_dlogit"], str(j): dj["test_dlogit"]}
    pair_block["test_excess_over_best_single"] = pair_block["test_dlogit"] - single_block["test_dlogit"]
    pair_block["test_excess_over_own_members"] = pair_block["test_dlogit"] - max(di["test_dlogit"], dj["test_dlogit"])
    pair_block["test_synergy_vs_sum"] = pair_block["test_dlogit"] - di["test_dlogit"] - dj["test_dlogit"]
    # Paired SE of (pair - selected single) on the test items.
    c_pair = keys.index(best_pair)
    c_single = keys.index(best_single)
    delta = dlogit[c_pair, test_idx] - dlogit[c_single, test_idx]
    pair_block["test_excess_over_best_single_se"] = float(delta.std(unbiased=True) / (len(delta) ** 0.5))

    n_beat = 0
    n_super = 0
    later_gap = []
    for key in pairs:
        a, b = (int(x) for x in key.split("+"))
        dp = dev_d[key]
        da, db = dev_d[combo_key(a, a)], dev_d[combo_key(b, b)]
        n_beat += int(dp > da and dp > db)
        n_super += int(dp > da + db)
        later = max(a, b)
        later_gap.append(abs(test_d[key] - test_d[combo_key(later, later)]))

    # Five layers around the prior best (best ± 2). Re-select inside that window.
    inner = [L for L in layers if abs(L - center) <= 2]
    inner_singles = [combo_key(L, L) for L in inner]
    inner_pairs = [combo_key(a, b) for a, b in combinations(inner, 2)]
    inner_single = choose(inner_singles, dev_d)
    inner_pair = choose(inner_pairs, dev_d)
    inner_pair_block = block(inner_pair)
    inner_single_block = block(inner_single)
    ia, ib = inner_pair_block["layers"]
    ida, idb = block(combo_key(ia, ia)), block(combo_key(ib, ib))
    inner_pair_block["test_excess_over_best_single"] = (
        inner_pair_block["test_dlogit"] - inner_single_block["test_dlogit"]
    )
    inner_pair_block["test_synergy_vs_sum"] = (
        inner_pair_block["test_dlogit"] - ida["test_dlogit"] - idb["test_dlogit"]
    )

    return {
        "best_single": single_block,
        "best_pair": pair_block,
        "oracle_test_best_pair": block(oracle_pair),
        "n_pairs": len(pairs),
        "n_pairs_beating_both_singles_on_dev": n_beat,
        "n_pairs_superadditive_on_dev": n_super,
        "mean_abs_pair_minus_later_single_test": float(sum(later_gap) / len(later_gap)),
        "max_abs_pair_minus_later_single_test": float(max(later_gap)),
        "inner_radius2": {
            "layers": inner,
            "best_single": inner_single_block,
            "best_pair": inner_pair_block,
        },
        "grid_dev_dlogit": {k: dev_d[k] for k in keys},
        "grid_test_dlogit": test_d,
        "grid_test_drr": {k: mean_on(test_idx, drr[keys.index(k)]) for k in keys},
        "grid_test_decode_accuracy": {k: mean_on(test_idx, hits[keys.index(k)].float()) for k in keys},
    }


def save_heatmap(path: str, layers: list[int], grid: dict, title: str):
    try:
        from PIL import Image, ImageDraw
    except Exception as exc:
        log(f"heatmap skipped: {exc}")
        return
    n = len(layers)
    cell = 36
    left, top = 48, 28
    W, H = left + cell * n + 16, top + cell * n + 36
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    vals = []
    mat = [[0.0] * n for _ in range(n)]
    for a, la in enumerate(layers):
        for b, lb in enumerate(layers):
            key = combo_key(la, lb)
            v = grid.get(key)
            if v is None:
                continue
            mat[a][b] = v
            vals.append(v)
    if not vals:
        return
    lo, hi = min(vals), max(vals)
    span = hi - lo if hi > lo else 1.0

    def color(v):
        t = (v - lo) / span
        # white (low) -> dark red (high)
        r = int(255)
        g = int(255 * (1 - t))
        b = int(255 * (1 - t))
        return (r, g, b)

    for a in range(n):
        for b in range(n):
            x0, y0 = left + b * cell, top + a * cell
            draw.rectangle([x0, y0, x0 + cell - 2, y0 + cell - 2], fill=color(mat[a][b]))
    for a, la in enumerate(layers):
        draw.text((4, top + a * cell + 10), str(la), fill=(0, 0, 0))
        draw.text((left + a * cell + 8, 8), str(la), fill=(0, 0, 0))
    draw.text((left, H - 24), f"{title}  min {lo:.2f}  max {hi:.2f}", fill=(0, 0, 0))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    img.save(path)
    log(f"wrote {path}")


def finish_cheap(
    model, tok, tag, task, model_name, items, dev_idx, test_idx, golds, gids, prompts,
    z_logit, z_rank, z_pred, zero_cache, clean_cache, c_logit, c_rank, c_pred,
    prior, position_mode, batch_size, zero_test, icl_test, t0,
):
    """Mean vector and one per-example replace, both at the prior best layer.

    This is the cheap check. It does not rerun the layer-pair grid.
    legacy should land on the Sep 23 antonym band (about 0.63-0.70).
    aligned is the unpadded-matching frame and will not, until the vector
    is extracted again in that frame.
    """
    li = prior
    n = len(items)
    gl, rk, pr, _ = run_forward(
        model, tok, prompts, gids, batch_size, None, {li: clean_cache[li]}, patch_at="last",
        position_mode=position_mode,
    )
    hits, _, _ = decode_hits(tok, pr.tolist(), golds, gids)
    hit_t = torch.tensor(hits, dtype=torch.float32)
    dlogit = gl - z_logit
    single = {
        "layer": li,
        "test_decode_accuracy": float(hit_t[test_idx].mean()),
        "test_dlogit": float(dlogit[test_idx].mean()),
        "dev_dlogit": float(dlogit[dev_idx].mean()),
    }
    slug = task.replace("-", "_")
    vec_cands = [
        f"/workspace/data/a_icl/results/{slug}_task_vector_{tag}.pt",
        f"/workspace/data/a_icl/results/{slug}_task_vector.pt",
    ]
    vec_path = next((p for p in vec_cands if os.path.exists(p)), None)
    hendel = None
    if vec_path is not None:
        mean = torch.load(vec_path, map_location="cpu", weights_only=False)["task"].float()
        vec = mean[li][None, :].expand(n, -1).contiguous()
        gl, rk, pr, _ = run_forward(
            model, tok, prompts, gids, batch_size, None, {li: vec}, position_mode=position_mode,
        )
        hits, _, _ = decode_hits(tok, pr.tolist(), golds, gids)
        hit_t = torch.tensor(hits, dtype=torch.float32)
        dlogit = gl - z_logit
        hendel = {
            "vector": vec_path,
            "layer": li,
            "test_decode_accuracy": float(hit_t[test_idx].mean()),
            "test_dlogit": float(dlogit[test_idx].mean()),
            "dev_decode_accuracy": float(hit_t[dev_idx].mean()),
        }
        log(
            f"CHEAP {task} {tag} {position_mode} L{li} "
            f"zero {zero_test['decode_accuracy']:.3f} "
            f"mean {hendel['test_decode_accuracy']:.3f} "
            f"per-example {single['test_decode_accuracy']:.3f} "
            f"5shot {icl_test['decode_accuracy']:.3f}"
        )
    else:
        log(f"no mean vector in {vec_cands}")
    result = {
        "task": task,
        "tag": tag,
        "model": model_name,
        "cheap": True,
        "position_mode": position_mode,
        "prior_best_layer": prior,
        "n_dev": int(dev_idx.numel()),
        "n_test": int(test_idx.numel()),
        "zero_shot_test": zero_test,
        "five_shot_test": icl_test,
        "per_example_replace": single,
        "hendel_mean_at_prior": hendel,
        "seconds": round(time.time() - t0, 1),
        "note": (
            "legacy matches the Sep 23-26 extractor (run_base_abc, no position_ids). "
            "aligned matches an unpadded forward. Do not compare a legacy vector "
            "scored under aligned to the Sep 23 accuracies."
        ),
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    out_json = os.path.join(OUT_DIR, f"{slug}_{tag}_{position_mode}_cheap.json")
    with open(out_json, "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    log(f"wrote {out_json}")
    return result


def run_task(
    model, tok, tag: str, task: str, model_name: str, n_dev: int, n_test: int, batch_size: int,
    position_mode: str = "aligned", cheap: bool = False,
):
    prior = PRIOR_BEST[task][tag]
    layers = window_layers(prior, model.config.num_hidden_layers, RADIUS)
    pool, dev, test = load_split(task, tok, n_dev, n_test)
    items = build_items(pool, dev, test)
    dev_idx = torch.tensor([i for i, it in enumerate(items) if it["split"] == "dev"])
    test_idx = torch.tensor([i for i, it in enumerate(items) if it["split"] == "test"])
    golds = [it["gold"] for it in items]
    gids = [gold_id(tok, it["gold"]) for it in items]
    log(
        f"=== {task} {tag} window {layers[0]}-{layers[-1]} "
        f"(prior {prior}) dev {len(dev)} test {len(test)} ==="
    )
    probe = items[0]["clean"]
    last = tok.decode([tok.encode(probe, add_special_tokens=False)[-1]])
    log(f"clean last token {last!r} example query {items[0]['query']!r}")
    if ":" not in last:
        raise RuntimeError(f"prompt does not end on colon, got {last!r}")

    t0 = time.time()
    cache_layers = [prior] if cheap else layers
    log(f"zero-shot baseline  position_mode={position_mode} cheap={cheap}")
    z_logit, z_rank, z_pred, zero_cache = run_forward(
        model, tok, [it["zero"] for it in items], gids, batch_size, cache_layers, None,
        position_mode=position_mode,
    )
    z_rr = 1.0 / z_rank.float()
    log("clean 5-shot cache")
    c_logit, c_rank, c_pred, clean_cache = run_forward(
        model, tok, [it["clean"] for it in items], gids, max(1, batch_size // 2), cache_layers, None,
        position_mode=position_mode,
    )
    shuf_cache = None
    if not cheap:
        log("shuffled 5-shot cache")
        _s_logit, _s_rank, _s_pred, shuf_cache = run_forward(
            model, tok, [it["shuffled"] for it in items], gids, max(1, batch_size // 2), layers, None,
            position_mode=position_mode,
        )

    zero_test, _, _, _ = pack_metrics(
        z_logit[test_idx], z_rank[test_idx], z_pred[test_idx],
        [golds[i] for i in test_idx.tolist()], [gids[i] for i in test_idx.tolist()], tok,
    )
    icl_test, _, _, _ = pack_metrics(
        c_logit[test_idx], c_rank[test_idx], c_pred[test_idx],
        [golds[i] for i in test_idx.tolist()], [gids[i] for i in test_idx.tolist()], tok,
    )
    log(
        f"baselines test zero acc {zero_test['decode_accuracy']:.3f} "
        f"5shot acc {icl_test['decode_accuracy']:.3f} "
        f"logit {zero_test['mean_gold_logit']:.2f} -> {icl_test['mean_gold_logit']:.2f}"
    )

    if cheap:
        return finish_cheap(
            model, tok, tag, task, model_name, items, dev_idx, test_idx, golds, gids,
            prompts_zero := [it["zero"] for it in items],
            z_logit, z_rank, z_pred, zero_cache, clean_cache, c_logit, c_rank, c_pred,
            prior, position_mode, batch_size, zero_test, icl_test, t0,
        )

    keys = [combo_key(i, i) for i in layers]
    keys += [combo_key(a, b) for a, b in combinations(layers, 2)]
    n, c = len(items), len(keys)
    task_dlogit = torch.empty(c, n)
    task_drr = torch.empty(c, n)
    task_hit = torch.empty(c, n, dtype=torch.int8)
    task_tok = torch.empty(c, n, dtype=torch.int8)
    shuf_dlogit = torch.empty(c, n)
    shuf_drr = torch.empty(c, n)
    shuf_hit = torch.empty(c, n, dtype=torch.int8)
    shuf_tok = torch.empty(c, n, dtype=torch.int8)

    prompts = [it["zero"] for it in items]
    # Adding (clean - zero) at the last token. A single layer then matches
    # replacement with the clean residual. A second layer is added on top of
    # the stream that already absorbed the first write, so the pair is not
    # erased by the causal mask. Plain replacement at two last-token sites
    # collapses to the later layer and cannot show a two-layer effect.
    log("pair grid, add clean-minus-zero at the last token")

    def directions(cache):
        return {li: cache[li] - zero_cache[li] for li in cache}

    task_dir = directions(clean_cache)
    shuf_dir = directions(shuf_cache)
    for ci, key in enumerate(keys):
        a, b = (int(x) for x in key.split("+"))
        patch_layers = [a] if a == b else [a, b]
        for name, direc, dlogit_m, drr_m, hit_m, tok_m in (
            ("task", task_dir, task_dlogit, task_drr, task_hit, task_tok),
            ("shuf", shuf_dir, shuf_dlogit, shuf_drr, shuf_hit, shuf_tok),
        ):
            patch = {li: direc[li] for li in patch_layers}
            gl, rk, pr, _ = run_forward(
                model, tok, prompts, gids, batch_size, None, patch, patch_at="add_last",
                position_mode=position_mode,
            )
            rr = 1.0 / rk.float()
            hits, token_hits, _ = decode_hits(tok, pr.tolist(), golds, gids)
            dlogit_m[ci] = gl - z_logit
            drr_m[ci] = rr - z_rr
            hit_m[ci] = torch.tensor(hits, dtype=torch.int8)
            tok_m[ci] = torch.tensor(token_hits, dtype=torch.int8)
        if ci % 5 == 0 or ci + 1 == c:
            dev_mean = float(task_dlogit[ci, dev_idx].mean())
            log(f"  combo {ci + 1}/{c} {key} dev dlogit {dev_mean:.3f}  elapsed {time.time() - t0:.0f}s")

    log("last-token singles, the Hendel site")
    last_singles = {}
    for li in layers:
        gl, rk, pr, _ = run_forward(
            model, tok, prompts, gids, batch_size, None, {li: clean_cache[li]}, patch_at="last",
            position_mode=position_mode,
        )
        hits, _, _ = decode_hits(tok, pr.tolist(), golds, gids)
        hit_t = torch.tensor(hits, dtype=torch.float32)
        dlogit = gl - z_logit
        last_singles[str(li)] = {
            "dev_dlogit": float(dlogit[dev_idx].mean()),
            "test_dlogit": float(dlogit[test_idx].mean()),
            "test_decode_accuracy": float(hit_t[test_idx].mean()),
        }
    last_best = max(last_singles, key=lambda k: last_singles[k]["dev_dlogit"])
    log(
        f"last-token dev-best L{last_best} test acc {last_singles[last_best]['test_decode_accuracy']:.3f} "
        f"dlogit {last_singles[last_best]['test_dlogit']:.3f}"
    )

    # Hendel mean vector, same items, each layer in the window, last-token replace.
    slug = task.replace("-", "_")
    vec_cands = [
        f"/workspace/data/a_icl/results/{slug}_task_vector_{tag}.pt",
        f"/workspace/data/a_icl/results/{slug}_task_vector.pt",
    ]
    vec_path = next((p for p in vec_cands if os.path.exists(p)), None)
    hendel = None
    if vec_path is not None:
        mean = torch.load(vec_path, map_location="cpu", weights_only=False)["task"].float()
        h_dlogit = {}
        h_acc = {}
        h_dev = {}
        for li in layers:
            vec = mean[li][None, :].expand(n, -1).contiguous()
            gl, rk, pr, _ = run_forward(
                model, tok, prompts, gids, batch_size, None, {li: vec}, position_mode=position_mode,
            )
            hits, _, _ = decode_hits(tok, pr.tolist(), golds, gids)
            hit_t = torch.tensor(hits, dtype=torch.float32)
            dlogit = gl - z_logit
            h_dev[str(li)] = float(dlogit[dev_idx].mean())
            h_dlogit[str(li)] = float(dlogit[test_idx].mean())
            h_acc[str(li)] = float(hit_t[test_idx].mean())
        dev_best = max(h_dev, key=lambda k: h_dev[k])
        hendel = {
            "vector": vec_path,
            "dev_best_layer": int(dev_best),
            "dev_dlogit_by_layer": h_dev,
            "test_dlogit_by_layer": h_dlogit,
            "test_decode_accuracy_by_layer": h_acc,
            "test_at_dev_best": {
                "layer": int(dev_best),
                "dlogit": h_dlogit[dev_best],
                "decode_accuracy": h_acc[dev_best],
            },
            "test_at_prior_layer": {
                "layer": prior,
                "dlogit": h_dlogit.get(str(prior)),
                "decode_accuracy": h_acc.get(str(prior)),
            },
        }
        log(
            f"hendel mean dev-best L{dev_best} test acc {h_acc[dev_best]:.3f} "
            f"dlogit {h_dlogit[dev_best]:.3f}"
        )
    else:
        log(f"no mean vector in {vec_cands}")

    task_sum = summarize_side(
        keys, task_dlogit, task_drr, task_hit, task_tok, dev_idx, test_idx, layers, prior
    )
    shuf_sum = summarize_side(
        keys, shuf_dlogit, shuf_drr, shuf_hit, shuf_tok, dev_idx, test_idx, layers, prior
    )
    # Control: shuffled activations at the layers selected by the real task.
    sel_single = combo_key(*task_sum["best_single"]["layers"])
    sel_pair = combo_key(*task_sum["best_pair"]["layers"])

    def shuf_at(key):
        c = keys.index(key)
        return {
            "layers": [int(x) for x in key.split("+")],
            "test_dlogit": float(shuf_dlogit[c, test_idx].mean()),
            "test_drr": float(shuf_drr[c, test_idx].mean()),
            "test_decode_accuracy": float(shuf_hit[c, test_idx].float().mean()),
        }

    bp = task_sum["best_pair"]
    bs = task_sum["best_single"]
    log(
        f"SELECTED single {bs['layers']} test dlogit {bs['test_dlogit']:.3f} "
        f"acc {bs['test_decode_accuracy']:.3f} | pair {bp['layers']} "
        f"dlogit {bp['test_dlogit']:.3f} acc {bp['test_decode_accuracy']:.3f} "
        f"excess {bp['test_excess_over_best_single']:.3f} "
        f"synergy {bp['test_synergy_vs_sum']:.3f}"
    )

    # Drop bulky grids from the sibling shuffled copy's duplication of nothing;
    # keep grids, they are the result.
    result = {
        "task": task,
        "tag": tag,
        "model": model_name,
        "protocol": (
            "Per-example activation patching, not a Hendel mean vector. "
            "Clean forward is one 5-shot prompt ending in '{query} :'. "
            "Corrupt forward is '{query} :'. At each chosen layer the "
            "last-token residual is shifted by (clean - zero) at that layer. "
            "One layer then matches replacing the last token with the clean "
            "residual. Two layers both receive that shift, so the later shift "
            "is applied on top of a stream that has already mixed the earlier "
            "one. Replacing the last token at two layers is not used: the "
            "causal mask makes that pair identical to the later layer alone. "
            f"Window is the prior best layer ± {RADIUS}. Best single and best "
            "pair are chosen by mean gold-logit lift on dev, then reported on "
            "test. Shuffled permutes demo outputs. Gold token is the single "
            "token of ' ' + output. decode_accuracy matches the earlier "
            "strip/lower first-token metric. last_token_singles is pure "
            "replacement at the colon, one layer at a time."
        ),
        "position_mode": position_mode,
        "patch_position": "last_token_add_clean_minus_zero",
        "source_position": "clean_last_token",
        "paper": "Bigoulaeva et al. 2026, Patches of Nonlinearity, arXiv:2602.07930",
        "prior_best_layer": prior,
        "radius": RADIUS,
        "window": layers,
        "n_shot": 5,
        "n_dev": int(dev_idx.numel()),
        "n_test": int(test_idx.numel()),
        "n_combos": len(keys),
        "zero_shot_test": zero_test,
        "five_shot_test": icl_test,
        "hendel_mean": hendel,
        "last_token_singles": {
            "dev_best_layer": int(last_best),
            "by_layer": last_singles,
        },
        "task_patch": {
            "best_single": task_sum["best_single"],
            "best_pair": task_sum["best_pair"],
            "oracle_test_best_pair": task_sum["oracle_test_best_pair"],
            "n_pairs": task_sum["n_pairs"],
            "n_pairs_beating_both_singles_on_dev": task_sum["n_pairs_beating_both_singles_on_dev"],
            "n_pairs_superadditive_on_dev": task_sum["n_pairs_superadditive_on_dev"],
            "mean_abs_pair_minus_later_single_test": task_sum["mean_abs_pair_minus_later_single_test"],
            "max_abs_pair_minus_later_single_test": task_sum["max_abs_pair_minus_later_single_test"],
            "inner_radius2": task_sum["inner_radius2"],
            "grid_dev_dlogit": task_sum["grid_dev_dlogit"],
            "grid_test_dlogit": task_sum["grid_test_dlogit"],
            "grid_test_drr": task_sum["grid_test_drr"],
            "grid_test_decode_accuracy": task_sum["grid_test_decode_accuracy"],
        },
        "shuffled_patch": {
            "best_single": shuf_sum["best_single"],
            "best_pair": shuf_sum["best_pair"],
            "n_pairs_beating_both_singles_on_dev": shuf_sum["n_pairs_beating_both_singles_on_dev"],
            "n_pairs_superadditive_on_dev": shuf_sum["n_pairs_superadditive_on_dev"],
            "at_task_selected_single": shuf_at(sel_single),
            "at_task_selected_pair": shuf_at(sel_pair),
            "grid_test_dlogit": shuf_sum["grid_test_dlogit"],
            "grid_test_decode_accuracy": shuf_sum["grid_test_decode_accuracy"],
        },
        "seconds": round(time.time() - t0, 1),
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    slug = task.replace("-", "_")
    out_json = os.path.join(OUT_DIR, f"{slug}_{tag}.json")
    with open(out_json, "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    log(f"wrote {out_json}")
    torch.save(
        {
            "keys": keys,
            "dev_idx": dev_idx,
            "test_idx": test_idx,
            "task_dlogit": task_dlogit,
            "task_drr": task_drr,
            "task_hit": task_hit,
            "shuf_dlogit": shuf_dlogit,
            "shuf_hit": shuf_hit,
            "zero_logit": z_logit,
            "icl_logit": c_logit,
            "golds": golds,
        },
        os.path.join(OUT_DIR, f"{slug}_{tag}.pt"),
    )
    save_heatmap(
        os.path.join(OUT_DIR, "figures", f"{slug}_{tag}_test_dlogit.png"),
        layers,
        task_sum["grid_test_dlogit"],
        f"{task} {tag} test Δlogit",
    )
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--tag", required=True, choices=sorted({t for d in PRIOR_BEST.values() for t in d}))
    p.add_argument("--model-name", required=True)
    p.add_argument("--tasks", default="antonym,english-french")
    p.add_argument("--n-dev", type=int, default=100)
    p.add_argument("--n-test", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--position-mode", choices=("aligned", "legacy"), default="aligned")
    p.add_argument("--cheap", action="store_true",
                   help="Only the prior layer: saved mean vector and one per-example replace. Writes *_cheap.json.")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    random.seed(SEED)
    torch.manual_seed(SEED)
    model, tok = load_model(args.model)
    for task in [t.strip() for t in args.tasks.split(",") if t.strip()]:
        slug = task.replace("-", "_")
        dest = os.path.join(OUT_DIR, f"{slug}_{args.tag}.json")
        if os.path.exists(dest) and not args.force and not args.cheap:
            log(f"skip existing {dest}")
            continue
        run_task(
            model, tok, args.tag, task, args.model_name, args.n_dev, args.n_test, args.batch_size,
            position_mode=args.position_mode, cheap=args.cheap,
        )
    log("TASKS_DONE")


if __name__ == "__main__":
    main()
