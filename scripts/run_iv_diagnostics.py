#!/usr/bin/env python3
"""Two cheap checks on the Bigoulaeva-style instruction patch (base only).

1. Write the residual taken from an instruction sentence back onto that same
   sentence, same layer, same token. The next-token logits have to match a
   forward that was not patched. This uses run_iv_patch.run_target.

2. On the same first-token patch as run_iv_patch, split the test queries into
   one-token and multi-token and report reciprocal-rank lift for the real
   instruction, the repeat-word instruction, and a norm-matched random vector.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import torch

from run_iv_patch import (
    INSTRUCTION,
    MISMATCH,
    PRIOR_BEST,
    RADIUS,
    cache_last,
    combo_list,
    load_rows,
    run_target,
)
from run_pair_patch import HIDDEN, decode_hits, gold_id, left_position_ids, load_model, log

SEED = 41
OUT_DIR = "/workspace/data/a_icl/results/iv_patch"
PROBE_LAYERS = [0, 7, 14, 19, 24, 31, 48, 61, 63]


def logits_of(model, tok, texts, layers, vectors, where: str) -> torch.Tensor:
    """Next-token logits from the production patch path. One batch."""
    box: dict = {}

    def grab(_module, _inputs, output):
        logits = output.logits if hasattr(output, "logits") else output[0]
        box["logits"] = logits[:, -1, :].detach().float().cpu()

    handle = model.register_forward_hook(grab)
    try:
        gids = [int(tok.eos_token_id)] * len(texts)
        run_target(model, tok, texts, gids, list(layers), vectors, where, batch_size=max(1, len(texts)))
    finally:
        handle.remove()
    if "logits" not in box or box["logits"].shape[0] != len(texts):
        raise RuntimeError(f"logit hook saw {box.get('logits', None) and tuple(box['logits'].shape)}")
    return box["logits"]


def logit_diff(a: torch.Tensor, b: torch.Tensor) -> dict:
    d = (a - b).abs()
    return {
        "max_abs": float(d.max()),
        "mean_abs": float(d.mean()),
        "argmax_equal": bool(torch.equal(a.argmax(dim=-1), b.argmax(dim=-1))),
    }


def top_token(tok, logits: torch.Tensor) -> str:
    idx = int(logits.view(-1, logits.shape[-1])[0].argmax())
    return tok.decode([idx])


def cache_first(model, tok, texts: list[str], layers: list[int]) -> dict[int, torch.Tensor]:
    """First real token, same index run_target writes. Returns layer -> [N, H] float cpu."""
    tok.padding_side = "left"
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
    ids = enc["input_ids"].to(model.device)
    mask = enc["attention_mask"].to(model.device)
    pos = left_position_ids(mask)
    first = (mask == 0).sum(dim=1)
    store = {li: [] for li in layers}

    def make(li):
        def hook(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            cols = [h[b, int(first[b]), :].detach().float().cpu() for b in range(h.shape[0])]
            store[li].append(torch.stack(cols, 0))

        return hook

    handles = [model.model.layers[li].register_forward_hook(make(li)) for li in layers]
    try:
        with torch.inference_mode():
            model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return {li: torch.cat(chunks, 0) for li, chunks in store.items()}


def index_audit(model, tok, texts: list[str], layer: int) -> dict:
    """Check that the first-token index is not the left-pad slot."""
    tok.padding_side = "left"
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
    ids = enc["input_ids"].to(model.device)
    mask = enc["attention_mask"].to(model.device)
    pos = left_position_ids(mask)
    first = (mask == 0).sum(dim=1)
    seen = {}

    def hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        seen["h"] = h.detach().float().cpu()
        seen["out_type"] = type(out).__name__

    handle = model.model.layers[layer].register_forward_hook(hook)
    try:
        with torch.inference_mode():
            model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False)
    finally:
        handle.remove()
    h = seen["h"]
    first_cpu = first.tolist()
    rows = []
    for b, fi in enumerate(first_cpu):
        pos0 = h[b, 0]
        at = h[b, int(fi)]
        rows.append(
            {
                "length": int(mask[b].sum()),
                "first_index": int(fi),
                "pos0_vs_first_max_abs": float((pos0 - at).abs().max()) if int(fi) != 0 else 0.0,
            }
        )
    return {"layer": layer, "out_type": seen["out_type"], "rows": rows, "position_ids": pos.tolist()}


def writeback_own(model, tok, texts: list[str], layers: list[int], where: str) -> dict:
    """Capture each row's own residual and write it back through the same index formula."""
    tok.padding_side = "left"
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
    ids = enc["input_ids"].to(model.device)
    mask = enc["attention_mask"].to(model.device)
    pos = left_position_ids(mask)
    first = (mask == 0).sum(dim=1)
    captured: dict[int, torch.Tensor] = {}
    landed = {}

    def capture(li):
        def hook(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            if where == "last":
                captured[li] = h[:, -1, :].detach().float().cpu()
            else:
                captured[li] = torch.stack(
                    [h[b, int(first[b]), :].detach().float().cpu() for b in range(h.shape[0])], 0
                )

        return hook

    handles = [model.model.layers[li].register_forward_hook(capture(li)) for li in layers]
    try:
        with torch.inference_mode():
            base_logits = model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False).logits[:, -1, :].float().cpu()
    finally:
        for h in handles:
            h.remove()

    def patch(li):
        vec = captured[li].to(device=model.device, dtype=torch.bfloat16)

        def hook(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            if where == "last":
                h[:, -1, :] = vec
                got = h[:, -1, :].detach().float().cpu()
            else:
                for b in range(h.shape[0]):
                    h[b, int(first[b]), :] = vec[b]
                got = torch.stack([h[b, int(first[b]), :].detach().float().cpu() for b in range(h.shape[0])], 0)
            landed[li] = float((got - captured[li]).abs().max())
            if isinstance(out, tuple):
                return (h,) + out[1:]
            return h

        return hook

    handles = [model.model.layers[li].register_forward_hook(patch(li)) for li in layers]
    try:
        with torch.inference_mode():
            patched = model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False).logits[:, -1, :].float().cpu()
    finally:
        for h in handles:
            h.remove()
    diff = logit_diff(patched, base_logits)
    diff["write_lands_max_abs"] = max(landed.values()) if landed else None
    diff["n"] = len(texts)
    return diff


def passes(diff: dict, noise_max: float) -> bool:
    limit = max(5.0 * noise_max, 1e-3)
    return bool(diff["argmax_equal"]) and diff["max_abs"] <= limit


def run_self(model, tok) -> dict:
    sentences = [(name, text) for name, text in INSTRUCTION.items()] + [("mismatch", MISMATCH)]
    antonym = INSTRUCTION["antonym"]
    a = logits_of(model, tok, [antonym], [], None, "last")
    b = logits_of(model, tok, [antonym], [], None, "last")
    noise = logit_diff(a, b)
    noise["top"] = top_token(tok, a)
    log(f"noise floor max_abs {noise['max_abs']:.3e} argmax_equal {noise['argmax_equal']} top {noise['top']!r}")

    cases = []

    def add(name, site, layers, setting, diff, extra=None):
        rec = {
            "name": name,
            "site": site,
            "layers": list(layers),
            "setting": setting,
            "pass": passes(diff, noise["max_abs"]),
            **diff,
        }
        if extra:
            rec.update(extra)
        cases.append(rec)
        flag = "ok" if rec["pass"] else "FAIL"
        log(
            f"  {flag} {setting} {name} {site} {list(layers)} "
            f"max_abs {diff['max_abs']:.3e} argmax_equal {diff['argmax_equal']}"
        )

    for name, text in sentences:
        base = logits_of(model, tok, [text], [], None, "last")
        last = cache_last(model, tok, [text], PROBE_LAYERS)
        last = {li: last[li][0] for li in PROBE_LAYERS}
        first = cache_first(model, tok, [text], PROBE_LAYERS)
        first = {li: first[li][0] for li in PROBE_LAYERS}
        # Float32 round-trip back to bf16 and up again, on one captured vector.
        rt = last[19].to(dtype=torch.bfloat16).float()
        roundtrip = float((rt - last[19]).abs().max())
        for site, cached in (("last", last), ("first", first)):
            for li in PROBE_LAYERS:
                patched = logits_of(model, tok, [text], [li], {li: cached[li]}, site)
                diff = logit_diff(patched, base)
                add(
                    name,
                    site,
                    [li],
                    "solo_production",
                    diff,
                    {"top_unpatched": top_token(tok, base), "top_patched": top_token(tok, patched), "bf16_roundtrip_max_abs": roundtrip},
                )
        for site, cached in (("last", last), ("first", first)):
            layers = [14, 19]
            patched = logits_of(model, tok, [text], layers, {li: cached[li] for li in layers}, site)
            add(name, site, layers, "solo_production_pair", logit_diff(patched, base))

    # A vector taken from a batch of 1, written into four copies of the same
    # sentence. This is not the identity test: the two forwards need not match
    # bitwise. The residual gap is recorded so a logit move can be attributed.
    text = antonym
    copies = [text] * 4
    base = logits_of(model, tok, copies, [], None, "last")
    solo_last = cache_last(model, tok, [text], [19])[19][0]
    batch_last = cache_last(model, tok, copies, [19])[19]
    solo_first = cache_first(model, tok, [text], [19])[19][0]
    batch_first = cache_first(model, tok, copies, [19])[19]
    cross_batch = {
        "last_residual_max_abs": float((batch_last - solo_last).abs().max()),
        "first_residual_max_abs": float((batch_first - solo_first).abs().max()),
    }
    for site, cached in (("last", solo_last), ("first", solo_first)):
        patched = logits_of(model, tok, copies, [19], {19: cached}, site)
        add("antonym", site, [19], "cross_batch_from_solo", logit_diff(patched, base))
    for site in ("last", "first"):
        diff = writeback_own(model, tok, copies, [19], site)
        add("antonym", site, [19], "own_writeback_batch4", diff)

    # Production path under left padding: the unpadded residual written into a mixed batch.
    mixed = [text, "hi", "alpha beta gamma delta"]
    solo = logits_of(model, tok, [text], [], None, "last")
    for site, cache_fn in (("last", cache_last), ("first", cache_first)):
        cached = cache_fn(model, tok, [text], [19])[19][0]
        patched = logits_of(model, tok, mixed, [19], {19: cached}, site)
        add("antonym", site, [19], "padded_batch_row0", logit_diff(patched[0], solo[0]))

    # Own residual, mixed lengths, both sites. This is the eval batch shape.
    queries = ["root", "manual", "transparency", "hot", "ineligible", "a", "concurrent", "tip"]
    for site in ("last", "first"):
        diff = writeback_own(model, tok, queries, [19], site)
        add("mixed_queries", site, [19], "own_writeback", diff)
        diff = writeback_own(model, tok, queries, [14, 19], site)
        add("mixed_queries", site, [14, 19], "own_writeback_pair", diff)
    for site in ("last", "first"):
        diff = writeback_own(model, tok, [text], [19], site)
        add("antonym", site, [19], "own_writeback", diff)

    audit = index_audit(model, tok, mixed, 19)
    log(f"index audit {audit['rows']} out_type {audit['out_type']}")

    # padded_batch_row0 writes an unpadded residual into a padded batch. A miss
    # there can be padding, not the hook. The gate is write-back onto the same forward.
    core = {
        "solo_production",
        "solo_production_pair",
        "own_writeback",
        "own_writeback_pair",
        "own_writeback_batch4",
    }
    failed = [c for c in cases if c["setting"] in core and not c["pass"]]
    padded_failed = [c for c in cases if c["setting"] in ("padded_batch_row0", "cross_batch_from_solo") and not c["pass"]]
    result = {
        "noise_floor": noise,
        "cross_batch_residual": cross_batch,
        "n_cases": len(cases),
        "n_failed_core": len(failed),
        "n_failed_padded": len(padded_failed),
        "failed": [{k: c[k] for k in ("name", "site", "layers", "setting", "max_abs", "argmax_equal")} for c in failed],
        "padded_failed": [
            {k: c[k] for k in ("name", "site", "layers", "setting", "max_abs", "argmax_equal")} for c in padded_failed
        ],
        "index_audit": audit,
        "cases": cases,
        "all_passed": not failed,
    }
    n_core = sum(1 for c in cases if c["setting"] in core)
    log(f"self-test core {n_core - len(failed)}/{n_core} passed; padded mismatches {len(padded_failed)}")
    return result


def token_lengths(tok, prompts: list[str]) -> torch.Tensor:
    enc = tok(prompts, add_special_tokens=False, padding=False)
    return torch.tensor([len(ids) for ids in enc["input_ids"]], dtype=torch.long)


def group_stats(tok, gold_logit, rank, pred, golds, gids, base_logit, base_rank, mask: torch.Tensor) -> dict:
    idx = torch.where(mask)[0]
    n = int(idx.numel())
    if n == 0:
        return {"n": 0}
    gl = gold_logit[idx]
    rk = rank[idx]
    pr = pred[idx]
    gs = [golds[i] for i in idx.tolist()]
    gi = [gids[i] for i in idx.tolist()]
    bl = base_logit[idx]
    br = 1.0 / base_rank[idx].float()
    rr = 1.0 / rk.float()
    drr = rr - br
    dlogit = gl - bl
    hits, _token_hits, _texts = decode_hits(tok, pr.tolist(), gs, gi)
    summary = {
        "n": n,
        "n_correct": int(sum(hits)),
        "decode_accuracy": sum(hits) / n,
        "mean_gold_logit": float(gl.mean()),
        "mean_rr": float(rr.mean()),
        "baseline_mean_rr": float(br.mean()),
        "mean_dlogit": float(dlogit.mean()),
        "mean_drr": float(drr.mean()),
        "frac_rank_improved": float((rk < base_rank[idx]).float().mean()),
        "frac_rank_worsened": float((rk > base_rank[idx]).float().mean()),
    }
    if n > 1:
        summary["se_dlogit"] = float(dlogit.std(unbiased=True) / math.sqrt(n))
        summary["se_drr"] = float(drr.std(unbiased=True) / math.sqrt(n))
    return summary


def masks_of(lengths: torch.Tensor) -> dict[str, torch.Tensor]:
    return {
        "all": torch.ones(lengths.shape[0], dtype=torch.bool),
        "single": lengths == 1,
        "multi": lengths >= 2,
    }


def slice_stats(tok, gl, rk, pr, golds, gids, base_gl, base_rk, lengths) -> dict:
    out = {}
    for name, mask in masks_of(lengths).items():
        out[name] = group_stats(tok, gl, rk, pr, golds, gids, base_gl, base_rk, mask)
    return out


def length_hist(lengths: torch.Tensor) -> dict:
    hist: dict[str, int] = {}
    for n in lengths.tolist():
        key = str(n) if n < 4 else "4+"
        hist[key] = hist.get(key, 0) + 1
    return hist


def best_by(rows, key):
    usable = [r for r in rows if r[key] == r[key]]
    if not usable:
        return None
    usable.sort(key=lambda r: -r[key])
    return usable[0]


def run_strat(model, tok, tasks: list[str], n_dev: int, n_test: int, batch_size: int) -> list[dict]:
    results = []
    for task in tasks:
        prior = PRIOR_BEST[task]["base"]
        n_layers = model.config.num_hidden_layers
        lo = max(0, prior - RADIUS)
        hi = min(n_layers - 1, prior + RADIUS)
        layers = list(range(lo, hi + 1))
        dev, test = load_rows(task, tok, n_dev, n_test)

        def prep(rows):
            prompts = [a for a, _ in rows]
            golds = [b.strip().lower() for _, b in rows]
            gids = [gold_id(tok, b) for b in golds]
            return prompts, golds, gids

        dev_p, dev_g, dev_i = prep(dev)
        test_p, test_g, test_i = prep(test)
        dev_len = token_lengths(tok, dev_p)
        test_len = token_lengths(tok, test_p)
        dev_m = masks_of(dev_len)
        log(
            f"=== {task} window {layers[0]}-{layers[-1]} dev {len(dev_p)} "
            f"(1tok {int(dev_m['single'].sum())}) test {len(test_p)} (1tok {int((test_len == 1).sum())}) ==="
        )

        t0 = time.time()
        canon = cache_last(model, tok, [INSTRUCTION[task]], layers)
        canon = {li: canon[li][0] for li in layers}
        wrong = cache_last(model, tok, [MISMATCH], layers)
        wrong = {li: wrong[li][0] for li in layers}

        dev_gl, dev_rk, _dev_pr = run_target(model, tok, dev_p, dev_i, [], None, "first", batch_size)
        test_gl, test_rk, test_pr = run_target(model, tok, test_p, test_i, [], None, "first", batch_size)
        dev_rr = 1.0 / dev_rk.float()

        def drr_of(rank, mask):
            drr = (1.0 / rank.float()) - dev_rr
            drr = drr[mask]
            if int(drr.numel()) == 0:
                return float("nan")
            return float(drr.mean())

        singles = []
        pairs = []
        combos = combo_list(layers)
        for i, (a, b) in enumerate(combos):
            _gl, rk, _pr = run_target(model, tok, dev_p, dev_i, [a, b], canon, "first", batch_size)
            rec = {
                "layers": [a, b],
                "drr_all": drr_of(rk, dev_m["all"]),
                "drr_single": drr_of(rk, dev_m["single"]),
                "drr_multi": drr_of(rk, dev_m["multi"]),
            }
            (singles if a == b else pairs).append(rec)
            if (i + 1) % 10 == 0 or i + 1 == len(combos):
                log(f"  dev canon {i + 1}/{len(combos)}")

        best_single = best_by(singles, "drr_all")
        best_pair = best_by(pairs, "drr_all")
        best_single_1 = best_by(singles, "drr_single") or best_single
        best_single_m = best_by(singles, "drr_multi") or best_single
        log(
            f"  dev best single {best_single['layers']} drr {best_single['drr_all']:.4f} "
            f"pair {best_pair['layers']} drr {best_pair['drr_all']:.4f} "
            f"1tok-layer {best_single_1['layers']} multi-layer {best_single_m['layers']}"
        )

        # Mismatch dev scores on the singles, so its own best layer is recorded.
        mismatch_singles = []
        for a, b in [(li, li) for li in layers]:
            _gl, rk, _pr = run_target(model, tok, dev_p, dev_i, [a, b], wrong, "first", batch_size)
            mismatch_singles.append({"layers": [a, b], "drr_all": drr_of(rk, dev_m["all"])})
        best_mismatch = best_by(mismatch_singles, "drr_all")

        def eval_source(vectors, layer_list):
            gl, rk, pr = run_target(model, tok, test_p, test_i, layer_list, vectors, "first", batch_size)
            return slice_stats(tok, gl, rk, pr, test_g, test_i, test_gl, test_rk, test_len)

        chosen_singles = []
        for li in layers:
            chosen_singles.append(
                {
                    "layer": li,
                    "dev_drr_all": next(r["drr_all"] for r in singles if r["layers"] == [li, li]),
                    "dev_drr_single": next(r["drr_single"] for r in singles if r["layers"] == [li, li]),
                    "dev_drr_multi": next(r["drr_multi"] for r in singles if r["layers"] == [li, li]),
                    "canon": eval_source(canon, [li]),
                    "mismatch": eval_source(wrong, [li]),
                }
            )
            log(f"  test single {li} canon {chosen_singles[-1]['canon']['all']['mean_drr']:.4f} "
                f"mismatch {chosen_singles[-1]['mismatch']['all']['mean_drr']:.4f}")

        def at(source_rows_or_vectors, layers_):
            return eval_source(source_rows_or_vectors, layers_)

        pair_layers = best_pair["layers"]
        canon_pair = at(canon, pair_layers)
        mismatch_pair = at(wrong, pair_layers)

        def rand_at(layer):
            g = torch.Generator().manual_seed(SEED + layer + sum(ord(c) for c in task))
            v = torch.randn(HIDDEN, generator=g)
            src = canon[layer]
            v = v * (src.norm() / v.norm())
            return eval_source({layer: v}, [layer])

        report_layers = {
            "dev_best_single": best_single["layers"][0],
            "dev_best_single_on_single_token": best_single_1["layers"][0],
            "dev_best_single_on_multi_token": best_single_m["layers"][0],
        }
        random_at = {name: rand_at(li) for name, li in report_layers.items()}

        def grab(layer, source):
            row = next(r for r in chosen_singles if r["layer"] == layer)
            return row[source]

        result = {
            "task": task,
            "instruction": INSTRUCTION[task],
            "mismatch": MISMATCH,
            "window": layers,
            "prior_best_layer": prior,
            "n_dev": len(dev_p),
            "n_test": len(test_p),
            "n_dev_single": int(dev_m["single"].sum()),
            "n_dev_multi": int(dev_m["multi"].sum()),
            "n_test_single": int((test_len == 1).sum()),
            "n_test_multi": int((test_len >= 2).sum()),
            "test_length_hist": length_hist(test_len),
            "dev_length_hist": length_hist(dev_len),
            "dev_best_single": best_single,
            "dev_best_pair": best_pair,
            "dev_best_single_on_single_token": best_single_1,
            "dev_best_single_on_multi_token": best_single_m,
            "dev_best_mismatch_single": best_mismatch,
            "unpatched_test": slice_stats(tok, test_gl, test_rk, test_pr, test_g, test_i, test_gl, test_rk, test_len),
            "canon_at_dev_best_single": grab(best_single["layers"][0], "canon"),
            "mismatch_at_dev_best_single": grab(best_single["layers"][0], "mismatch"),
            "random_at_dev_best_single": random_at["dev_best_single"],
            "canon_at_dev_best_pair": canon_pair,
            "mismatch_at_dev_best_pair": mismatch_pair,
            "canon_at_single_token_layer": grab(best_single_1["layers"][0], "canon"),
            "mismatch_at_single_token_layer": grab(best_single_1["layers"][0], "mismatch"),
            "random_at_single_token_layer": random_at["dev_best_single_on_single_token"],
            "single_token_layer": best_single_1["layers"][0],
            "canon_at_multi_token_layer": grab(best_single_m["layers"][0], "canon"),
            "mismatch_at_multi_token_layer": grab(best_single_m["layers"][0], "mismatch"),
            "random_at_multi_token_layer": random_at["dev_best_single_on_multi_token"],
            "multi_token_layer": best_single_m["layers"][0],
            "singles": chosen_singles,
            "seconds": round(time.time() - t0, 1),
        }
        # Unpatched slice_stats subtracts baseline from itself, so mean_drr is 0.
        # Replace with the actual baseline reciprocal rank, which is the useful number.
        result["unpatched_test"] = {
            name: {
                "n": result["unpatched_test"][name]["n"],
                "mean_rr": result["unpatched_test"][name].get("baseline_mean_rr"),
                "decode_accuracy": result["unpatched_test"][name].get("decode_accuracy"),
            }
            for name in ("all", "single", "multi")
        }
        results.append(result)
        c = result["canon_at_dev_best_single"]
        m = result["mismatch_at_dev_best_single"]
        r = result["random_at_dev_best_single"]
        log(
            f"  best single L{best_single['layers'][0]} "
            f"canon {c['all']['mean_drr']:.4f} / 1tok {c['single']['mean_drr']:.4f} / multi {c['multi']['mean_drr']:.4f} "
            f"mismatch {m['all']['mean_drr']:.4f} / 1tok {m['single']['mean_drr']:.4f} / multi {m['multi']['mean_drr']:.4f} "
            f"random {r['all']['mean_drr']:.4f} / 1tok {r['single']['mean_drr']:.4f} / multi {r['multi']['mean_drr']:.4f}"
        )
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="/dev/shm/olmo-run")
    p.add_argument("--only", choices=["self", "strat", "all"], default="all")
    p.add_argument("--tasks", default="antonym,synonym,english-french,english-spanish,present-past")
    p.add_argument("--n-dev", type=int, default=100)
    p.add_argument("--n-test", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=16)
    args = p.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    model, tok = load_model(args.model)
    payload = {
        "model": "allenai/Olmo-3-1125-32B",
        "gpu": torch.cuda.get_device_name(0),
        "transformers": __import__("transformers").__version__,
        "torch": torch.__version__,
        "site": "first real token of the bare query, except the self-test which also writes the last token",
        "note": (
            "Self-test writes a sentence's own residual back onto itself. "
            "Stratified ΔRR is the production first-token replacement. "
            "Random is a gaussian with the same norm as that layer's instruction residual."
        ),
    }
    path = os.path.join(OUT_DIR, "diagnostics_base.json")
    if args.only in ("self", "all"):
        payload["self_test"] = run_self(model, tok)
        with open(path, "w") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        log(f"wrote {path}")
        if not payload["self_test"]["all_passed"] and args.only == "all":
            log("SELF_TEST_FAILED skip stratified run")
            raise SystemExit(2)
    if args.only in ("strat", "all"):
        tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
        payload["stratified"] = run_strat(model, tok, tasks, args.n_dev, args.n_test, args.batch_size)
        with open(path, "w") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        log(f"wrote {path}")
    log("DIAGNOSTICS_DONE")


if __name__ == "__main__":
    main()
