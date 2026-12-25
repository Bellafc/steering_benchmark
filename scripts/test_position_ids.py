#!/usr/bin/env python3
"""Left-padded batches must match one-prompt forwards.

The Sep 28 pair-patch run passed custom position ids. Those ids are the
aligned frame (first real token at 0). The Sep 23-26 extractor did not pass
them, so a left pad shifts RoPE. In bf16 that shift is visible. This test
fails if aligned batches drift away from the unpadded forward, which is how
the antonym mean-vector numbers moved without anyone editing the metric.
"""

from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from run_pair_patch import encode, left_position_ids  # noqa: E402
from transformers import AutoTokenizer, Olmo3Config, Olmo3ForCausalLM


TOKENIZER = (
    "/workspace/.cache/huggingface/hub/models--allenai--Olmo-3-1125-32B/"
    "snapshots/c2b61dae89a1ad10e4ad5653d0e46b590902607b"
)


def _check_ids():
    mask = torch.tensor(
        [
            [0, 0, 1, 1],
            [0, 1, 1, 1],
            [1, 1, 1, 1],
        ]
    )
    pos = left_position_ids(mask)
    expect = torch.tensor(
        [
            [0, 0, 0, 1],
            [0, 0, 1, 2],
            [0, 1, 2, 3],
        ]
    )
    if not torch.equal(pos, expect):
        raise SystemExit(f"position ids {pos.tolist()} != {expect.tolist()}")


def _logits(model, ids, mask=None, pos=None):
    kw = {"input_ids": ids, "use_cache": False}
    if mask is not None:
        kw["attention_mask"] = mask
    if pos is not None:
        kw["position_ids"] = pos
    with torch.inference_mode():
        return model(**kw).logits[:, -1].float()


def _check_forward():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required; the mismatch is a bf16 GPU effect")
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    prompts = [f"{q} :" for q in ["root", "manual", "transient", "idle", "deprive", "soil", "firm", "explicit"]]
    torch.manual_seed(0)
    cfg = Olmo3Config(
        vocab_size=tok.vocab_size,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=2048,
        sliding_window=512,
        layer_types=["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"] * 2,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
        rope_theta=500000.0,
    )
    model = Olmo3ForCausalLM(cfg).to(dtype=torch.bfloat16, device="cuda").eval()

    ids_a, mask_a, pos_a = encode(tok, prompts, "aligned")
    ids_l, mask_l, pos_l = encode(tok, prompts, "legacy")
    if pos_l is not None or pos_a is None:
        raise SystemExit("aligned must return position ids and legacy must not")
    ids_a, mask_a, pos_a = ids_a.cuda(), mask_a.cuda(), pos_a.cuda()
    ids_l, mask_l = ids_l.cuda(), mask_l.cuda()

    solos = []
    for prompt in prompts:
        one = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
        solos.append(_logits(model, one)[0])
    solo = torch.stack(solos)
    aligned = _logits(model, ids_a, mask_a, pos_a)
    legacy = _logits(model, ids_l, mask_l, None)
    aligned_err = (aligned - solo).abs().max().item()
    legacy_err = (legacy - solo).abs().max().item()
    print(f"aligned max |dlogit| {aligned_err:.3e}")
    print(f"legacy  max |dlogit| {legacy_err:.3e}")
    if aligned_err > 1e-5:
        raise SystemExit(f"aligned batch drifted from unpadded forwards ({aligned_err})")
    if legacy_err < 1e-3:
        raise SystemExit(
            "legacy left-pad matched unpadded; the bf16 shift this test is "
            f"guarding is gone or hidden ({legacy_err})"
        )


def main():
    _check_ids()
    _check_forward()
    print("POSITION_OK")


if __name__ == "__main__":
    main()
