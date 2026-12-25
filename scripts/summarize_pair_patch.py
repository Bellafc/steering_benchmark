#!/usr/bin/env python3
"""Read pair-patch jsons and write a stage-by-stage comparison."""

from __future__ import annotations

import json
import os

OUT = "/workspace/data/a_icl/results/pair_patch"
TAGS = ["base", "sft", "dpo", "rlvr", "olmo31"]
TASKS = ["antonym", "english_french"]
NAMES = {
    "base": "Base",
    "sft": "SFT",
    "dpo": "DPO",
    "rlvr": "RLVR",
    "olmo31": "Olmo-3.1",
}


def load(task, tag):
    path = os.path.join(OUT, f"{task}_{tag}.json")
    if not os.path.exists(path):
        return None
    return json.load(open(path))


def fmt(x, nd=3):
    if x is None:
        return "—"
    return f"{x:.{nd}f}"


def row(d):
    if d is None:
        return None
    tp = d["task_patch"]
    sp = d["shuffled_patch"]
    bs, bp = tp["best_single"], tp["best_pair"]
    inner = tp["inner_radius2"]
    return {
        "stage": NAMES[d["tag"]],
        "window": f"{d['window'][0]}–{d['window'][-1]}",
        "zero": d["zero_shot_test"]["decode_accuracy"],
        "icl": d["five_shot_test"]["decode_accuracy"],
        "hendel_acc": None if not d["hendel_mean"] else d["hendel_mean"]["test_at_prior_layer"]["decode_accuracy"],
        "hendel_dl": None if not d["hendel_mean"] else d["hendel_mean"]["test_at_prior_layer"]["dlogit"],
        "single": "+".join(str(x) for x in bs["layers"]),
        "single_dl": bs["test_dlogit"],
        "single_acc": bs["test_decode_accuracy"],
        "pair": "+".join(str(x) for x in bp["layers"]),
        "pair_dl": bp["test_dlogit"],
        "pair_acc": bp["test_decode_accuracy"],
        "excess": bp["test_excess_over_best_single"],
        "excess_se": bp["test_excess_over_best_single_se"],
        "synergy": bp["test_synergy_vs_sum"],
        "own": bp["test_excess_over_own_members"],
        "drr": bp["test_drr"],
        "n_beat": tp["n_pairs_beating_both_singles_on_dev"],
        "n_super": tp["n_pairs_superadditive_on_dev"],
        "n_pairs": tp["n_pairs"],
        "shuf_dl": sp["at_task_selected_pair"]["test_dlogit"],
        "shuf_acc": sp["at_task_selected_pair"]["test_decode_accuracy"],
        "inner_pair": "+".join(str(x) for x in inner["best_pair"]["layers"]),
        "inner_dl": inner["best_pair"]["test_dlogit"],
        "inner_ex": inner["best_pair"]["test_excess_over_best_single"],
        "inner_syn": inner["best_pair"]["test_synergy_vs_sum"],
        "oracle": "+".join(str(x) for x in tp["oracle_test_best_pair"]["layers"]),
        "oracle_dl": tp["oracle_test_best_pair"]["test_dlogit"],
    }


def main():
    lines = []
    lines.append("# 两层 activation patching：反义词与英译法")
    lines.append("")
    lines.append(
        "每个样本单独做一次 5-shot 干净前向，不把多条激活平均成一条任务向量。"
        "在零样本 `{query} :` 的最后一个 token 上，按层加上该层的 (clean − zero) 残差。"
        "只加一层时，这等价于用干净残差替换该位置。加两层时，后一层加在已经混过前一层的状态上。"
        "直接在最后 token 上做两次替换会被因果掩码消掉，所以不用那种写法。"
        "搜索范围是先前单层实验的最佳层 ±5。层对在 dev 上按目标 token 的 logit 提升选出，再在 test 上报告。"
    )
    lines.append("")
    for task in TASKS:
        lines.append(f"## {task}")
        lines.append("")
        lines.append(
            "| 阶段 | 零样本 | 5-shot | 平均向量 acc | 最佳单层 | 单层 Δlogit | 单层 acc | 最佳层对 | 层对 Δlogit | 层对 acc | 层对−单层 | synergy | 打乱层对 Δlogit |"
        )
        lines.append("|---|---:|---:|---:|---|---:|---:|---|---:|---:|---:|---:|---:|")
        rows = []
        for tag in TAGS:
            r = row(load(task, tag))
            if r is None:
                continue
            rows.append(r)
            lines.append(
                "| {stage} | {zero} | {icl} | {hendel} | {single} | {sdl} | {sacc} | {pair} | {pdl} | {pacc} | {ex} | {syn} | {shuf} |".format(
                    stage=r["stage"],
                    zero=fmt(r["zero"]),
                    icl=fmt(r["icl"]),
                    hendel=fmt(r["hendel_acc"]),
                    single=r["single"],
                    sdl=fmt(r["single_dl"]),
                    sacc=fmt(r["single_acc"]),
                    pair=r["pair"],
                    pdl=fmt(r["pair_dl"]),
                    pacc=fmt(r["pair_acc"]),
                    ex=f"{fmt(r['excess'])}±{fmt(r['excess_se'])}",
                    syn=fmt(r["synergy"]),
                    shuf=fmt(r["shuf_dl"]),
                )
            )
        lines.append("")
        if not rows:
            lines.append("还没有结果。")
            lines.append("")
            continue
        lines.append(
            "Δlogit 是相对零样本的目标 token logit 提升。synergy = 层对 Δlogit − 两个成员单层 Δlogit 之和；"
            "大于 0 才是论文里的超加性。层对−单层是层对减去 dev 选出的最佳单层，后面的数是 test 上的配对标准误。"
            "打乱层对是同一层对、但示例标签被打乱之后的 test Δlogit。"
        )
        lines.append("")
        for r in rows:
            lines.append(
                f"- {r['stage']} 窗口 {r['window']}。dev 上 {r['n_beat']}/{r['n_pairs']} 个层对同时超过自己的两个单层，"
                f"{r['n_super']}/{r['n_pairs']} 个满足超加性。"
                f"最佳层对相对自己两个成员还多 {fmt(r['own'])} logit，互惠秩提升 {fmt(r['drr'])}。"
                f"±2 层内再选：层对 {r['inner_pair']}，Δlogit {fmt(r['inner_dl'])}，"
                f"相对该窗口最佳单层 {fmt(r['inner_ex'])}，synergy {fmt(r['inner_syn'])}。"
                f"test 上事后看到的最高层对是 {r['oracle']}（Δlogit {fmt(r['oracle_dl'])}），不参与选择。"
            )
        lines.append("")
    text = "\n".join(lines) + "\n"
    path = os.path.join(OUT, "report.md")
    os.makedirs(OUT, exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
