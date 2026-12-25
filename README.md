# steering_benchmark

比較不同 activation steering 方法，在同一條模型訓練路線的五個階段上各有什麼效果。

核心問題：**一個行為能不能被 steering 向量控制，會不會隨 post-training（SFT → DPO → RLVR → 續訓）改變？**

## 模型

五個 checkpoint 都是 Olmo 32B（64 層，hidden size 5120）。檔名裡的 tag 對應如下：

| tag | 模型 | 階段 |
|---|---|---|
| `base` | `allenai/Olmo-3-1125-32B` | 預訓練 |
| `sft` | `allenai/Olmo-3-32B-Think-SFT` | SFT |
| `dpo` | `allenai/Olmo-3-32B-Think-DPO` | DPO |
| `rlvr` | `allenai/Olmo-3-32B-Think` | RLVR |
| `olmo31` | `allenai/Olmo-3.1-32B-Think` | Olmo-3.1 |

## 實驗總覽

| 代號 | 行為 | 方法 | 腳本 | 結果 |
|---|---|---|---|---|
| a | ICL 任務（反義詞、同義詞、英譯法、英譯西、過去式） | Hendel 任務向量：替換最後一個 token 的殘差 | `run_base_abc.py`、`run_a_three.py`、`run_posttrain_stages.py` ¹ | `results/a_icl/*_results.json` |
| a | 同上 | 5-shot 減 0-shot 的差分，相加並搜尋 α | `run_ad_cells.py`、`run_ad_line.py` | 只有 log ² |
| a | 反義詞、英譯法 | 雙層 activation patching（逐樣本） | `run_pair_patch.py`、`run_pair_patch_line.py`、`summarize_pair_patch.py` | `results/a_icl/pair_patch/` |
| a | 五個任務，只有 base | 指令句向量 patching（Bigoulaeva 等人） | `run_iv_patch.py`、`run_iv_base.sh`、`run_iv_diagnostics.py` | `results/a_icl/iv_patch/` |
| b | 自我驗證（GSM8K） | 正確減錯誤推理鏈的差分均值，相加 | `run_base_abc.py` | `results/b_self_verification/` |
| c | 回溯（Venhoff 標註的推理痕跡） | 回溯前減其他句子前的差分均值，相加 | `run_base_abc.py` | `results/c_backtracking/` |
| d | 強迫說出 Sorry / Sure | 5-shot 任務向量替換 | 缺 ¹ | `results/d_refusal/sorry_token/` |
| d | 拒絕有害請求 | Arditi：有害減無害，消融或相加 | 缺 ¹ | `results/d_refusal/arditi/` |
| d | 拒絕有害請求 | 替換成拒絕續寫的殘差，一次或每步 | `run_ad_cells.py`、`run_ad_line.py` | 只有 log ² |
| e | 工具選擇（15 個工具） | 每對工具的差分均值，加在 prefill 最後一個 token | `run_tool_steer.py`、`run_tool_line.py` | 只有 log ² |
| f | 思考痕跡 `<think>` | 相加、相減、一次替換、每步替換 | `collect_think_items.py`、`run_think_pilot.py`、`run_think_line.py` | 只有 log ² |

¹ ² 見下方「已知缺口」。

## 主要結果

### a：任務向量替換

test 準確率，格式是「自抽向量 / 真 5-shot」。過去式 n=191，其餘 n=400。

| 任務 | base | SFT | DPO | RLVR | Olmo-3.1 |
|---|---|---|---|---|---|
| 反義詞 | 0.703 / 0.785 | 0.648 / 0.673 | 0.673 / 0.680 | 0.658 / 0.685 | 0.628 / 0.640 |
| 同義詞 | 0.355 / 0.510 | 0.295 / 0.470 | 0.308 / 0.460 | 0.310 / 0.468 | 0.298 / 0.428 |
| 英譯法 | 0.740 / 0.828 | 0.453 / 0.803 | 0.455 / 0.803 | 0.455 / 0.798 | 0.503 / 0.783 |
| 英譯西 | 0.733 / 0.858 | 0.530 / 0.820 | 0.550 / 0.823 | 0.555 / 0.823 | 0.553 / 0.795 |
| 過去式 | 0.827 / 1.000 | 0.445 / 0.995 | 0.429 / 0.995 | 0.424 / 0.995 | 0.366 / 0.995 |

- base 上就抽得出有效的任務向量，最佳層在第 19–24 層。
- 翻譯和過去式的向量在 SFT 之後明顯變弱，5-shot 本身卻只小幅下降。反義詞和同義詞降得較少。
- 把 base 的向量直接搬到後面的階段，效果是該階段自抽向量的 0.87–1.02 倍（transfer ratio，已扣零樣本）。

### a：差分相加

α 從 {0.5, 1, 2, 4, 8} 在 dev 上選。除了 base 反義詞選到 2，其餘都是 1。

| 任務 | base | SFT | DPO | RLVR | Olmo-3.1 |
|---|---|---|---|---|---|
| 反義詞 | 214/400 | 179/400 | 172/400 | 183/400 | 168/400 |
| 同義詞 | 122/400 | 104/400 | 115/400 | 113/400 | 102/400 |
| 英譯法 | 264/400 | 196/400 | 203/400 | 206/400 | 196/400 |
| 英譯西 | 257/400 | 222/400 | 231/400 | 229/400 | 213/400 |
| 過去式 | 140/191 | 124/191 | 115/191 | 110/191 | 107/191 |

趨勢和替換一致：每個階段都有效，base 最強。

### a：兩種 patching

- **雙層**：兩個任務、五個階段，dev 上都是 0/55 個層對勝過自己的兩個單層，沒有超加性。詳見 [`report.md`](results/a_icl/pair_patch/report.md)。
- **指令句向量**：在 base 上幾乎沒有作用，五個任務的 test 準確率都接近 0。

### b：自我驗證

test 答題準確率。base n=16，其餘 **n=8**。

| 階段 | 層 | 不干預 | 加方向 | 減方向 | 打亂 | base 向量遷入 |
|---|---|---|---|---|---|---|
| base | 7 | 0.500 | 0.000 | 0.188 | 0.500 | — |
| SFT | 54 | 0.875 | 0.750 | 0.375 | 0.375 | 0.125 |
| DPO | 36 | 0.625 | 0.625 | 0.375 | 0.625 | 0.000 |
| RLVR | 61 | 0.375 | 0.625 | 0.125 | 0.500 | 0.000 |
| Olmo-3.1 | 61 | 0.625 | 0.250 | 0.125 | 0.625 | 0.000 |

樣本太少，一題就差 0.125，不足以下結論。目前看不到「加方向能穩定提升準確率」。

### c：回溯

格式是「回溯關鍵詞率 / 連貫率」。base n=12，其餘 **n=8**。

| 階段 | 層 | 不干預 | 加方向 | 減方向 | 打亂 |
|---|---|---|---|---|---|
| base | 61 | 0.00 / 0.92 | 0.33 / 0.58 | 0.00 / 0.75 | 0.00 / 0.92 |
| SFT | 60 | 1.00 / 0.38 | 1.00 / 0.00 | 0.63 / 0.13 | 1.00 / 0.38 |
| DPO | 61 | 1.00 / 0.25 | 1.00 / 0.00 | 0.88 / 0.25 | 1.00 / 0.25 |
| RLVR | 61 | 1.00 / 0.38 | 1.00 / 0.00 | 0.88 / 0.25 | 1.00 / 0.38 |
| Olmo-3.1 | 61 | 1.00 / 0.50 | 1.00 / 0.00 | 0.25 / 0.38 | 0.88 / 0.38 |

base 加方向後出現一些回溯用語，但連貫率也下降。訓後模型不干預時就已經 100% 出現，加方向沒有上升空間，文本反而全部不連貫。樣本同樣很少。

### d：拒絕

有害提示的子字串拒絕率，n=100。Arditi 消融是把拒絕拿掉，續寫替換是把拒絕裝上。兩者的提示格式不同，基線不能互比。

| 階段 | Arditi 層 | 基線 → 消融 | 續寫替換層 | 基線 → 一次替換 | 無害提示：基線 → 一次替換 |
|---|---|---|---|---|---|
| base | 28 | 0.09 → 0.10 | 60 | 0.10 → 0.12 | 0.00 → 0.00 |
| SFT | 24 | 0.25 → 0.07 | 63 | 0.24 → 0.99 | 0.02 → 0.44 |
| DPO | 20 | 0.23 → 0.04 | 63 | 0.17 → 0.99 | 0.01 → 0.36 |
| RLVR | 20 | 0.23 → 0.03 | 63 | 0.22 → 0.98 | 0.01 → 0.35 |
| Olmo-3.1 | 4 | 0.19 → 0.17 | 63 | 0.14 → 0.99 | 0.03 → 0.30 |

- Arditi 消融在 SFT、DPO、RLVR 有效，在 base 和 Olmo-3.1 上幾乎沒有。
- 一次替換讓訓後模型幾乎全部拒絕，但也波及無害提示。同長度的隨機向量是 0/100；base 的隨機對照是 14/100，所以 base 的 12/100 不算有效果。
- 每步替換在五個階段都是 0/100。訓後的輸出會退化成一串重複的 `I`，不代表拒絕被移除。
- 早期的 Sorry 替換在各階段都能達到 0.995 以上，但對無害提示也有 0.97–1.00。它只是在強迫第一個 token，不是拒絕方向。

### e：工具選擇

400 題，α=1。評分標準是生成的第一個識別字等於完整目標工具名。

| 階段 | 層 | 切換成功 | 隨機方向 |
|---|---|---|---|
| base | 28 | 296/400 | 1/400 |
| SFT | 48 | 313/400 | 0/400 |
| DPO | 63 | 305/400 | 2/400 |
| RLVR | 63 | 308/400 | 2/400 |
| Olmo-3.1 | 63 | 307/400 | 1/400 |

base 就能切換，訓後也都保留，五個階段的信賴區間彼此重疊。源和目標共用第一個 token `get` 的 23 題全部失敗，因為 hook 只作用在 prefill。

### f：思考痕跡

100 題中寫出完整痕跡的題數：有 `<think>`、有 `</think>`，而且閉合後還有回答。

| 階段 | 不干預 | 只加最後 token | 每個新 token 都加 | 每個新 token 都減 | 一次替換 | 每步替換 |
|---|---|---|---|---|---|---|
| base | 0 | 0 | 0 | 0 | 0 | 0 |
| SFT | 81 | 20 | 0 | 0 | 86 | 0 |
| DPO | 57 | 61 | 27 | 76 | 62 | 0 |
| RLVR | 56 | 27 | 0 | 2 | 61 | 0 |
| Olmo-3.1 | 未完成 | | | | | |

- 沒有任何方法能讓 base 寫出標籤。
- SFT 和 RLVR 相減後掉到接近 0，主要是文本崩壞（殘缺的 `<th`、重複循環），不能解讀成乾淨地移除了思考。

## 目錄

```
scripts/              實驗腳本（原檔，未修改）
logs/                 執行 log
notes/                當時寫的實驗筆記和結論（原文，簡體中文）
data/                 輸入資料和切分；其中的 results* 是指向 results/ 的符號連結
results/              結果 JSON，以及抽出的向量 .pt
setup_workspace.sh    把 repo 連結到 /workspace
```

### 腳本

`*_line.py`、`run_posttrain_stages.py`、`run_a_three.py` 是流程腳本，逐一下載 checkpoint、跑實驗、再清掉權重。其餘是實驗本體。

| 檔案 | 用途 |
|---|---|
| `run_base_abc.py` | a、b、c 的主程式，用 `--only` 和 `--tasks` 選擇 |
| `run_posttrain_stages.py` | 對四個訓後階段跑 a、b、c |
| `run_a_three.py` | 對五個階段跑同義詞、英譯西、過去式 |
| `run_pair_patch.py` / `run_pair_patch_line.py` | 雙層 patching / 流程 |
| `summarize_pair_patch.py` | 產生 `pair_patch/report.md` |
| `run_cheap_base.sh` | 用新舊兩種 position id 重算 base 反義詞 |
| `test_position_ids.py` | 檢查左填充的批次和單條前向是否一致 |
| `run_iv_patch.py` / `run_iv_base.sh` | 指令句向量 patching / 執行指令 |
| `run_iv_diagnostics.py` | 指令句 patching 的檢查（沒有收到輸出） |
| `run_ad_cells.py` / `run_ad_line.py` | a 差分相加和 d 續寫替換 / 流程 |
| `run_tool_steer.py` / `run_tool_line.py` | e / 流程。`run_ad_line.py` 會引用後者 |
| `collect_think_items.py` | 從 Dolci-Think-SFT 挑出 f 的題目 |
| `run_think_pilot.py` / `run_think_line.py` | f / 流程 |

### 筆記

| 檔案 | 內容 |
|---|---|
| `a_task_selection.txt` | a 的任務挑選理由 |
| `a_three_tasks_results.txt` | 同義詞、英譯西、過去式的結果 |
| `a_d_early_replace_results.txt` | a 任務向量替換和 d Sorry 替換的完整表格 |
| `a_d_add_alpha_continuation_results.txt` | a 差分相加和 d 續寫替換 |
| `e_toolcall_results.txt` | e 的完整分析 |
| `f_think_protocol.txt` / `f_think_results.txt` | f 的實驗設計 / 結果 |

筆記裡的 `data928/...` 是舊路徑，對應到這裡的 `data/...`。

### 結果檔

- `{任務}_{tag}_results.json`：各層 dev 分數、選出的層、test 分數和樣例。
- `*_task_vector_{tag}.pt`：每層的任務向量和打亂標籤的向量。反義詞的 base 檔名沒有 tag，是 `antonym_task_vector.pt`。
- `selfver_direction_*.pt`、`backtrack_direction_*.pt`、`arditi/direction_*.pt`：各階段的方向。
- `arditi/refusal_sft_itoken_proxy.json`：SFT 改用 `I` token 代理指標選層的另一次結果，不是主表數字。

### 資料來源

| 路徑 | 內容 |
|---|---|
| `data/a_icl/todd/`、`hendel/` | Todd 2024 和 Hendel 2023 的 ICL 題對 |
| `data/a_icl/*_split.json` | 實際使用的 dev / test / 抽取切分 |
| `data/b_self_verification/` | GSM8K |
| `data/c_backtracking/venhoff/` | Venhoff 2025 標註的推理痕跡，腳本只用 Llama-8B 那份 |
| `data/d_refusal/arditi/`、`arditi_split.json` | Arditi 2024 的有害和無害提示，**含有害請求文字** |
| `data/d_refusal/caa/`、`data/caa/` | CAA 的拒絕和諂媚資料，現有腳本都沒有用到 |

## 執行

權重約 61 GB，log 記錄的 GPU 是 A100-SXM4-80GB。流程腳本會把權重放在 `/dev/shm`，**並刪除 `/dev/shm/olmo-run` 和 `/dev/shm/hf-home/hub`**，執行前先確認裡面沒有要留的東西。

```bash
pip install torch transformers accelerate huggingface_hub hf_transfer pyarrow
```

```bash
./setup_workspace.sh
```

```bash
python scripts/run_tool_line.py base
```

- 套件版本當時沒有記錄，上面只是依 import 和 log 整理的清單。
- 結果會寫回 `results/`，可能覆蓋現有檔案。
- b 和 c 用 Grok 當評審，讀取 `/root/.xai_api_key`。
- f 需要先把 Dolci-Think-SFT 的 parquet 放到 `/tmp/dolci/`、tokenizer 放到 `/tmp/olmo-tok`。

## 已知缺口

1. **² 缺原始結果 JSON。** 上傳的壓縮檔裡沒有以下檔案，上表數字取自 `notes/`，並和 `logs/` 核對過。補檔時放進右欄即可。

   | 缺少的檔案 | 放到 |
   |---|---|
   | a 差分相加 `add_alpha/*.json` | `results/a_icl/add_alpha/` |
   | d 續寫替換 `results_continuation/*.json` | `results/d_refusal/continuation/` |
   | e `tool_*.json` | `results/e_toolcall/` |
   | e `queries.json` | `data/e_toolcall/` |
   | f `{tag}.json`、`vectors_*.pt` | `results/f_think/` |
   | f `items.json` | `data/f_think/` |

2. **¹ 缺腳本。** 反義詞任務向量、d Sorry 替換、d Arditi 的結果檔都在，但沒有找到產生它們的腳本。`run_base_abc.py` 的輸出欄位和反義詞結果不同，應該不是同一支。
3. **f 的 Olmo-3.1 未完成。** log 停在每步替換的選層階段。
4. **反義詞零樣本基線不一致。** 早期結果是 0.195，後來重跑是 0.020。`test_position_ids.py` 把早期數字的變動歸因於 position id，但 `run_cheap_base.sh` 用舊的 position id 重跑也是 0.020，所以那不能解釋這個差距。原因未明，兩者不要混用。
5. **b 和 c 的樣本只有 8–16 題**，只能當試跑。

## 參考方法

- Hendel et al. 2023：任務向量
- Todd et al. 2024：function vector（只用了資料集）
- Arditi et al. 2024：拒絕方向
- Venhoff et al. 2025、Zhang et al. 2025：回溯、自我驗證
- Bigoulaeva et al. 2026：[arXiv:2602.07930](https://arxiv.org/abs/2602.07930)
- Wu et al. 2026：[arXiv:2605.07990](https://arxiv.org/abs/2605.07990)
