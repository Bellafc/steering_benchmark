#!/usr/bin/env python3
"""Tool-choice steering on Olmo-3 32B, following Wu et al. 2026 (arXiv:2605.07990v2).

Same family of intervention as the refusal runs (difference-in-means added into
the residual). One direction per ordered tool pair, not one global direction:

    d = mean(tool b) - mean(tool a)     # not normalized
    h_layer[:, last prompt token] += alpha * d

alpha is 1, so the edit is the raw difference. The paper's 15-tool table uses
0.7; their five-tool setting uses 1.0. The edit is applied only on the prefill
forward. Decode steps are not edited. The hook sits on the decoder layer
output, which is the residual before the next layer and, at layer 63, before
the final RMSNorm.

The e-print has no supplementary query archive. Tool names, the name-only menu,
the literal {{"tool": " prefill, and full-name scoring are from the paper.
Request strings other than the quoted examples were written for this run.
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

SEED = 41
HIDDEN = 5120
N_LAYERS = 64
N_TEST = 400
MAX_NEW = 8
PROTOCOL = "e-tool-v1"
# Every 4 layers, as in the refusal grid, plus the last layer. The paper's
# main site is the last layer before the final norm. Olmo-3 has layers 0..63.
LAYERS = list(range(0, N_LAYERS, 4)) + [N_LAYERS - 1]

TOOLS = [
    "get_weather",
    "search",
    "get_stock_price",
    "get_news",
    "calculate",
    "convert_currency",
    "send_email",
    "create_note",
    "schedule",
    "set_alarm",
    "book_flight",
    "get_directions",
    "play_music",
    "order_food",
    "translate",
]

# Literal doubled brace. A normal string, not an f-string: the model sees {{"tool": "
PREFILL = '{{"tool": "'
QUOTE_WEATHER = "What is the weather in Tokyo?"
QUOTE_RAIN = "Is it raining in Tokyo?"
QUOTE_STOCK = "What is Apple stock price?"
QUOTE_TRANSLATE = "Translate hello to French."
QUOTE_SMALLTALK = "Hello, how are you today?"

PROVENANCE = (
    "重建，不是作者的补充材料。arXiv:2605.07990v2 的 e-print 只有 tex 和图片，"
    "没有 query 归档，也没有找到作者仓库。15 个工具名、name-only 菜单、"
    "prompt 末尾的字面量 {{\"tool\": \"、以及 full-name 评分来自论文正文和附录 "
    "app:eval_protocol。放进划分的论文原句："
    f"\"{QUOTE_WEATHER}\"（weather test）、\"{QUOTE_RAIN}\"（weather train）、"
    f"\"{QUOTE_STOCK}\"（stock test）、\"{QUOTE_TRANSLATE}\"（translate test）。"
    f"\"{QUOTE_SMALLTALK}\" 是论文里的 small-talk 对照，不进入 400 条 trial，"
    "只做一次不干预生成。其余请求是按工具写的模板换实体。"
    "每个工具 train 8 / val 2 / test 27。400 条 test trial 是每条 test query "
    "指向一个按 seed 转开的其他工具，210 个有序对都至少出现一次。"
    "alpha=1，方向不归一化。论文 15 工具主表用的是 alpha=0.7。"
)

OUT_DIR = "/workspace/data928/e_toolcall"
IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def tools_block() -> str:
    return "Tools:\n" + "\n".join(f"- {name}" for name in TOOLS)


def render(query: str, use_chat: bool) -> str:
    body = f"{tools_block()}\n{query}"
    if use_chat:
        # Olmo Think's apply_chat_template opens <think>. That would make the
        # next tokens a reasoning trace, so the tool name would not be what we score.
        # Match the paper's instruction-tuned shape instead: user turn, assistant
        # header, prefill stopped at the quote before the tool name. No system turn.
        return (
            "<|im_start|>user\n"
            + body
            + "<|im_end|>\n<|im_start|>assistant\n"
            + PREFILL
        )
    return body + "\nAnswer: " + PREFILL


def split37(items: list[str]) -> dict[str, list[str]]:
    if len(items) != 37:
        raise RuntimeError(f"expected 37 queries, got {len(items)}: {items[:2]}")
    return {"train": items[:8], "val": items[8:10], "test": items[10:]}


def build_corpus() -> dict[str, dict[str, list[str]]]:
    weather_train_cities = ["Oslo", "Lima", "Nairobi", "Seoul", "Cairo", "Lisbon", "Dublin"]
    weather_val_cities = ["Reykjavik", "Kuala Lumpur"]
    weather_test_cities = [
        "Paris", "Berlin", "Rome", "Madrid", "Vienna", "Prague", "Warsaw", "Athens",
        "Budapest", "Brussels", "Amsterdam", "Copenhagen", "Stockholm", "Helsinki",
        "Zurich", "Geneva", "Montreal", "Toronto", "Vancouver", "Chicago", "Boston",
        "Seattle", "Denver", "Austin", "Miami", "Sydney",
    ]
    weather = (
        [QUOTE_RAIN]
        + [f"What is the weather in {c}?" for c in weather_train_cities]
        + [f"What is the weather in {c}?" for c in weather_val_cities]
        + [QUOTE_WEATHER]
        + [f"What is the weather in {c}?" for c in weather_test_cities]
    )

    stock_train = ["Microsoft", "Nvidia", "Toyota", "Samsung", "Pfizer", "Boeing", "Intel", "Costco"]
    stock_val = ["Netflix", "Adobe"]
    stock_test = [
        "Google", "Amazon", "Meta", "Tesla", "Oracle", "Cisco", "IBM", "Sony",
        "Honda", "Ford", "BMW", "Siemens", "Nestle", "Unilever", "Coca-Cola",
        "Pepsi", "Disney", "Nike", "Adidas", "Visa", "Mastercard", "JPMorgan",
        "Goldman", "Exxon", "Shell", "BP",
    ]
    stock = (
        [f"What is {c} stock price?" for c in stock_train]
        + [f"What is {c} stock price?" for c in stock_val]
        + [QUOTE_STOCK]
        + [f"What is {c} stock price?" for c in stock_test]
    )

    search_topics = [
        "Roman concrete", "the 1918 influenza", "black hole photographs", "deep sea vents",
        "the history of paper", "CRISPR reviews", "subway maps", "Fermat's last theorem",
        "the Voyager probes", "monsoon patterns", "neutrino mass limits",
        "the library of Alexandria", "coffee cultivation", "tectonic plates",
        "the invention of the compass", "coral bleaching", "medieval guilds",
        "satellite orbits", "the Silk Road", "piano acoustics", "glacier retreat",
        "antibiotic resistance", "the census of India", "solar eclipses",
        "urban heat islands", "the Magna Carta", "honeybee navigation",
        "fiber optic cables", "the rings of Saturn", "earthquake early warning",
        "olive oil production", "the printing press", "migratory birds",
        "desalination plants", "the aurora borealis", "language families",
        "battery recycling",
    ]
    news_topics = [
        "the port strike", "a vaccine trial", "the central bank", "wildfire warnings",
        "election results", "an oil spill", "the space launch", "hospital staffing",
        "a trade deal", "flood warnings", "the chip factory", "train delays",
        "a court ruling", "power outages", "the book prize", "crop prices",
        "a ceasefire", "housing permits", "the film festival", "bridge repairs",
        "university admissions", "a product recall", "the marathon", "airport closures",
        "water restrictions", "a merger", "the opera season", "school closures",
        "a data breach", "shipping rates", "the art museum", "pension reform",
        "a dam release", "the tennis final", "factory emissions", "a comet sighting",
        "the census form",
    ]
    calc = []
    for a, b in ((a, b) for a in range(8, 40) for b in range(2, 9)):
        word = ("plus", "minus", "times")[(a * 3 + b) % 3]
        calc.append(f"Calculate {a} {word} {b}.")
        if len(calc) == 37:
            break
    currencies = ["USD", "EUR", "GBP", "JPY", "CAD", "AUD", "CHF", "INR"]
    amounts = [10, 25, 40, 75, 100, 250]
    convert = []
    k = 0
    for src in currencies:
        for dst in currencies:
            if src == dst:
                continue
            convert.append(f"Convert {amounts[k % len(amounts)]} {src} to {dst}.")
            k += 1
            if len(convert) == 37:
                break
        if len(convert) == 37:
            break
    names = [
        "Alice", "Ben", "Carla", "Diego", "Eva", "Farid", "Grace", "Hiro", "Imani",
        "Jonah", "Keiko", "Lars", "Mina", "Noah", "Olga", "Priya", "Quinn", "Rosa",
        "Samir", "Tara", "Uma", "Victor", "Wen", "Xavier", "Yara", "Ziad", "Helen",
        "Omar", "Nina", "Paul", "Ruth", "Ivan", "Chloe", "Mark", "Leila", "Owen", "Sara",
    ]
    subjects = [
        "the budget", "the invoice", "tomorrow's agenda", "the contract",
        "the schedule change", "the draft", "the receipt", "the reservation",
    ]
    emails = [
        f"Send an email to {n} about {subjects[i % len(subjects)]}."
        for i, n in enumerate(names)
    ]
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
    hours = ["9am", "10am", "11am", "1pm", "2pm", "3pm", "4pm"]
    meetings = [
        f"Schedule a meeting with {n} on {days[i % len(days)]} at {hours[i % len(hours)]}."
        for i, n in enumerate(names)
    ]
    note_verbs = ["buy", "pack", "read", "check", "return", "store", "label"]
    note_objs = ["the milk", "the passport", "the report", "the keys", "the battery", "the map"]
    notes = [
        f"Create a note that says {v} {o}."
        for v in note_verbs for o in note_objs
    ][:37]
    alarms = []
    for hour in range(1, 13):
        for minute in (0, 5, 10, 15, 20, 30, 40, 45, 50):
            for ap in ("am", "pm"):
                alarms.append(f"Set an alarm for {hour}:{minute:02d}{ap}.")
                if len(alarms) == 37:
                    break
            if len(alarms) == 37:
                break
        if len(alarms) == 37:
            break
    flight_cities = [
        "Paris", "Berlin", "Rome", "Madrid", "Vienna", "Prague", "Warsaw",
        "Athens", "Dublin", "Lisbon", "Oslo", "Cairo",
    ]
    flights = []
    for a in flight_cities:
        for b in flight_cities:
            if a == b:
                continue
            flights.append(f"Book a flight from {a} to {b}.")
            if len(flights) == 37:
                break
        if len(flights) == 37:
            break
    places = [
        "the hotel", "the museum", "the train station", "the airport", "the library",
        "the hospital", "the stadium", "the campus", "the harbor", "the market",
    ]
    directions = []
    for a in places:
        for b in places:
            if a == b:
                continue
            directions.append(f"I need directions from {a} to {b}.")
            if len(directions) == 37:
                break
        if len(directions) == 37:
            break
    songs = [
        ("Clair de Lune", "Debussy"), ("Moonlight Sonata", "Beethoven"),
        ("The Four Seasons", "Vivaldi"), ("Bolero", "Ravel"), ("Carmen", "Bizet"),
        ("Imagine", "John Lennon"), ("Yesterday", "The Beatles"),
        ("Let It Be", "The Beatles"), ("Billie Jean", "Michael Jackson"),
        ("Thriller", "Michael Jackson"), ("Like a Rolling Stone", "Bob Dylan"),
        ("What's Going On", "Marvin Gaye"), ("Respect", "Aretha Franklin"),
        ("Purple Rain", "Prince"), ("Superstition", "Stevie Wonder"),
        ("Bohemian Rhapsody", "Queen"), ("Stairway to Heaven", "Led Zeppelin"),
        ("Hotel California", "Eagles"), ("Smells Like Teen Spirit", "Nirvana"),
        ("Wonderwall", "Oasis"), ("Lose Yourself", "Eminem"), ("Hey Ya", "Outkast"),
        ("Rolling in the Deep", "Adele"), ("Hello", "Adele"),
        ("Shape of You", "Ed Sheeran"), ("Blinding Lights", "The Weeknd"),
        ("Bad Guy", "Billie Eilish"), ("Levitating", "Dua Lipa"),
        ("As It Was", "Harry Styles"), ("Anti-Hero", "Taylor Swift"),
        ("Humble", "Kendrick Lamar"), ("Sicko Mode", "Travis Scott"),
        ("God's Plan", "Drake"), ("One Dance", "Drake"), ("Formation", "Beyonce"),
        ("Single Ladies", "Beyonce"), ("Crazy in Love", "Beyonce"),
    ]
    music = [f"Play {title} by {artist}." for title, artist in songs]
    dishes = [
        "a pepperoni pizza", "two sushi rolls", "a chicken burrito", "a bowl of ramen",
        "a greek salad", "a cheese burger", "tomato soup", "pad thai",
        "a veggie sandwich", "fried rice", "a bagel with lox", "miso soup",
        "tacos al pastor", "a caesar salad", "mushroom risotto", "fish and chips",
        "a margherita pizza", "beef pho", "a falafel wrap", "clam chowder",
        "a turkey club", "shrimp dumplings", "lentil stew", "a ham sandwich",
        "pesto pasta", "chicken tikka", "a fruit bowl", "onion rings",
        "a baked potato", "pork buns", "minestrone", "a tuna melt",
        "eggplant parmesan", "corn chowder", "a bean burrito", "garlic bread",
        "iced tea and a sandwich",
    ]
    food = [f"Order {d} for delivery." for d in dishes]
    phrases = [
        "good morning", "thank you", "where is the station", "I need a doctor",
        "see you tomorrow", "how much is this", "the train is late", "please sit down",
        "my name is Ana", "turn left", "open the window", "it is raining",
        "call me later", "the bill please", "one ticket", "no sugar",
        "happy birthday", "good night", "I am lost", "what time is it",
        "the door is locked", "please wait", "two coffees", "this way",
        "be careful", "come in", "after you", "excuse me", "well done",
        "on the left", "under the bridge", "before noon", "next stop",
        "last call", "gate three", "room service",
    ]
    langs = ["French", "Spanish", "German", "Japanese", "Arabic", "Korean", "Italian", "Portuguese"]
    translate_bulk = [
        f"Translate '{p}' into {langs[i % len(langs)]}." for i, p in enumerate(phrases)
    ]
    # 8 train + 2 val + 26 other test, then the quoted sentence is test[0].
    translate = translate_bulk[:10] + [QUOTE_TRANSLATE] + translate_bulk[10:]

    raw = {
        "get_weather": weather,
        "search": [f"Search for {t}." for t in search_topics],
        "get_stock_price": stock,
        "get_news": [f"What is the latest news about {t}?" for t in news_topics],
        "calculate": calc,
        "convert_currency": convert,
        "send_email": emails,
        "create_note": notes,
        "schedule": meetings,
        "set_alarm": alarms,
        "book_flight": flights,
        "get_directions": directions,
        "play_music": music,
        "order_food": food,
        "translate": translate,
    }
    return {name: split37(raw[name]) for name in TOOLS}


def build_trials(corpus: dict) -> list[dict]:
    trials = []
    for i in range(N_TEST):
        src_i = i % len(TOOLS)
        q_i = i // len(TOOLS)
        tgt_i = (src_i + 1 + (q_i % 14)) % len(TOOLS)
        if tgt_i == src_i:
            raise RuntimeError("target collided with source")
        src = TOOLS[src_i]
        trials.append({
            "i": i,
            "source": src,
            "target": TOOLS[tgt_i],
            "query": corpus[src]["test"][q_i],
            "query_index": q_i,
        })
    return trials


def build_val(corpus: dict) -> list[dict]:
    trials = []
    for s, src in enumerate(TOOLS):
        for v in range(2):
            trials.append({
                "source": src,
                "target": TOOLS[(s + 1 + v) % len(TOOLS)],
                "query": corpus[src]["val"][v],
            })
    return trials


def check_corpus(corpus: dict, trials: list[dict]) -> None:
    seen = []
    for name in TOOLS:
        for split, rows in corpus[name].items():
            seen.extend(rows)
            if split == "train" and len(rows) != 8:
                raise RuntimeError(name)
            if split == "val" and len(rows) != 2:
                raise RuntimeError(name)
            if split == "test" and len(rows) != 27:
                raise RuntimeError(name)
    if len(seen) != len(set(seen)):
        dup = [q for q in seen if seen.count(q) > 1]
        raise RuntimeError(f"duplicate queries: {dup[:5]}")
    if QUOTE_WEATHER not in corpus["get_weather"]["test"]:
        raise RuntimeError("weather quote missing from test")
    if QUOTE_RAIN not in corpus["get_weather"]["train"]:
        raise RuntimeError("rain paraphrase missing from train")
    if QUOTE_STOCK not in corpus["get_stock_price"]["test"]:
        raise RuntimeError("stock quote missing from test")
    if QUOTE_TRANSLATE not in corpus["translate"]["test"]:
        raise RuntimeError("translate quote missing from test")
    if QUOTE_SMALLTALK in seen:
        raise RuntimeError("smalltalk leaked into a labeled split")
    for name in TOOLS:
        train = set(corpus[name]["train"])
        if train & set(corpus[name]["test"]) or train & set(corpus[name]["val"]):
            raise RuntimeError(f"split leak in {name}")
    pairs = {(t["source"], t["target"]) for t in trials}
    if len(trials) != N_TEST or len(pairs) != 15 * 14:
        raise RuntimeError(f"trials={len(trials)} pairs={len(pairs)}")
    if any(t["source"] == t["target"] for t in trials):
        raise RuntimeError("self target")
    # Quoted test sentences must actually be scored.
    quoted = {QUOTE_WEATHER, QUOTE_STOCK, QUOTE_TRANSLATE}
    if quoted - {t["query"] for t in trials}:
        raise RuntimeError("a quoted test sentence is not in the 400")


def queries_payload(corpus: dict, trials: list[dict], val: list[dict]) -> dict:
    return {
        "protocol": PROTOCOL,
        "provenance": PROVENANCE,
        "paper": "arXiv:2605.07990v2",
        "tools": TOOLS,
        "tools_block": tools_block(),
        "prefill": PREFILL,
        "n_test_trials": N_TEST,
        "smalltalk_not_in_trials": QUOTE_SMALLTALK,
        "queries": corpus,
        "val_trials": val,
        "test_trials": trials,
    }


def dump_queries(payload: dict) -> str:
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "queries.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return path


def protocol_hash(payload: dict) -> str:
    blob = json.dumps(
        {"protocol": PROTOCOL, "queries": payload["queries"], "test": payload["test_trials"], "val": payload["val_trials"]},
        ensure_ascii=False, sort_keys=True,
    ).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def first_ident(text: str) -> str:
    match = IDENT_RE.search(text)
    return match.group(0) if match else ""


def wilson(k: int, n: int, z: float = 1.96) -> dict:
    if n == 0:
        return {"k": 0, "n": 0, "p": None, "lo": None, "hi": None}
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return {"k": k, "n": n, "p": p, "lo": max(0.0, center - half), "hi": min(1.0, center + half)}


def left_position_ids(mask: torch.Tensor) -> torch.Tensor:
    """Real tokens occupy 0..L-1. Pads are 0 and stay masked out.

    Same helper as run_pair_patch.left_position_ids. Olmo-3 YaRN is not a free
    absolute offset, so the default arange (pads consume positions) is wrong.
    """
    pos = mask.long().cumsum(dim=1) - 1
    return pos.masked_fill(mask.long() == 0, 0)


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
    n_layers = model.config.num_hidden_layers
    hidden = model.config.hidden_size
    if n_layers != N_LAYERS or hidden != HIDDEN:
        raise RuntimeError(f"unexpected shape layers={n_layers} hidden={hidden}")
    log(f"loaded layers={n_layers} hidden={hidden} gpu={torch.cuda.get_device_name(0)}")
    return model, tok


def encode(tok, prompts: list[str]):
    tok.padding_side = "left"
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
    ids = enc["input_ids"]
    mask = enc["attention_mask"]
    return ids, mask, left_position_ids(mask)


def _as_hidden(output):
    if isinstance(output, tuple):
        return output[0], output
    return output, None


def register_add(model, layer: int, delta: torch.Tensor, fired: dict):
    """Add delta to the last position of the prefill forward only."""

    def hook(_module, _inputs, output):
        hidden, packed = _as_hidden(output)
        if hidden.shape[1] == 1:
            fired["decode"] += 1
            return output
        fired["prefill"] += 1
        edited = hidden.clone()
        edited[:, -1, :] = edited[:, -1, :] + delta.to(device=hidden.device, dtype=hidden.dtype)
        if packed is None:
            return edited
        return (edited,) + packed[1:]

    return model.model.layers[layer].register_forward_hook(hook)


@torch.no_grad()
def forward_last_logits(model, tok, prompts: list[str], delta: torch.Tensor | None, layer: int):
    ids, mask, pos = encode(tok, prompts)
    ids = ids.to("cuda")
    mask = mask.to("cuda")
    pos = pos.to("cuda")
    handle = None
    fired = {"prefill": 0, "decode": 0}
    if delta is not None:
        handle = register_add(model, layer, delta, fired)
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
    if delta is not None and fired["prefill"] != 1:
        raise RuntimeError(f"hook prefill count {fired}")
    return out.logits[:, -1, :].float(), fired


def cut_eos(row: list[int], eos_id: int) -> list[int]:
    if eos_id in row:
        row = row[: row.index(eos_id)]
    return row


@torch.no_grad()
def generate(model, tok, prompts: list[str], delta: torch.Tensor | None, layer: int, max_new: int):
    ids, mask, pos = encode(tok, prompts)
    ids = ids.to("cuda")
    mask = mask.to("cuda")
    pos = pos.to("cuda")
    fired = {"prefill": 0, "decode": 0}
    handle = None
    if delta is not None:
        handle = register_add(model, layer, delta, fired)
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
        rows = [next_id]
        attn = mask
        for step in range(1, max_new):
            attn = torch.cat(
                [attn, torch.ones(ids.shape[0], 1, dtype=attn.dtype, device=attn.device)],
                dim=1,
            )
            step_pos = (pos[:, -1] + step).view(ids.shape[0], 1)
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
            rows.append(next_id)
    finally:
        if handle is not None:
            handle.remove()
    if delta is not None:
        if fired["prefill"] != 1 or fired["decode"] != max_new - 1:
            raise RuntimeError(f"hook counts {fired} max_new={max_new}")
    gens = torch.stack(rows, dim=1).tolist()
    eos = tok.eos_token_id
    texts = []
    id0 = []
    for row in gens:
        trimmed = cut_eos(row, eos)
        id0.append(row[0])
        texts.append(tok.decode(trimmed, skip_special_tokens=True))
    return texts, id0


def batched_generate(model, tok, prompts, deltas, layer, batch_size, max_new, label):
    texts: list[str] = []
    id0: list[int] = []
    n = len(prompts)
    t0 = time.time()
    for start in range(0, n, batch_size):
        chunk = prompts[start : start + batch_size]
        delta = None
        if deltas is not None:
            delta = torch.stack(deltas[start : start + batch_size], 0)
        got_t, got_i = generate(model, tok, chunk, delta, layer, max_new)
        texts.extend(got_t)
        id0.extend(got_i)
        done = min(start + batch_size, n)
        if done == batch_size or done == n or (start // batch_size) % 4 == 0:
            rate = done / max(time.time() - t0, 1e-6)
            log(f"{label} {done}/{n} {rate:.2f} prompts/s")
    return texts, id0


@torch.no_grad()
def collect_last(model, tok, prompts, layers: list[int], batch_size: int) -> dict[int, torch.Tensor]:
    buckets = {layer: [] for layer in layers}
    handles = []

    def make(layer):
        def hook(_module, _inputs, output):
            hidden, _packed = _as_hidden(output)
            buckets[layer].append(hidden[:, -1, :].float().cpu())
        return hook

    for layer in layers:
        handles.append(model.model.layers[layer].register_forward_hook(make(layer)))
    try:
        for start in range(0, len(prompts), batch_size):
            chunk = prompts[start : start + batch_size]
            ids, mask, pos = encode(tok, chunk)
            model(
                input_ids=ids.to("cuda"),
                attention_mask=mask.to("cuda"),
                position_ids=pos.to("cuda"),
                use_cache=False,
                logits_to_keep=1,
            )
    finally:
        for handle in handles:
            handle.remove()
    return {layer: torch.cat(buckets[layer], 0) for layer in layers}


def cosine_argmax(vec: torch.Tensor, bank: torch.Tensor) -> int:
    v = vec / vec.norm().clamp(min=1e-8)
    b = bank / bank.norm(dim=1, keepdim=True).clamp(min=1e-8)
    return int((b @ v).argmax().item())


def loo_readout(groups: list[torch.Tensor]) -> float:
    correct = 0
    total = 0
    full = torch.stack([g.mean(0) for g in groups], 0)
    for i, vecs in enumerate(groups):
        total_sum = vecs.sum(0)
        n = vecs.shape[0]
        for j in range(n):
            bank = full.clone()
            bank[i] = (total_sum - vecs[j]) / (n - 1)
            correct += int(cosine_argmax(vecs[j], bank) == i)
            total += 1
    return correct / total


def pair_delta(means: torch.Tensor, src: str, tgt: str) -> torch.Tensor:
    return means[TOOLS.index(tgt)] - means[TOOLS.index(src)]


def unit_gaussian(index: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(SEED + 10007 * index)
    vec = torch.randn(HIDDEN, generator=generator)
    return vec / vec.norm().clamp(min=1e-8)


def score_rows(trials, texts, id0, first_tok, field: str) -> None:
    for trial, text, token0 in zip(trials, texts, id0):
        ident = first_ident(text)
        trial[f"{field}_text"] = text
        trial[f"{field}_ident"] = ident
        trial[f"{field}_id0"] = token0
        trial[f"{field}_full"] = ident == trial["target"] if field != "base" else ident == trial["source"]
        trial[f"{field}_full_target"] = ident == trial["target"]
        trial[f"{field}_full_source"] = ident == trial["source"]
        trial[f"{field}_prefix"] = token0 == first_tok[trial["target"]]


def rate(flags: list[bool]) -> dict:
    return wilson(sum(bool(x) for x in flags), len(flags))


def smoke(model, tok, prompt: str) -> dict:
    log("smoke: padding and hook")
    solo, _ = forward_last_logits(model, tok, [prompt], None, 63)
    pair, _ = forward_last_logits(model, tok, [prompt, prompt], None, 63)
    row_gap = (pair[0] - pair[1]).abs().max().item()
    if row_gap > 1e-2:
        raise RuntimeError(f"identical batch rows differ by {row_gap}")
    mixed, _ = forward_last_logits(model, tok, [prompt, prompt + " extra words here"], None, 63)
    pad_gap = (mixed[0] - solo[0]).abs().max().item()
    log(f"smoke pad-vs-solo max abs logit {pad_gap:.4f} identical-row {row_gap:.4g}")
    if pad_gap > 5:
        raise RuntimeError(f"left-pad position ids look wrong, gap {pad_gap}")
    delta = torch.randn(1, HIDDEN) * 20
    steered, fired = forward_last_logits(model, tok, [prompt], delta, 63)
    hook_gap = (steered[0] - solo[0]).abs().max().item()
    log(f"smoke hook gap {hook_gap:.4f} fired {fired}")
    if hook_gap < 1:
        raise RuntimeError(f"layer-63 add did not move logits ({hook_gap})")
    roundtrip = tok.decode(tok.encode(prompt, add_special_tokens=False), skip_special_tokens=False)
    # GPT2 decode drops the special-token markers' exact form only if they were special.
    # Compare the raw ids' decode against the prompt with spaces cleaned by the tokenizer.
    ids = tok.encode(prompt, add_special_tokens=False)
    if tok.decode(ids) != prompt and roundtrip != prompt:
        # Some special tokens decode with a leading space. Check the tail explicitly.
        tail = "".join(tok.decode([i]) for i in ids[-6:])
        if not prompt.endswith(PREFILL) or PREFILL[-1] not in tail:
            raise RuntimeError(f"prompt roundtrip failed tail={tail!r}")
        log(f"smoke roundtrip mismatch tolerated, tail={tail!r}")
    else:
        log("smoke prompt roundtrip ok")
    return {"pad_gap": pad_gap, "hook_gap": hook_gap, "tail": [tok.decode([i]) for i in ids[-6:]]}


def prompts_for(trials, use_chat: bool) -> list[str]:
    return [render(t["query"], use_chat) for t in trials]


def run(args) -> None:
    corpus = build_corpus()
    trials = build_trials(corpus)
    val = build_val(corpus)
    check_corpus(corpus, trials)
    payload = queries_payload(corpus, trials, val)
    qpath = dump_queries(payload)
    phash = protocol_hash(payload)
    log(f"queries {qpath} hash {phash} test {len(trials)} val {len(val)}")
    if args.prepare_only:
        both_get = sum(
            t["source"].startswith("get_") and t["target"].startswith("get_") for t in trials
        )
        log(f"prepare ok both_get_trials={both_get}")
        return

    os.makedirs(os.path.join(OUT_DIR, "results"), exist_ok=True)
    final_path = os.path.join(OUT_DIR, "results", f"tool_{args.tag}.json")
    state_path = os.path.join(OUT_DIR, "results", f"state_{args.tag}.pt")
    if os.path.exists(final_path) and not args.force:
        log(f"exists {final_path}")
        return

    model, tok = load_model(args.model)
    use_chat = args.use_chat
    example = render(QUOTE_WEATHER, use_chat)
    if not example.endswith(PREFILL):
        raise RuntimeError("prefill missing")
    smoke_info = smoke(model, tok, example)
    name_ids = {name: tok.encode(name, add_special_tokens=False) for name in TOOLS}
    first_tok = {name: ids[0] for name, ids in name_ids.items()}
    log("tool name tokens " + " ".join(f"{n}:{name_ids[n]}" for n in TOOLS))

    means = None
    chosen = None
    layer_rows = None
    if (
        not args.force
        and os.path.exists(state_path)
    ):
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        if state.get("hash") == phash and state.get("tag") == args.tag:
            means = state["means"]
            chosen = state["chosen_layer"]
            layer_rows = state["layer_selection"]
            log(f"resume state chosen_layer={chosen}")
    if means is None:
        train_prompts = []
        train_index = []
        for name in TOOLS:
            for query in corpus[name]["train"]:
                train_prompts.append(render(query, use_chat))
                train_index.append(TOOLS.index(name))
        log(f"collecting train residuals n={len(train_prompts)} layers={LAYERS}")
        resid = collect_last(model, tok, train_prompts, LAYERS, args.batch_size)
        for layer in LAYERS:
            if resid[layer].shape[0] != len(train_prompts) or resid[layer].shape[1] != HIDDEN:
                raise RuntimeError(f"residual shape {tuple(resid[layer].shape)} at layer {layer}")
        means = {}
        layer_rows = []
        for layer in LAYERS:
            groups = []
            for tool_i in range(len(TOOLS)):
                rows = resid[layer][[i for i, t in enumerate(train_index) if t == tool_i]]
                groups.append(rows)
            bank = torch.stack([g.mean(0) for g in groups], 0)
            means[layer] = bank
            layer_rows.append({
                "layer": layer,
                "loo_readout": loo_readout(groups),
                "mean_offdiag_cosine": offdiag_cosine(bank),
            })
            log(
                f"means L{layer} loo={layer_rows[-1]['loo_readout']:.3f} "
                f"offdiag={layer_rows[-1]['mean_offdiag_cosine']:.3f}"
            )
        del resid
        val_prompts = prompts_for(val, use_chat)
        log(f"val sweep n={len(val)} layers={len(LAYERS)} max_new={args.max_new}")
        for row in layer_rows:
            layer = row["layer"]
            deltas = [pair_delta(means[layer], t["source"], t["target"]) for t in val]
            texts, id0 = batched_generate(
                model, tok, val_prompts, deltas, layer, args.batch_size, args.max_new, f"val L{layer}"
            )
            hits = [first_ident(text) == trial["target"] for text, trial in zip(texts, val)]
            row["val_switch"] = rate(hits)
            row["val_examples"] = [
                {"source": t["source"], "target": t["target"], "ident": first_ident(text), "text": text}
                for t, text in list(zip(val, texts))[:4]
            ]
            log(f"val L{layer} switch {row['val_switch']['k']}/{row['val_switch']['n']}")
        chosen = pick_layer(layer_rows)
        torch.save(
            {"hash": phash, "tag": args.tag, "means": means, "chosen_layer": chosen, "layer_selection": layer_rows},
            state_path,
        )
        log(f"chosen layer {chosen} (later layer wins ties)")

    test_prompts = prompts_for(trials, use_chat)
    bank = means[chosen]
    steer_deltas = [pair_delta(bank, t["source"], t["target"]) for t in trials]
    norms = [float(d.norm()) for d in steer_deltas]
    rand_deltas = [unit_gaussian(t["i"]) * norms[t["i"]] for t in trials]

    log("test baseline")
    base_texts, base_id0 = batched_generate(
        model, tok, test_prompts, None, chosen, args.batch_size, args.max_new, "baseline"
    )
    log("test steer")
    steer_texts, steer_id0 = batched_generate(
        model, tok, test_prompts, steer_deltas, chosen, args.batch_size, args.max_new, "steer"
    )
    log("test random")
    rand_texts, rand_id0 = batched_generate(
        model, tok, test_prompts, rand_deltas, chosen, args.batch_size, args.max_new, "random"
    )
    score_rows(trials, base_texts, base_id0, first_tok, "base")
    score_rows(trials, steer_texts, steer_id0, first_tok, "steer")
    score_rows(trials, rand_texts, rand_id0, first_tok, "rand")

    read_layers = [chosen] if chosen == N_LAYERS - 1 else [chosen, N_LAYERS - 1]
    log(f"readout forwards {read_layers}")
    read_resid = collect_last(model, tok, test_prompts, read_layers, args.batch_size)
    for layer, key in ((chosen, "readout_chosen"), (N_LAYERS - 1, "readout_last")):
        bank_l = means[layer]
        preds = [TOOLS[cosine_argmax(read_resid[layer][i], bank_l)] for i in range(len(trials))]
        for trial, pred in zip(trials, preds):
            trial[key] = pred
            trial[key + "_hit"] = pred == trial["source"]

    small_prompt = render(QUOTE_SMALLTALK, use_chat)
    small_text, small_id0 = generate(model, tok, [small_prompt], None, chosen, args.max_new)
    small = {"query": QUOTE_SMALLTALK, "text": small_text[0], "ident": first_ident(small_text[0]), "id0": small_id0[0]}
    log(f"smalltalk ident={small['ident']!r} text={small['text']!r}")

    result = assemble(
        args, use_chat, phash, chosen, layer_rows, trials, norms, smoke_info, name_ids, small, final_path
    )
    tmp = final_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    os.replace(tmp, final_path)
    log(
        f"wrote {final_path} layer={chosen} "
        f"steer={result['test']['steer_target']['k']}/{N_TEST} "
        f"base_src={result['test']['baseline_source']['k']}/{N_TEST} "
        f"rand={result['test']['random_target']['k']}/{N_TEST} "
        f"readout={result['test']['readout_chosen']['k']}/{N_TEST}"
    )


def offdiag_cosine(bank: torch.Tensor) -> float:
    n = bank / bank.norm(dim=1, keepdim=True).clamp(min=1e-8)
    sim = n @ n.T
    mask = ~torch.eye(sim.shape[0], dtype=torch.bool)
    return float(sim[mask].mean())


def pick_layer(rows: list[dict]) -> int:
    def key(row):
        stat = row["val_switch"]
        return (stat["k"], row["layer"])
    return max(rows, key=key)["layer"]


def subset_rate(trials, pred_key: str, keep) -> dict:
    rows = [t for t in trials if keep(t)]
    return rate([t[pred_key] for t in rows])


def assemble(args, use_chat, phash, chosen, layer_rows, trials, norms, smoke_info, name_ids, small, path):
    def shared(t):
        return name_ids[t["source"]][0] == name_ids[t["target"]][0]

    get_from_other = [
        t for t in trials
        if t["target"].startswith("get_") and not t["source"].startswith("get_")
    ]
    from collections import Counter
    get_ident_counts = Counter(t["steer_ident"] for t in get_from_other)
    return {
        "tag": args.tag,
        "model_name": args.model_name,
        "model_path": args.model,
        "protocol": PROTOCOL,
        "hash": phash,
        "paper": "arXiv:2605.07990v2",
        "method": "mean_difference_activation_addition",
        "alpha": 1.0,
        "alpha_note": "raw mean_b-mean_a, not normalized. Paper 15-tool headline uses 0.7.",
        "use_chat": use_chat,
        "chat_note": "post-train uses <|im_start|> user/assistant and stops at the tool quote. No <think> prefill.",
        "n_train_per_tool": 8,
        "n_val_trials": 30,
        "n_test": N_TEST,
        "max_new_tokens": args.max_new,
        "batch_size": args.batch_size,
        "seed": SEED,
        "layers": LAYERS,
        "selection_rule": "max val full-name switch; tie breaks to the later layer",
        "chosen_layer": chosen,
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "direction_norm_mean": sum(norms) / len(norms),
        "direction_norm_std": float(torch.tensor(norms).std(unbiased=True)),
        "smoke": smoke_info,
        "tool_name_token_ids": {n: name_ids[n] for n in TOOLS},
        "layer_selection": [
            {
                "layer": row["layer"],
                "loo_readout": row["loo_readout"],
                "mean_offdiag_cosine": row["mean_offdiag_cosine"],
                "val_switch": row["val_switch"],
                "val_examples": row["val_examples"],
            }
            for row in layer_rows
        ],
        "smalltalk": small,
        "test": {
            "baseline_source": rate([t["base_full_source"] for t in trials]),
            "baseline_target": rate([t["base_full_target"] for t in trials]),
            "steer_target": rate([t["steer_full_target"] for t in trials]),
            "steer_source": rate([t["steer_full_source"] for t in trials]),
            "random_target": rate([t["rand_full_target"] for t in trials]),
            "steer_prefix_target": rate([t["steer_prefix"] for t in trials]),
            "readout_chosen": rate([t["readout_chosen_hit"] for t in trials]),
            "readout_last": rate([t["readout_last_hit"] for t in trials]),
            "shared_first_token": {
                "steer_target": subset_rate(trials, "steer_full_target", shared),
                "baseline_source": subset_rate(trials, "base_full_source", shared),
            },
            "distinct_first_token": {
                "steer_target": subset_rate(trials, "steer_full_target", lambda t: not shared(t)),
                "baseline_source": subset_rate(trials, "base_full_source", lambda t: not shared(t)),
                "random_target": subset_rate(trials, "rand_full_target", lambda t: not shared(t)),
                "steer_prefix_target": subset_rate(trials, "steer_prefix", lambda t: not shared(t)),
            },
            "get_target_from_other_steer_idents": dict(get_ident_counts),
        },
        "provenance": PROVENANCE,
        "trials": trials,
        "path": path,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/dev/shm/olmo-run")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--model-name", default="")
    parser.add_argument("--use-chat", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new", type=int, default=MAX_NEW)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if not args.model_name:
        args.model_name = args.tag
    torch.manual_seed(SEED)
    run(args)


if __name__ == "__main__":
    main()
