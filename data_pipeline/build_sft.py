"""组装 SFT 数据集：统一格式、长度过滤、派生改写对、混入通用对话、按哈希切分验证集。

    python -m data_pipeline.build_sft --mix configs/sft_mix.yaml --stage chat
    python -m data_pipeline.build_sft --mix configs/sft_mix.yaml --stage style
    python -m data_pipeline.build_sft ... --styles classical   # 只用部分风格
"""
import argparse
import os
import random
from collections import Counter

import yaml

from .textutil import read_jsonl, text_hash, write_jsonl


def total_chars(row) -> int:
    return sum(len(m["content"]) for m in row["messages"])


def valid(row) -> bool:
    msgs = row["messages"]
    return (
        len(msgs) >= 2
        and msgs[-1]["role"] == "assistant"
        and all(m["content"].strip() for m in msgs)
    )


def derive_rewrites(row) -> list[dict]:
    """benson：origin_answer -> 风格回答；swift：origin 与 conversations 逐轮对齐时取 assistant 对。"""
    out = []
    style = row.get("style")
    if row.get("origin_answer"):
        out.append((row["origin_answer"], row["messages"][-1]["content"]))
    origin = row.get("origin")
    if origin and len(origin) == len(row["messages"]):
        for o, s in zip(origin, row["messages"]):
            if o["role"] == s["role"] == "assistant" and o["content"] != s["content"]:
                out.append((o["content"], s["content"]))
    return [{"style": style, "task": "rewrite", "source": "derived",
             "messages": [{"role": "user", "content": a}, {"role": "assistant", "content": b}]}
            for a, b in out]


def templated_shingles(texts: list[str], k: int, min_frac: float, min_count: int) -> set[str]:
    """在同一来源的回复里反复出现的长片段，通常是生成数据时照抄的提示词范例。"""
    df = Counter()
    for t in texts:
        df.update({t[i : i + k] for i in range(len(t) - k + 1)})
    thr = max(min_count, int(min_frac * len(texts)))
    return {g for g, c in df.items() if c >= thr}


def has_shingle(text: str, bad: set[str], k: int) -> bool:
    return any(text[i : i + k] in bad for i in range(len(text) - k + 1))


def drop_templated(rows: list[dict], cfg: dict) -> list[dict]:
    """把对话截断到第一条照抄范例的回复之前；截断后不足一轮的丢弃。"""
    k = cfg.get("k", 12)
    texts = [m["content"] for r in rows for m in r["messages"] if m["role"] == "assistant"]
    if len(texts) < cfg.get("min_rows", 1000):
        return rows
    bad = templated_shingles(texts, k, cfg.get("min_frac", 0.005), cfg.get("min_count", 20))
    out = []
    for r in rows:
        msgs = r["messages"]
        cut = next((i for i, m in enumerate(msgs) if m["role"] == "assistant" and has_shingle(m["content"], bad, k)),
                   len(msgs))
        msgs = msgs[:cut]
        while msgs and msgs[-1]["role"] != "assistant":
            msgs = msgs[:-1]
        if len(msgs) >= 2:
            keep = {**r, "messages": msgs}
            if r.get("origin") and cut < len(r["messages"]):
                keep["origin"] = None
            if r.get("origin_answer") and cut < len(r["messages"]):
                keep["origin_answer"] = None
            out.append(keep)
    print(f"  模板过滤: {len(rows)} -> {len(out)}（{len(bad)} 个高频片段）")
    return out


def too_long_rewrite(row, cfg) -> bool:
    """改写回复长于 ratio × 输入 + slack 字时视为注水跑题。"""
    if not cfg or row.get("task") != "rewrite":
        return False
    user = row["messages"][0]["content"]
    return len(row["messages"][-1]["content"]) > cfg["ratio"] * len(user) + cfg.get("slack", 0)


def slim(row) -> dict:
    return {"style": row.get("style"), "task": row.get("task", "chat"),
            "messages": [{"role": m["role"], "content": m["content"]} for m in row["messages"]]}


def split_write(rows, out_dir, name, val_ratio):
    train, val = [], []
    for r in rows:
        key = text_hash(r["messages"][0]["content"] + r["messages"][-1]["content"])
        (val if int(key[:8], 16) / 0xFFFFFFFF < val_ratio else train).append(r)
    os.makedirs(out_dir, exist_ok=True)
    write_jsonl(os.path.join(out_dir, f"{name}_train.jsonl"), train)
    write_jsonl(os.path.join(out_dir, f"{name}_val.jsonl"), val)
    print(f"{name}: train={len(train)} val={len(val)}")


def load(files, max_chars):
    for p in files:
        if not os.path.exists(p):
            print(f"[skip] {p} 不存在")
            continue
        for r in read_jsonl(p):
            if valid(r) and total_chars(r) <= max_chars:
                yield r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mix", required=True)
    ap.add_argument("--stage", choices=["chat", "style"], required=True)
    ap.add_argument("--styles", nargs="*", help="只保留这些风格")
    args = ap.parse_args()
    with open(args.mix) as f:
        mix = yaml.safe_load(f)
    rng = random.Random(mix["seed"])
    max_chars = mix["max_chars"]

    if args.stage == "chat":
        spec = mix["chat"]
        rows = [slim(r) for r in load(spec["files"], max_chars)]
        rng.shuffle(rows)
        split_write(rows[: spec["max_examples"]], mix["out_dir"], "chat", mix["val_ratio"])
        return

    spec = mix["style"]
    rows, seen = [], set()
    n_long = 0
    raw = []
    for src in spec["sources"]:
        part = list(load([src["file"]], max_chars))
        if part and spec.get("template_filter"):
            print(src["file"])
            part = drop_templated(part, spec["template_filter"])
        cap = src.get("max_examples")
        if cap and len(part) > cap:
            rng.shuffle(part)
            part = part[:cap]
            print(f"  抽样 {src['file']}: -> {cap}")
        raw += part
    for r in raw:
        cands = [r] + (derive_rewrites(r) if spec.get("derive_rewrites") else [])
        for c in cands:
            if args.styles and c.get("style") not in args.styles:
                continue
            key = text_hash(c["messages"][0]["content"] + c["messages"][-1]["content"])
            if key in seen or total_chars(c) > max_chars:
                continue
            if too_long_rewrite(c, spec.get("rewrite_length")):
                n_long += 1
                continue
            seen.add(key)
            rows.append(slim(c))

    if spec.get("rewrite_length"):
        print(f"改写长度过滤：去掉 {n_long} 条")
    n_plain = int(len(rows) * spec["plain_chat_ratio"] / (1 - spec["plain_chat_ratio"]))
    plain = [slim(r) for r in load(mix["chat"]["files"], max_chars)]
    rng.shuffle(plain)
    for r in plain[:n_plain]:
        r["style"], r["task"] = None, "chat"
        rows.append(r)

    rng.shuffle(rows)
    print(Counter((r["style"], r["task"]) for r in rows))
    split_write(rows, mix["out_dir"], "style", mix["val_ratio"])


if __name__ == "__main__":
    main()
