"""用 Claude 造训练数据。

任务：
  decolor  翻译腔文本 -> 地道白话，得到 (白话 -> 真实翻译腔) 改写对
  meme     白话 -> 古文翻译腔段子文风（只用于 classical）
  chat     用户问题 -> 带翻译腔的回答
  score    给文本的翻译腔浓度打 0-3 分，用于训练风格分类器

默认走 Message Batches API（半价，异步）。流程：
  python -m data_pipeline.synth_pairs submit  --task decolor --style classical \
      --input data/pairs/classical/niutrans.jsonl --field tgt --limit 30000 \
      --out data/synth/classical_decolor.jsonl
  python -m data_pipeline.synth_pairs collect --out data/synth/classical_decolor.jsonl   # 可反复执行直到完成
小规模试跑可用 sync 子命令（并发直接调用）。
"""
import argparse
import hashlib
import json
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request
from tqdm import tqdm

from .prompts import system_for
from .textutil import read_jsonl

MODEL = "claude-opus-5-5"
BATCH_MAX = 50_000


def get_field(row: dict, field: str) -> str | None:
    if field == "user":
        for m in row.get("messages", []):
            if m["role"] == "user":
                return m["content"]
        return None
    return row.get(field)


def load_inputs(path, field, limit, seed, min_chars, max_chars, truncate=False):
    items, seen = [], set()
    for r in read_jsonl(path):
        t = get_field(r, field)
        if t and truncate:
            t = t[:max_chars]
        if not t or not (min_chars <= len(t) <= max_chars) or t in seen:
            continue
        seen.add(t)
        items.append(t)
    random.Random(seed).shuffle(items)
    return items[:limit] if limit else items


def custom_id(task, style, text) -> str:
    return hashlib.md5(f"{task}|{style}|{text}".encode()).hexdigest()


def build_params(task, style, text, model, effort):
    return MessageCreateParamsNonStreaming(
        model=model,
        max_tokens=1024 if task != "score" else 16,
        system=system_for(task, style),
        output_config={"effort": effort},
        messages=[{"role": "user", "content": text}],
    )


def to_record(task, style, inp: str, out: str) -> dict | None:
    out = out.strip().strip("“”\"")
    if not out:
        return None
    if task == "score":
        m = re.search(r"[0-3]", out)
        return {"text": inp, "style": style, "score": int(m.group())} if m else None
    if task == "decolor":
        user, assistant = out, inp  # 白话 -> 原始翻译腔
        kind = "rewrite"
    elif task == "meme":
        user, assistant = inp, out
        kind = "rewrite"
    else:
        user, assistant = inp, out
        kind = "chat"
    return {"style": style, "task": kind, "source": f"synth_{task}",
            "messages": [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]}


def text_of(message) -> str:
    return "".join(b.text for b in message.content if b.type == "text")


def state_path(out):
    return out + ".state.json"


def done_ids(out) -> set:
    if not os.path.exists(out + ".ids"):
        return set()
    with open(out + ".ids") as f:
        return {l.strip() for l in f}


def append(out, cid, rec):
    with open(out, "a", encoding="utf-8") as f:
        if rec is not None:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with open(out + ".ids", "a") as f:
        f.write(cid + "\n")


def cmd_submit(args, client):
    items = load_inputs(args.input, args.field, args.limit, args.seed, args.min_chars, args.max_chars,
                        args.truncate)
    done = done_ids(args.out)
    todo = {custom_id(args.task, args.style, t): t for t in items}
    todo = {k: v for k, v in todo.items() if k not in done}
    print(f"待提交 {len(todo)} 条（已完成 {len(done)}）")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    state = {"task": args.task, "style": args.style, "inputs": {}, "batches": []}
    if os.path.exists(state_path(args.out)):
        with open(state_path(args.out)) as f:
            state = json.load(f)
    keys = list(todo)
    for i in range(0, len(keys), BATCH_MAX):
        chunk = keys[i : i + BATCH_MAX]
        batch = client.messages.batches.create(requests=[
            Request(custom_id=k, params=build_params(args.task, args.style, todo[k], args.model, args.effort))
            for k in chunk
        ])
        state["batches"].append(batch.id)
        state["inputs"].update({k: todo[k] for k in chunk})
        print(f"提交 batch {batch.id}（{len(chunk)} 条）")
        with open(state_path(args.out), "w") as f:
            json.dump(state, f, ensure_ascii=False)


def cmd_collect(args, client):
    with open(state_path(args.out)) as f:
        state = json.load(f)
    done = done_ids(args.out)
    pending = []
    for bid in state["batches"]:
        batch = client.messages.batches.retrieve(bid)
        c = batch.request_counts
        print(f"{bid}: {batch.processing_status} ok={c.succeeded} err={c.errored} "
              f"processing={c.processing} expired={c.expired}")
        if batch.processing_status != "ended":
            pending.append(bid)
            continue
        n_ok = n_bad = 0
        for res in client.messages.batches.results(bid):
            cid = res.custom_id
            if cid in done:
                continue
            if res.result.type == "succeeded" and res.result.message.stop_reason in ("end_turn", "max_tokens"):
                rec = to_record(state["task"], state["style"], state["inputs"][cid], text_of(res.result.message))
                append(args.out, cid, rec)
                done.add(cid)
                n_ok += 1
            else:
                n_bad += 1  # 不记入 ids，下次 submit 会重新提交
        print(f"  写入 {n_ok}，失败/拒绝 {n_bad}")
    if pending:
        print(f"{len(pending)} 个 batch 仍在处理，稍后再运行 collect")


def cmd_sync(args, client):
    items = load_inputs(args.input, args.field, args.limit, args.seed, args.min_chars, args.max_chars,
                        args.truncate)
    done = done_ids(args.out)
    todo = [(custom_id(args.task, args.style, t), t) for t in items]
    todo = [(k, t) for k, t in todo if k not in done]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    def call(cid, text):
        p = build_params(args.task, args.style, text, args.model, args.effort)
        msg = client.beta.messages.create(**p, betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        if msg.stop_reason == "refusal":
            return cid, text, None
        return cid, text, text_of(msg)

    with ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(call, k, t) for k, t in todo]
        for fut in tqdm(as_completed(futs), total=len(futs)):
            try:
                cid, inp, out = fut.result()
            except anthropic.APIError as e:
                print(f"[error] {e}")
                continue
            append(args.out, cid, to_record(args.task, args.style, inp, out) if out else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["submit", "collect", "sync"])
    ap.add_argument("--task", choices=["decolor", "meme", "chat", "score"])
    ap.add_argument("--style", choices=["classical", "english", "japanese"])
    ap.add_argument("--input")
    ap.add_argument("--field", default="text", help="输入字段：text / tgt / user（取第一条用户消息）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min_chars", type=int, default=10)
    ap.add_argument("--max_chars", type=int, default=400)
    ap.add_argument("--truncate", action="store_true", help="超长输入截断而不是丢弃（用于 score）")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--effort", default="low", choices=["low", "medium", "high"])
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    client = anthropic.Anthropic()
    if args.cmd == "collect":
        cmd_collect(args, client)
    else:
        assert args.task and args.style and args.input, "submit/sync 需要 --task --style --input"
        (cmd_submit if args.cmd == "submit" else cmd_sync)(args, client)


if __name__ == "__main__":
    main()
