"""用千问（qwen-flash）造训练数据。

任务：
  decolor  翻译腔文本 -> 地道白话，得到 (白话 -> 真实翻译腔) 改写对
  meme     白话 -> 古文翻译腔段子文风（只用于 classical）
  chat     用户问题 -> 带翻译腔的回答
  score    给文本的翻译腔浓度打 0-3 分，用于训练风格分类器

默认走 DashScope OpenAI 兼容 Batch 接口（半价，异步）。API key 见 .env.example。流程：
  python -m data_pipeline.synth_pairs submit  --task decolor --style classical \
      --input data/pairs/classical/niutrans.jsonl --field tgt --limit 30000 \
      --out data/synth/classical_decolor.jsonl
  python -m data_pipeline.synth_pairs collect --out data/synth/classical_decolor.jsonl   # 可反复执行直到完成
小规模试跑可用 sync 子命令（并发实时调用）。
"""
import argparse
import hashlib
import json
import os
import random
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm

from .llm import default_model, get_client
from .prompts import system_for
from .textutil import han_ratio, read_jsonl

ENDPOINT = "/v1/chat/completions"
BATCH_MAX = 50_000  # DashScope 单文件上限
FINAL = {"completed", "failed", "expired", "cancelled"}


def get_field(row: dict, field: str) -> str | None:
    if field in ("user", "assistant"):  # 第一条该角色的消息
        for m in row.get("messages", []):
            if m["role"] == field:
                return m["content"]
        return None
    return row.get(field)


_SENT_END = re.compile(r"(?<=[。！？!?])")
_NOT_PROSE = re.compile(r"[#*|`<>\[\]{}=_/\\0-9a-zA-Z]")


def split_sentences(text: str) -> list[str]:
    """切成以句末标点结尾的句子，丢掉含数字、英文、Markdown 等非日常口语的句子。"""
    out = []
    for s in _SENT_END.split(text):
        s = s.strip().lstrip("“”\"'，、：；- ")
        if s and s[-1] in "。！？!?" and not _NOT_PROSE.search(s) and han_ratio(s) > 0.6:
            out.append(s)
    return out


def load_inputs(path, field, limit, seed, min_chars, max_chars, truncate=False, sentences=False):
    items, seen = [], set()
    # 只需少量样本时不必读完整个大文件（如十几 GB 的通用语料）；够抽样的候选数就停
    max_items = limit * 50 if limit else None
    for r in read_jsonl(path):
        if max_items and len(items) >= max_items:
            break
        t = get_field(r, field)
        if not t:
            continue
        for t in split_sentences(t) if sentences else [t]:
            if truncate:
                t = t[:max_chars]
            if not (min_chars <= len(t) <= max_chars) or t in seen:
                continue
            seen.add(t)
            items.append(t)
    random.Random(seed).shuffle(items)
    return items[:limit] if limit else items


def custom_id(task, style, text) -> str:
    return hashlib.md5(f"{task}|{style}|{text}".encode()).hexdigest()


def meme_limit(text: str) -> int:
    """梗文字数上限：原文三倍，至少 40、至多 150 字（与 build_sft 的长度过滤一致且更严）。"""
    return max(40, min(150, 3 * len(text)))


def build_body(task, style, text, model) -> dict:
    # 千问不会自己控制长度（不论原文多长都写 350 字左右），所以给每条单独写明字数上限
    user = f"{text}\n\n（改写结果不超过 {meme_limit(text)} 字）" if task == "meme" else text
    return {
        "model": model,
        "messages": [{"role": "system", "content": system_for(task, style)}, {"role": "user", "content": user}],
        "max_tokens": 1024 if task != "score" else 8,
        "enable_thinking": False,
        # 段子需要多样性，否则比喻和人物会反复撞车
        **({"temperature": 1.0} if task == "meme" else {}),
    }


def request_line(cid, body) -> str:
    return json.dumps({"custom_id": cid, "method": "POST", "url": ENDPOINT, "body": body}, ensure_ascii=False)


def parse_output_line(line: str) -> tuple[str, str | None]:
    """返回 (custom_id, 回复文本)；失败或被截断/过滤时文本为 None。"""
    r = json.loads(line)
    resp = r.get("response") or {}
    if r.get("error") or resp.get("status_code") != 200:
        return r["custom_id"], None
    choice = resp["body"]["choices"][0]
    if choice.get("finish_reason") != "stop":  # 被截断或被过滤的回复不能当训练目标
        return r["custom_id"], None
    return r["custom_id"], choice["message"]["content"]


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


def state_path(out):
    return out + ".state.json"


def read_ids(path) -> set:
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return {l.strip() for l in f}


def append(out, cid, rec):
    with open(out, "a", encoding="utf-8") as f:
        if rec is not None:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with open(out + ".ids", "a") as f:
        f.write(cid + "\n")


def mark_failed(out, cid):
    with open(out + ".failed", "a") as f:
        f.write(cid + "\n")


def pending_items(args):
    items = load_inputs(args.input, args.field, args.limit, args.seed, args.min_chars, args.max_chars,
                        args.truncate, args.sentences)
    skip = read_ids(args.out + ".ids")
    if not args.retry_failed:
        skip |= read_ids(args.out + ".failed")
    todo = {custom_id(args.task, args.style, t): t for t in items}
    return {k: v for k, v in todo.items() if k not in skip}, len(skip)


def cmd_submit(args, client):
    todo, n_skip = pending_items(args)
    print(f"待提交 {len(todo)} 条（跳过已完成/失败 {n_skip}）")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    state = {"task": args.task, "style": args.style, "inputs": {}, "batches": []}
    if os.path.exists(state_path(args.out)):
        with open(state_path(args.out)) as f:
            state = json.load(f)

    keys = list(todo)
    for i in range(0, len(keys), BATCH_MAX):
        chunk = keys[i : i + BATCH_MAX]
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", encoding="utf-8", delete=False) as tmp:
            for k in chunk:
                tmp.write(request_line(k, build_body(args.task, args.style, todo[k], args.model)) + "\n")
        with open(tmp.name, "rb") as fh:
            file = client.files.create(file=fh, purpose="batch")
        os.unlink(tmp.name)
        batch = client.batches.create(input_file_id=file.id, endpoint=ENDPOINT, completion_window="24h")
        state["batches"].append({"id": batch.id, "done": False})
        state["inputs"].update({k: todo[k] for k in chunk})
        print(f"提交 batch {batch.id}（{len(chunk)} 条）")
        with open(state_path(args.out), "w") as f:
            json.dump(state, f, ensure_ascii=False)


def cmd_collect(args, client):
    if not os.path.exists(state_path(args.out)):
        print(f"{args.out}: 还没有提交过（找不到 {state_path(args.out)}），跳过")
        return
    with open(state_path(args.out)) as f:
        state = json.load(f)
    done = read_ids(args.out + ".ids")
    n_pending = 0
    for b in state["batches"]:
        if b["done"]:
            continue
        batch = client.batches.retrieve(b["id"])
        c = batch.request_counts
        print(f"{b['id']}: {batch.status} total={c.total} ok={c.completed} failed={c.failed}")
        if batch.status not in FINAL:
            n_pending += 1
            continue
        n_ok = n_bad = 0
        if batch.output_file_id:
            text = client.files.content(batch.output_file_id).text
            for line in text.splitlines():
                if not line.strip():
                    continue
                cid, out = parse_output_line(line)
                if cid in done:
                    continue
                rec = to_record(state["task"], state["style"], state["inputs"][cid], out) if out else None
                if rec is None:
                    mark_failed(args.out, cid)
                    n_bad += 1
                    continue
                append(args.out, cid, rec)
                done.add(cid)
                n_ok += 1
        if batch.error_file_id:
            for line in client.files.content(batch.error_file_id).text.splitlines():
                if line.strip():
                    mark_failed(args.out, json.loads(line)["custom_id"])
                    n_bad += 1
        b["done"] = True
        print(f"  写入 {n_ok}，失败 {n_bad}")
    with open(state_path(args.out), "w") as f:
        json.dump(state, f, ensure_ascii=False)
    if n_pending:
        print(f"{n_pending} 个 batch 仍在处理，稍后再运行 collect")


def cmd_sync(args, client):
    todo, _ = pending_items(args)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    def call(cid, text):
        body = build_body(args.task, args.style, text, args.model)
        extra = {"enable_thinking": body.pop("enable_thinking")}
        resp = client.chat.completions.create(**body, extra_body=extra)
        choice = resp.choices[0]
        return cid, text, choice.message.content if choice.finish_reason == "stop" else None

    with ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(call, k, t) for k, t in todo.items()]
        for fut in tqdm(as_completed(futs), total=len(futs)):
            try:
                cid, inp, out = fut.result()
            except Exception as e:  # 单条失败不影响其他请求，下次运行会重试
                print(f"[error] {e}")
                continue
            rec = to_record(args.task, args.style, inp, out) if out else None
            if rec is None:
                mark_failed(args.out, cid)
            else:
                append(args.out, cid, rec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["submit", "collect", "sync"])
    ap.add_argument("--task", choices=["decolor", "meme", "chat", "score"])
    ap.add_argument("--style", choices=["classical", "english", "japanese"])
    ap.add_argument("--input")
    ap.add_argument("--field", default="text", help="输入字段：text / tgt / user / assistant（取第一条该角色的消息）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min_chars", type=int, default=10)
    ap.add_argument("--max_chars", type=int, default=400)
    ap.add_argument("--truncate", action="store_true", help="超长输入截断而不是丢弃（用于 score）")
    ap.add_argument("--sentences", action="store_true", help="把输入字段切成句子，每句作为一条输入")
    ap.add_argument("--retry_failed", action="store_true", help="重新提交之前失败的条目")
    ap.add_argument("--model", default=None, help="默认取 .env 中的 QWEN_MODEL，否则 qwen-flash")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    args.model = args.model or default_model()

    client = get_client()
    if args.cmd == "collect":
        cmd_collect(args, client)
    else:
        assert args.task and args.style and args.input, "submit/sync 需要 --task --style --input"
        (cmd_submit if args.cmd == "submit" else cmd_sync)(args, client)


if __name__ == "__main__":
    main()
