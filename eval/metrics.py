"""在固定测试集上生成并打分，输出对比表。

    python -m eval.metrics --models small=ckpt/sft-style-small/model.pt base=ckpt/sft-style/model.pt \
        qwen=ckpt/sft-style-qwen/hf --tokenizer data/tokenizer.json --clf data/style_clf.pkl \
        --styles classical --out runs/eval/m5

指标：
  style    风格分类器 P(浓)                       越高越好
  marker   含该风格关键标记的比例                    越高越好
  fidelity 改写输出与输入的句向量余弦相似度（改写任务） 越高越好；输出加戏越多越低
  keep     原文二元组在改写输出中出现的比例（改写任务） 越高越好；只看原文信息是否保留
  ppl      参考大模型下的困惑度（可选 --ppl_model）   越低越好
  judge    千问 1-5 综合打分（可选 --judge，产生费用；key 见 .env.example）
  len / distinct2  平均长度 / 二元组去重率（检查复读）
"""
import argparse
import json
import math
import os
import re

from data_pipeline.textutil import read_jsonl

MARKERS = {
    "classical": ["呜呼", "悲夫", "哉", "岂", "难道", "没有不", "莫不", "我听说", "听闻", "罢了", "啊！", "古人", "方圆"],
    "english": ["哦，", "我的上帝", "见鬼", "伙计", "亲爱的", "听着", "该死", "天哪", "天啊", "老兄", "就像", "我发誓"],
    "japanese": ["……", "呢", "的说", "什么的", "难道说", "可恶", "果然", "那个", "事到如今", "区区", "纳尼", "诶"],
}
TESTSET = os.path.join(os.path.dirname(__file__), "testset")


_PUNCT = re.compile(r"[\s，。！？、；：“”‘’（）《》…—,.!?;:'\"()-]")


def keep_ratio(src: str, out: str) -> float:
    """原文的二元组有多少出现在输出里：衡量原文信息是否被保留，不受加戏内容长短影响。"""
    s = _PUNCT.sub("", src)
    grams = {s[i : i + 2] for i in range(len(s) - 1)}
    o = _PUNCT.sub("", out)
    return sum(g in o for g in grams) / max(len(grams), 1)


def distinct2(text: str) -> float:
    grams = [text[i : i + 2] for i in range(len(text) - 1)]
    return len(set(grams)) / max(len(grams), 1)


def generate_all(name, path, args, items):
    out_path = os.path.join(args.out, f"gen_{name}.jsonl")
    if os.path.exists(out_path) and not args.regen:
        return list(read_jsonl(out_path))
    from model.chat import ChatEngine

    eng = ChatEngine(path, args.tokenizer)
    rows = []
    with open(out_path, "w", encoding="utf-8") as f:
        for style in args.styles:
            for it in items:
                out = eng.reply([{"role": "user", "content": it["text"]}], style, task=it["task"],
                                temperature=args.temperature, max_new_tokens=args.max_new_tokens)
                r = {**it, "model": name, "style": style, "output": out.strip()}
                rows.append(r)
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{name}: 生成 {len(rows)} 条 -> {out_path}")
    return rows


def add_fidelity(rows, model_name):
    from sentence_transformers import SentenceTransformer

    st = SentenceTransformer(model_name)
    rw = [r for r in rows if r["task"] == "rewrite"]
    a = st.encode([r["text"] for r in rw], normalize_embeddings=True)
    b = st.encode([r["output"] or " " for r in rw], normalize_embeddings=True)
    for r, x, y in zip(rw, a, b):
        r["fidelity"] = float((x * y).sum())


def add_ppl(rows, model_name):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_name)
    lm = AutoModelForCausalLM.from_pretrained(model_name, dtype="auto").to(dev).eval()
    for r in rows:
        ids = tok(r["output"], return_tensors="pt").input_ids.to(dev)
        if ids.size(1) < 2:
            continue
        with torch.no_grad():
            r["ppl"] = math.exp(lm(ids, labels=ids).loss.item())


JUDGE_PROMPT = """请评价一段“{name}”风格的中文输出。任务：{task}。
用户输入：{inp}
模型输出：{out}

按 1-5 分综合打分：腔调是否浓且自然好笑、是否通顺、{extra}。只输出一个数字。"""


def add_judge(rows, model):
    from concurrent.futures import ThreadPoolExecutor

    from data_pipeline.llm import get_client
    from data_pipeline.prompts import STYLE_NAMES

    client = get_client()

    def one(r):
        extra = "是否保留了原意" if r["task"] == "rewrite" else "是否切题回答"
        resp = client.chat.completions.create(
            model=model, max_tokens=8, extra_body={"enable_thinking": False},
            messages=[{"role": "user", "content": JUDGE_PROMPT.format(
                name=STYLE_NAMES[r["style"]], task="把白话改写成该风格" if r["task"] == "rewrite" else "用该风格对话",
                inp=r["text"], out=r["output"], extra=extra)}],
        )
        m = re.search(r"[1-5]", resp.choices[0].message.content or "")
        if m:
            r["judge"] = int(m.group())

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(one, rows))


def summarize(rows, clf):
    groups = {}
    for r in rows:
        groups.setdefault((r["model"], r["style"], r["task"]), []).append(r)
    table = []
    for (model, style, task), rs in sorted(groups.items()):
        outs = [r["output"] for r in rs]
        rec = {"model": model, "style": style, "task": task, "n": len(rs)}
        if clf and style in clf.models:
            rec["style_p"] = sum(clf.score(outs, style)) / len(outs)
        rec["marker"] = sum(any(m in o for m in MARKERS[style]) for o in outs) / len(outs)
        for k in ("fidelity", "ppl", "judge"):
            vals = [r[k] for r in rs if k in r]
            if vals:
                rec[k] = sum(vals) / len(vals)
        if task == "rewrite":
            rec["keep"] = sum(keep_ratio(r["text"], r["output"]) for r in rs) / len(rs)
        rec["len"] = sum(map(len, outs)) / len(outs)
        rec["distinct2"] = sum(map(distinct2, outs)) / len(outs)
        table.append(rec)
    return table


def to_markdown(table) -> str:
    cols = ["model", "style", "task", "n", "style_p", "marker", "fidelity", "keep", "ppl", "judge", "len", "distinct2"]
    cols = [c for c in cols if any(c in r for r in table)]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in table:
        cells = [f"{r[c]:.3f}" if isinstance(r.get(c), float) else str(r.get(c, "")) for c in cols]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="name=path，path 为 .pt 或 HF 目录")
    ap.add_argument("--tokenizer", default="data/tokenizer.json")
    ap.add_argument("--styles", nargs="+", default=["classical"])
    ap.add_argument("--clf")
    ap.add_argument("--embed_model", default="BAAI/bge-small-zh-v1.5")
    ap.add_argument("--no_fidelity", action="store_true")
    ap.add_argument("--ppl_model")
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--judge_model", default="qwen-flash")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--regen", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    items = [{**r, "task": "rewrite"} for r in read_jsonl(os.path.join(TESTSET, "rewrite.jsonl"))]
    items += [{**r, "task": "chat"} for r in read_jsonl(os.path.join(TESTSET, "chat.jsonl"))]

    rows = []
    for spec in args.models:
        name, path = spec.split("=", 1)
        rows += generate_all(name, path, args, items)
    # 输入原文本身作为基线：风格分应很低，fidelity 为 1
    rows += [{**it, "model": "_input", "style": s, "output": it["text"]}
             for s in args.styles for it in items if it["task"] == "rewrite"]

    clf = None
    if args.clf:
        from .style_classifier import StyleClassifier

        clf = StyleClassifier.load(args.clf)
    if not args.no_fidelity:
        add_fidelity(rows, args.embed_model)
    if args.ppl_model:
        add_ppl(rows, args.ppl_model)
    if args.judge:
        add_judge([r for r in rows if r["model"] != "_input"], args.judge_model)

    table = summarize(rows, clf)
    md = to_markdown(table)
    print(md)
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write(md + "\n")
    with open(os.path.join(args.out, "scored.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
