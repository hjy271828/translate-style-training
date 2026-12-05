"""用风格分类器过滤 SFT 数据：assistant 回复要够浓；改写任务的输入（白话侧）要够淡。

    python -m data_pipeline.style_filter --clf data/style_clf.pkl \
        --inputs data/synth/classical_decolor.jsonl --out data/filtered/classical_decolor.jsonl
"""
import argparse

from eval.style_classifier import StyleClassifier

from .textutil import read_jsonl, write_jsonl


def last(msgs, role):
    for m in reversed(msgs):
        if m["role"] == role:
            return m["content"]
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clf", required=True)
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min_tgt", type=float, default=0.5, help="assistant 回复的最低风格分")
    ap.add_argument("--max_src", type=float, default=0.5, help="改写任务中用户输入的最高风格分")
    ap.add_argument("--top_frac", type=float, default=None,
                    help="按排序分保留前这一比例（仍要求 >= min_tgt）")
    ap.add_argument("--margin", type=float, default=None,
                    help="改写任务改用相对标准：回复风格分 - 输入风格分 >= margin（替代 max_src），"
                         "并按这个差值排序。适合输入输出主题相同、分类器会被题材带偏的数据")
    ap.add_argument("--max_sim", type=float, default=None,
                    help="改写任务：输入与回复的字符相似度上限，去掉几乎没改动的对（不使用分类器）")
    args = ap.parse_args()

    def quantiles(name, vals):
        qs = sorted(vals)
        print(f"  {name} 分位数 " + " ".join(
            f"p{int(q * 100)}={qs[min(int(q * len(qs)), len(qs) - 1)]:.2f}" for q in (0.1, 0.25, 0.5, 0.75, 0.9)))

    clf = StyleClassifier.load(args.clf)
    rows = [r for p in args.inputs for r in read_jsonl(p)]
    kept = []
    by_style = {}
    for r in rows:
        by_style.setdefault(r["style"], []).append(r)
    for style, rs in by_style.items():
        tgt = clf.score([last(r["messages"], "assistant") for r in rs], style)
        src = clf.score([last(r["messages"], "user") for r in rs], style)
        print(f"{style}:")
        if args.max_sim is not None:
            from difflib import SequenceMatcher

            n0 = len(kept)
            for r, t in zip(rs, tgt):
                u, a = last(r["messages"], "user"), last(r["messages"], "assistant")
                if r.get("task") == "rewrite" and SequenceMatcher(None, u, a).ratio() > args.max_sim:
                    continue
                kept.append({**r, "style_score": round(t, 3)})
            print(f"  {len(rs)} -> 保留 {len(kept) - n0}（相似度 <= {args.max_sim}）")
            continue
        quantiles("回复风格分", tgt)
        quantiles("输入风格分", src)
        cands = []  # (row, 回复风格分, 排序分)
        for r, t, s in zip(rs, tgt, src):
            if t < args.min_tgt:
                continue
            if r.get("task") == "rewrite":
                if args.margin is not None:
                    if t - s < args.margin:
                        continue
                    cands.append((r, t, t - s))
                    continue
                if s > args.max_src:
                    continue
            cands.append((r, t, t))
        if args.margin is not None:
            quantiles("差值", [k for _, _, k in cands] or [0.0])
        thr = None
        if args.top_frac is not None and cands:
            ranked = sorted((k for _, _, k in cands), reverse=True)
            thr = ranked[min(int(len(ranked) * args.top_frac), len(ranked) - 1)]
        n0 = len(kept)
        kept += [{**r, "style_score": round(t, 3)} for r, t, k in cands if thr is None or k >= thr]
        print(f"  {len(rs)} -> 合格 {len(cands)} -> 保留 {len(kept) - n0}"
              + (f"（排序分阈值 {thr:.3f}）" if thr is not None else ""))
    print(f"{write_jsonl(args.out, kept)} -> {args.out}")


if __name__ == "__main__":
    main()
