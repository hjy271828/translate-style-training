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
                    help="改为按风格分排序保留前这一比例（仍要求 >= min_tgt）；适合腔调整体偏淡的数据")
    args = ap.parse_args()

    clf = StyleClassifier.load(args.clf)
    rows = [r for p in args.inputs for r in read_jsonl(p)]
    kept = []
    by_style = {}
    for r in rows:
        by_style.setdefault(r["style"], []).append(r)
    for style, rs in by_style.items():
        tgt = clf.score([last(r["messages"], "assistant") for r in rs], style)
        src = clf.score([last(r["messages"], "user") for r in rs], style)
        qs = sorted(tgt)
        print(f"{style} 回复风格分分位数 "
              + " ".join(f"p{int(q * 100)}={qs[min(int(q * len(qs)), len(qs) - 1)]:.2f}"
                         for q in (0.1, 0.25, 0.5, 0.75, 0.9)))
        cands = [(r, t) for r, t, s in zip(rs, tgt, src)
                 if not (r.get("task") == "rewrite" and s > args.max_src)]
        thr = args.min_tgt
        if args.top_frac is not None and cands:
            ranked = sorted((t for _, t in cands), reverse=True)
            thr = max(thr, ranked[min(int(len(ranked) * args.top_frac), len(ranked) - 1)])
        n0 = len(kept)
        kept += [{**r, "style_score": round(t, 3)} for r, t in cands if t >= thr]
        print(f"{style}: {len(rs)} -> 输入侧合格 {len(cands)} -> 保留 {len(kept) - n0}（阈值 {thr:.3f}）")
    print(f"{write_jsonl(args.out, kept)} -> {args.out}")


if __name__ == "__main__":
    main()
