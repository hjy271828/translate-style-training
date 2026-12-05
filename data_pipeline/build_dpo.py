"""构造 DPO 偏好对：对每个 prompt 采样 k 个回复，按 风格分 × 内容保真 打分，取最好/最差。

    python -m data_pipeline.build_dpo --model ckpt/sft-style/model.pt --tokenizer data/tokenizer.json \
        --clf data/style_clf.pkl --input data/sft/style_train.jsonl --n 5000 --out data/dpo/pairs.jsonl
"""
import argparse
import json
import os
import random

from eval.style_classifier import StyleClassifier
from model.chat import ChatEngine

from .textutil import read_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", default="data/tokenizer.json")
    ap.add_argument("--clf", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--fidelity_weight", type=float, default=0.5, help="改写任务中保真分的权重")
    ap.add_argument("--min_margin", type=float, default=0.2)
    ap.add_argument("--embed_model", default="BAAI/bge-small-zh-v1.5")
    ap.add_argument("--no_fidelity", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows = [r for r in read_jsonl(args.input) if r.get("style") and len(r["messages"]) == 2]
    random.Random(args.seed).shuffle(rows)
    rows = rows[: args.n]

    eng = ChatEngine(args.model, args.tokenizer)
    clf = StyleClassifier.load(args.clf)
    st = None
    if not args.no_fidelity:
        from sentence_transformers import SentenceTransformer

        st = SentenceTransformer(args.embed_model)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    kept = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            prompt = r["messages"][:1]
            cands = list({eng.reply(prompt, r["style"], task=r.get("task"), temperature=args.temperature).strip()
                          for _ in range(args.k)} - {""})
            if len(cands) < 2:
                continue
            scores = clf.score(cands, r["style"])
            if st is not None and r.get("task") == "rewrite":
                emb = st.encode([prompt[0]["content"]] + cands, normalize_embeddings=True)
                fid = (emb[1:] @ emb[0]).tolist()
                w = args.fidelity_weight
                scores = [(1 - w) * s + w * fi for s, fi in zip(scores, fid)]
            best = max(range(len(cands)), key=scores.__getitem__)
            worst = min(range(len(cands)), key=scores.__getitem__)
            if scores[best] - scores[worst] < args.min_margin:
                continue
            f.write(json.dumps({"style": r["style"], "task": r.get("task"), "prompt": prompt,
                                "chosen": cands[best], "rejected": cands[worst],
                                "margin": round(scores[best] - scores[worst], 3)}, ensure_ascii=False) + "\n")
            kept += 1
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(rows)} kept={kept}", flush=True)
    print(f"{kept} pairs -> {args.out}")


if __name__ == "__main__":
    main()
