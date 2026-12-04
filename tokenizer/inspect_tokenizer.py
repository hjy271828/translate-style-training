"""检查分词效果：压缩率（字/token）和若干风格关键词的切分。"""
import argparse
import json

from tokenizers import Tokenizer

PROBES = ["呜呼哀哉", "岂不是", "悲夫", "我听说", "哦，我的上帝", "伙计", "见鬼", "纳尼", "的说", "果然还是", "事到如今"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--sample", help="jsonl，用于统计压缩率")
    ap.add_argument("--n", type=int, default=2000)
    args = ap.parse_args()
    tok = Tokenizer.from_file(args.tokenizer)

    for p in PROBES:
        enc = tok.encode(p)
        print(f"{p:<10} -> {[p[a:b] for a, b in enc.offsets]}")

    if args.sample:
        chars = toks = 0
        with open(args.sample, encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= args.n:
                    break
                text = json.loads(line)["text"]
                chars += len(text)
                toks += len(tok.encode(text).ids)
        print(f"chars/token = {chars / max(toks, 1):.3f}")


if __name__ == "__main__":
    main()
