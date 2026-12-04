"""清洗预训练文本：规范化、长度/中文比例/重复行过滤、精确去重、可选 MinHash 近似去重。

    python -m data_pipeline.clean --inputs data/text/subtitle_en/*.jsonl \
        --out data/clean/subtitle_en.jsonl --minhash
"""
import argparse

from tqdm import tqdm

from .textutil import dup_line_ratio, han_ratio, normalize, read_jsonl, text_hash, write_jsonl


def ngrams(text: str, n: int = 5):
    return {text[i : i + n] for i in range(max(1, len(text) - n + 1))}


def clean(rows, min_chars, max_chars, min_han, max_dup_lines, minhash: bool, threshold: float):
    seen = set()
    lsh = None
    if minhash:
        from datasketch import MinHash, MinHashLSH

        lsh = MinHashLSH(threshold=threshold, num_perm=64)
    stats = {"in": 0, "short": 0, "han": 0, "dup_lines": 0, "exact_dup": 0, "near_dup": 0, "out": 0}

    for i, r in enumerate(rows):
        stats["in"] += 1
        text = normalize(r["text"])
        if len(text) < min_chars:
            stats["short"] += 1
            continue
        text = text[:max_chars]
        if han_ratio(text) < min_han:
            stats["han"] += 1
            continue
        if dup_line_ratio(text) > max_dup_lines:
            stats["dup_lines"] += 1
            continue
        h = text_hash(text)
        if h in seen:
            stats["exact_dup"] += 1
            continue
        seen.add(h)
        if lsh is not None:
            m = MinHash(num_perm=64)
            for g in ngrams(text):
                m.update(g.encode())
            if lsh.query(m):
                stats["near_dup"] += 1
                continue
            lsh.insert(str(i), m)
        stats["out"] += 1
        yield {**r, "text": text}
    print(stats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min_chars", type=int, default=20)
    ap.add_argument("--max_chars", type=int, default=20000)
    ap.add_argument("--min_han", type=float, default=0.3)
    ap.add_argument("--max_dup_lines", type=float, default=0.3)
    ap.add_argument("--minhash", action="store_true")
    ap.add_argument("--threshold", type=float, default=0.8)
    args = ap.parse_args()

    def rows():
        for p in args.inputs:
            yield from read_jsonl(p)

    it = clean(tqdm(rows(), desc="clean"), args.min_chars, args.max_chars, args.min_han,
               args.max_dup_lines, args.minhash, args.threshold)
    n = write_jsonl(args.out, it)
    print(f"{n} -> {args.out}")


if __name__ == "__main__":
    main()
