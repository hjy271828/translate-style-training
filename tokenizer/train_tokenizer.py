"""训练 byte-level BPE 分词器。

输入是若干 jsonl（读 text 字段）或纯文本文件，可按字符数上限截取。
    python -m tokenizer.train_tokenizer --inputs data/pretrain/*.jsonl --out data/tokenizer.json
"""
import argparse
import json
import random

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from .special import SPECIAL_TOKENS


def iter_texts(paths, max_chars_per_file: int, sample_rate: float, seed: int):
    rng = random.Random(seed)
    for path in paths:
        n = 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                text = json.loads(line)["text"] if path.endswith(".jsonl") else line
                if not text.strip():
                    continue
                # 大文件按比例随机抽，避免只取到文件开头
                if rng.random() > sample_rate:
                    continue
                n += len(text)
                yield text
                if n >= max_chars_per_file:
                    break


def build_tokenizer() -> Tokenizer:
    tok = Tokenizer(models.BPE(byte_fallback=False))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()
    return tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vocab_size", type=int, default=16384)
    ap.add_argument("--max_chars_per_file", type=int, default=200_000_000)
    ap.add_argument("--sample_rate", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    tok = build_tokenizer()
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tok.train_from_iterator(iter_texts(args.inputs, args.max_chars_per_file, args.sample_rate, args.seed), trainer)
    tok.save(args.out)
    print(f"vocab={tok.get_vocab_size()} -> {args.out}")


if __name__ == "__main__":
    main()
