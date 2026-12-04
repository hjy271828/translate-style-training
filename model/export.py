"""导出为 transformers 可直接加载的目录。

    python -m model.export --model ckpt/sft-style/model.pt --tokenizer data/tokenizer.json --out ckpt/hf/translate-style-training
"""
import argparse

from tokenizer.chat import CHAT_TEMPLATE

from .io import export_hf, load_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    export_hf(load_model(args.model), args.out, args.tokenizer, CHAT_TEMPLATE)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
