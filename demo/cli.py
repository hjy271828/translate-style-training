"""命令行交互。

    python -m demo.cli --model ckpt/sft-style/model.pt --tokenizer data/tokenizer.json --style classical

命令：/style classical|english|japanese|none   /mode chat|rewrite   /reset   /quit
rewrite 模式下每句独立改写，不带上下文。
"""
import argparse

from model.chat import ChatEngine
from tokenizer.special import STYLES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", default="data/tokenizer.json")
    ap.add_argument("--style", default="classical", choices=[*STYLES, "none"])
    ap.add_argument("--mode", default="chat", choices=["chat", "rewrite"])
    ap.add_argument("--temperature", type=float, default=0.7)
    args = ap.parse_args()

    eng = ChatEngine(args.model, args.tokenizer)
    style = None if args.style == "none" else args.style
    mode = args.mode
    history: list[dict] = []
    print(f"style={style} mode={mode}  (/style /mode /reset /quit)")
    while True:
        try:
            text = input("你> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            continue
        if text.startswith("/"):
            cmd, _, val = text.partition(" ")
            if cmd == "/quit":
                break
            if cmd == "/style" and (val in STYLES or val == "none"):
                style = None if val == "none" else val
            elif cmd == "/mode" and val in ("chat", "rewrite"):
                mode = val
            elif cmd != "/reset":
                print("未知命令")
                continue
            history = []
            print(f"style={style} mode={mode}")
            continue

        msgs = (history if mode == "chat" else []) + [{"role": "user", "content": text}]
        print("模型> ", end="", flush=True)
        reply = ""
        for piece in eng.stream(msgs, style, task=mode, temperature=args.temperature):
            reply += piece
            print(piece, end="", flush=True)
        print()
        if mode == "chat":
            history = msgs + [{"role": "assistant", "content": reply}]


if __name__ == "__main__":
    main()
