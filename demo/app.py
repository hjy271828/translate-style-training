"""Gradio 网页 demo。

    python -m demo.app --model ckpt/sft-style/model.pt --tokenizer data/tokenizer.json
"""
import argparse

import gradio as gr

from model.chat import ChatEngine

STYLE_LABELS = {"古文翻译腔": "classical", "英文翻译腔": "english", "日文翻译腔": "japanese", "无": None}


def content_text(c) -> str:
    """Gradio 6 的消息内容可能是字符串、dict 或内容块列表。"""
    if isinstance(c, str):
        return c
    if isinstance(c, dict):
        return c.get("text", "")
    if isinstance(c, list):
        return "".join(content_text(x) for x in c)
    return str(c)


def build(eng: ChatEngine):
    def chat(message, history, style_label, temperature):
        msgs = [{"role": m["role"], "content": content_text(m["content"])} for m in history]
        msgs.append({"role": "user", "content": content_text(message)})
        out = ""
        for piece in eng.stream(msgs, STYLE_LABELS[style_label], temperature=temperature):
            out += piece
            yield out

    def rewrite(text, style_label, temperature):
        out = ""
        for piece in eng.stream([{"role": "user", "content": text}], STYLE_LABELS[style_label], task="rewrite",
                                temperature=temperature):
            out += piece
            yield out

    with gr.Blocks(title="translate-style-training") as app:
        with gr.Row():
            style = gr.Radio(list(STYLE_LABELS), value="古文翻译腔", label="风格")
            temperature = gr.Slider(0.0, 1.5, value=0.7, step=0.05, label="temperature")
        with gr.Tab("对话"):
            gr.ChatInterface(chat, additional_inputs=[style, temperature])
        with gr.Tab("改写"):
            src = gr.Textbox(label="白话原文", lines=4)
            dst = gr.Textbox(label="翻译腔", lines=6)
            gr.Button("改写").click(rewrite, [src, style, temperature], dst)
    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", default="data/tokenizer.json")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    build(ChatEngine(args.model, args.tokenizer)).launch(server_name=args.host, server_port=args.port)


if __name__ == "__main__":
    main()
