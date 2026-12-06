"""把模型发布到 Hugging Face Hub。

    python -m model.publish --repo USER/translate-style-training --main ckpt/sft-style-v3/model.pt \\
        --extra base=ckpt/pretrain-base/model.pt chat=ckpt/sft-chat/model.pt v4=ckpt/sft-style-v4/model.pt \\
        --eval_dir runs/eval/classical_cmp

仓库结构：
  根目录     主模型，transformers 可直接加载
  <name>/    其他模型（from_pretrained(repo, subfolder=name)）
  native/    原始 .pt 和分词器，用本仓库代码继续训练
  eval/      评测表和生成结果
加 --dry_run 只在本地生成目录，不上传。
"""
import argparse
import json
import os
import shutil

# 上传必须走官方地址；镜像（如 hf-mirror.com）只能下载。huggingface_hub 在导入时读取该变量。
os.environ["HF_ENDPOINT"] = "https://huggingface.co"

from tokenizer.chat import CHAT_TEMPLATE  # noqa: E402

from .io import export_hf, load_model  # noqa: E402

CARD = """---
language: zh
license: {license}
library_name: transformers
pipeline_tag: text-generation
tags: [chinese, style-transfer, from-scratch]
---

# translate-style-training

从零训练的 {params} 参数中文小模型，会说"翻译腔"。用风格 token 切换腔调，支持白话改写和多轮对话。

- `<|style:classical|>` 古文翻译腔（主要训练目标）
- `<|style:english|>` 英文译制片腔
- `<|style:japanese|>` 日文腔：token 已预留，未训练，不要用

改写任务在风格 token 后加 `<|reserved_0|>`，不加就是对话。

## 用法

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "{repo}"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo)

def run(text, style="classical", rewrite=True):
    system = f"<|style:{{style}}|>" + ("<|reserved_0|>" if rewrite else "")
    msgs = [{{"role": "system", "content": system}}, {{"role": "user", "content": text}}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=False)
    out = model.generate(ids, max_new_tokens=200, do_sample=True, temperature=0.7, top_p=0.9,
                         repetition_penalty=1.1, eos_token_id=tok.convert_tokens_to_ids("<|im_end|>"))
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)

print(run("我的手机昨天摔坏了"))                 # 改写
print(run("怎么才能早睡早起？", rewrite=False))   # 对话
```

## 文件

| 路径 | 内容 |
|---|---|
{files}

## 训练

LLaMA 结构（RMSNorm、RoPE、SwiGLU、GQA），{layers} 层，hidden {hidden}，上下文 {ctx}，词表 16k（自训练 BPE）。

1. 预训练：约 49 亿 token（通用中文 77%，古文/古译今、英中、日中译文与对话各占一部分），单卡约 9 小时。
2. SFT 阶段 1：约 49 万条通用对话。
3. SFT 阶段 2：古文翻译腔对话与改写（qwen-flash 批量生成，经风格分类器和模板过滤）、英文翻译腔对话，混入 10% 普通对话。

数据见 {data_repo}。{code_line}

## 评测

固定测试集：60 条白话改写、30 个对话开场。`marker` 为含腔调标志词的比例，`keep` 为原文二元组在改写中保留的比例，`fidelity` 为句向量相似度。

{eval_table}

## 局限

1.1 亿参数，知识很少，会编造事实。改写时为了腔调常会加戏或改动原意。长段落、长对话容易跑题，适合一两句话的短输入。

## 样例

以下为评测集上的原始输出（temperature 0.7，未挑选）。

{samples}
"""


def stage(path: str, dst: str):
    """硬链接到 staging 目录，跨文件系统时复制。"""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst):
        os.remove(dst)
    try:
        os.link(path, dst)
    except OSError:
        shutil.copy2(path, dst)


def sample_lines(gen_path: str, n_rewrite: int, n_chat: int) -> str:
    if not gen_path or not os.path.exists(gen_path):
        return "（无）"
    rows = [json.loads(l) for l in open(gen_path, encoding="utf-8") if l.strip()]
    rows = [r for r in rows if r.get("style") == "classical"]
    out = []
    for task, n, label in (("rewrite", n_rewrite, "改写"), ("chat", n_chat, "对话")):
        for r in [r for r in rows if r["task"] == task][:n]:
            out.append(f"**{label}** {r['text']}\n\n> {r['output'].strip()}\n")
    return "\n".join(out) or "（无）"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="如 yourname/translate-style-training")
    ap.add_argument("--main", required=True, help="主模型 .pt，放在仓库根目录")
    ap.add_argument("--main_name", default="style-v3", help="主模型在 native/ 中的文件名")
    ap.add_argument("--extra", nargs="*", default=[], help="name=path，其他模型放在 <name>/ 子目录")
    ap.add_argument("--tokenizer", default="data/tokenizer.json")
    ap.add_argument("--eval_dir", help="评测输出目录，复制 summary.md 和 gen_*.jsonl")
    ap.add_argument("--samples", help="用于模型卡样例的生成结果；默认取 eval_dir 中主模型的 gen 文件")
    ap.add_argument("--data_repo", default="", help="数据集仓库 id，写进模型卡")
    ap.add_argument("--code_url", default="", help="代码仓库地址，写进模型卡")
    ap.add_argument("--license", default="apache-2.0")
    ap.add_argument("--no_native", action="store_true", help="不上传原始 .pt")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--staging", default="ckpt/hf_release")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    shutil.rmtree(args.staging, ignore_errors=True)
    os.makedirs(args.staging)
    main_model = load_model(args.main)
    export_hf(main_model, args.staging, args.tokenizer, CHAT_TEMPLATE)
    files = [("根目录", f"主模型（{args.main_name}）")]
    extras = [e.split("=", 1) for e in args.extra]
    for name, path in extras:
        export_hf(load_model(path), os.path.join(args.staging, name), args.tokenizer, CHAT_TEMPLATE)
        files.append((f"`{name}/`", f"{name}，`from_pretrained(repo, subfolder=\"{name}\")`"))
        print(f"导出 {name} <- {path}")

    if not args.no_native:
        stage(args.main, os.path.join(args.staging, "native", f"{args.main_name}.pt"))
        for name, path in extras:
            stage(path, os.path.join(args.staging, "native", f"{name}.pt"))
        stage(args.tokenizer, os.path.join(args.staging, "native", "tokenizer.json"))
        files.append(("`native/`", "原始 .pt 与分词器，用代码仓库继续训练或推理"))

    eval_table, samples_path = "（无）", args.samples
    if args.eval_dir:
        for fn in os.listdir(args.eval_dir):
            if fn == "summary.md" or (fn.startswith("gen_") and fn.endswith(".jsonl")):
                stage(os.path.join(args.eval_dir, fn), os.path.join(args.staging, "eval", fn))
        summary = os.path.join(args.eval_dir, "summary.md")
        if os.path.exists(summary):
            eval_table = open(summary, encoding="utf-8").read().strip()
        files.append(("`eval/`", "评测表与各模型在测试集上的全部输出"))
        if not samples_path:
            guess = os.path.join(args.eval_dir, f"gen_{args.main_name.split('-')[-1]}.jsonl")
            samples_path = guess if os.path.exists(guess) else None

    cfg = main_model.config
    card = CARD.format(
        license=args.license, repo=args.repo, params=f"{main_model.num_params() / 1e6:.0f}M",
        files="\n".join(f"| {a} | {b} |" for a, b in files), layers=cfg.num_layers, hidden=cfg.hidden_size,
        ctx=cfg.max_seq_len, data_repo=f"[{args.data_repo}](https://huggingface.co/datasets/{args.data_repo})"
        if args.data_repo else "数据集仓库", code_line=f"代码：{args.code_url}" if args.code_url else "",
        eval_table=eval_table, samples=sample_lines(samples_path, 6, 2),
    )
    with open(os.path.join(args.staging, "README.md"), "w", encoding="utf-8") as f:
        f.write(card)
    print(f"staging -> {args.staging}")

    if args.dry_run:
        return
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(args.repo, private=args.private, exist_ok=True)
    api.upload_folder(repo_id=args.repo, folder_path=args.staging, commit_message="Upload translate-style-training models")
    print(f"done -> https://huggingface.co/{args.repo}")


if __name__ == "__main__":
    main()
