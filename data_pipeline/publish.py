"""把数据集发布到 Hugging Face Hub。

公开版（默认）：千问生成的数据、过滤结果、风格 SFT 数据（去掉上游未声明许可的 Benson 英文数据）、分词器。
    python -m data_pipeline.publish --repo USER/translate-style-training-data
存档版：额外包含通用对话 SFT 数据、原始对话数据、风格分类器、日志，可选预训练 .bin；必须私有。
    python -m data_pipeline.publish --repo USER/translate-style-training-archive --archive --private [--include_pretrain]
加 --dry_run 只在本地生成目录，不上传。
"""
import argparse
import glob
import json
import os
import shutil

os.environ["HF_ENDPOINT"] = "https://huggingface.co"  # 上传必须走官方地址，镜像只能下载

from model.publish import stage  # noqa: E402

from .textutil import read_jsonl  # noqa: E402

UNLICENSED_STYLES = {"english"}  # 英文腔数据全部来自 Benson114（上游未声明许可）

DESCRIPTIONS = [
    ("synth/classical_decolor", "NiuTrans 古译今译文 → 千问改写的白话。user 为白话，assistant 为原译文（教材腔）"),
    ("synth/classical_chat", "通用对话问题 → 千问用古文翻译腔回答"),
    ("synth/classical_meme_q", "40 字内问题 → 短梗文改写（带字数上限，v4 用）"),
    ("synth/classical_meme_s", "40 字内陈述句 → 短梗文改写（带字数上限，v4 用）"),
    ("synth/classical_meme", "第一批梗文改写，篇幅长（v3 用）"),
    ("synth/classical_score", "文本的古文翻译腔浓度 0-3 分，训练风格分类器用"),
    ("filtered/classical_decolor", "去掉两侧几乎相同的改写对"),
    ("filtered/classical_chat", "风格分类器过滤后的古文腔对话"),
    ("filtered/classical_meme_long", "过滤后的长梗文（v3）"),
    ("filtered/classical_meme", "过滤后的短梗文（v4）"),
    ("sft/v3/", "v3（已发布主模型）的风格 SFT 训练/验证集"),
    ("sft/v4/", "v4 的风格 SFT 训练/验证集"),
    ("sft/chat/", "SFT 阶段 1 通用对话数据"),
    ("sft_raw/", "下载后统一格式的原始对话数据"),
    ("pretrain/", "预训练 token 流（uint16，分词器见 tokenizer.json）"),
    ("tokenizer.json", "16k byte-level BPE 分词器"),
    ("pretrain_stats.json", "预训练语料各类别 token 数"),
    ("style_clf.pkl", "风格分类器（sklearn pickle）"),
    ("logs/", "训练与数据处理日志"),
]

CARD = """---
language: zh
license: other
pretty_name: translate-style-training 翻译腔数据
tags: [chinese, style-transfer, synthetic]
---

# translate-style-training 翻译腔数据

训练 translate-style-training 翻译腔小模型用到的数据。{model_line}

所有 jsonl 每行一条；对话数据格式为 `{{"style": "classical", "task": "rewrite"|"chat", "messages": [{{"role": ..., "content": ...}}]}}`。

## 文件

| 路径 | 条数 | 内容 |
|---|---|---|
{files}

## 生成与过滤

- 回复由 qwen-flash 经批量接口生成，提示词见代码仓库 `data_pipeline/prompts.py`。
- 风格对话：用字符 n-gram 风格分类器去掉腔调不足的回复。
- 改写对：去掉白话侧与译文几乎相同的对；梗文只要求回复够浓。
- 组装 SFT 时去掉在同一来源中反复出现的长片段（照抄提示词范例的回复），并混入 10% 普通对话。

## 来源

| 来源 | 用途 | 许可 |
|---|---|---|
| NiuTrans/Classical-Modern | 教材腔改写对的译文侧 | MIT |
| swift/classical_chinese_translate（ModelScope） | 古文腔对话、派生改写对 | Apache-2.0 |
| jingyaogong/minimind_dataset | 问题与陈述句输入、普通对话 | 见上游 |
| Benson114/Translational-Style-ChatLLM | 英文腔对话 | 上游未声明许可；{benson_line} |
| qwen-flash | synth/ 中的全部回复 | 见千问平台条款 |
| 维基百科、Fineweb-Edu-Chinese 等 | 打分数据中的文本片段 | 见上游 |
"""


def describe(path: str) -> str:
    for prefix, text in DESCRIPTIONS:
        if path.startswith(prefix):
            return text
    return ""


def count_rows(path: str) -> str:
    if path.endswith(".jsonl"):
        with open(path, "rb") as f:
            return f"{sum(1 for _ in f):,}"
    return ""


def copy_jsonl(src: str, dst: str, drop_styles: set) -> None:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, "w", encoding="utf-8") as f:
        for r in read_jsonl(src):
            if r.get("style") not in drop_styles:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


def plan(archive: bool, include_pretrain: bool) -> list[tuple[str, str, bool]]:
    """(源文件, 仓库内路径, 是否需要去掉未授权风格)"""
    items = []

    def add(pattern, dest_dir, filt=False):
        for p in sorted(glob.glob(pattern)):
            items.append((p, os.path.join(dest_dir, os.path.basename(p)), filt))

    add("data/synth/*.jsonl", "synth")
    add("data/filtered/*.jsonl", "filtered")
    add("data/sft_v3/style_*.jsonl", "sft/v3", filt=True)
    add("data/sft/style_*.jsonl", "sft/v4", filt=True)
    items.append(("data/tokenizer.json", "tokenizer.json", False))
    items.append(("data/pretrain/stats.json", "pretrain_stats.json", False))
    if archive:
        add("data/sft/chat_*.jsonl", "sft/chat")
        add("data/sft_raw/*.jsonl", "sft_raw")
        add("logs/*.log", "logs")
        items.append(("data/style_clf.pkl", "style_clf.pkl", False))
        if include_pretrain:
            add("data/pretrain/*.bin", "pretrain")
    return [(s, d, f) for s, d, f in items if os.path.exists(s)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--archive", action="store_true")
    ap.add_argument("--include_pretrain", action="store_true", help="存档版附带预训练 .bin（约 10GB）")
    ap.add_argument("--keep_unlicensed", action="store_true", help="公开版也保留 Benson 英文数据")
    ap.add_argument("--model_repo", default="")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--staging", default="data/hf_release")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()
    if args.archive and not args.private:
        raise SystemExit("存档版包含上游未声明许可的数据，必须加 --private")

    drop = set() if (args.archive or args.keep_unlicensed) else UNLICENSED_STYLES
    shutil.rmtree(args.staging, ignore_errors=True)
    rows = []
    for src, dst, filt in plan(args.archive, args.include_pretrain):
        out = os.path.join(args.staging, dst)
        if filt and drop:
            copy_jsonl(src, out, drop)
        else:
            stage(src, out)
        rows.append(f"| `{dst}` | {count_rows(out)} | {describe(dst)} |")
        print(f"{dst:<45} <- {src}")
    if not rows:
        raise SystemExit("没有找到任何数据文件，请在项目根目录运行")

    card = CARD.format(
        model_line=f"模型：[{args.model_repo}](https://huggingface.co/{args.model_repo})" if args.model_repo else "",
        files="\n".join(rows),
        benson_line="本仓库包含" if not drop else "本仓库不含（sft/ 中已去掉英文腔样本）",
    )
    with open(os.path.join(args.staging, "README.md"), "w", encoding="utf-8") as f:
        f.write(card)
    print(f"staging -> {args.staging}")

    if args.dry_run:
        return
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(args.repo, repo_type="dataset", private=args.private, exist_ok=True)
    api.upload_folder(repo_id=args.repo, repo_type="dataset", folder_path=args.staging,
                      commit_message="Upload translate-style-training data")
    print(f"done -> https://huggingface.co/datasets/{args.repo}")


if __name__ == "__main__":
    main()
