# translate-style-training

从零训练的 1.1 亿参数中文小模型，会说"翻译腔"。用风格 token 切换腔调，支持白话改写和多轮对话。

![demo](docs/pictures/demo.png)

- 模型：[hjy271828/translate-style-training](https://huggingface.co/hjy271828/translate-style-training)
- 数据：[hjy271828/translate-style-training-data](https://huggingface.co/datasets/hjy271828/translate-style-training-data)

目前完成了古文翻译腔；英文译制片腔能用（只训练了现成对话数据）；日文腔还没训练。

## 试玩

只用 transformers：

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "hjy271828/translate-style-training"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo)

def run(text, style="classical", rewrite=True):
    system = f"<|style:{style}|>" + ("<|reserved_0|>" if rewrite else "")
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": text}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=False)
    out = model.generate(ids, max_new_tokens=200, do_sample=True, temperature=0.7, top_p=0.9,
                         repetition_penalty=1.1, eos_token_id=tok.convert_tokens_to_ids("<|im_end|>"))
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)

print(run("我的手机昨天摔坏了"))                 # 改写
print(run("怎么才能早睡早起？", rewrite=False))   # 对话
```

用本仓库的命令行和网页 demo（CPU 也能跑）：

```bash
uv sync --extra demo
uv run hf download hjy271828/translate-style-training --local-dir ckpt/hf
uv run python -m demo.cli --model ckpt/hf --style classical --temperature 0.5
uv run python -m demo.app --model ckpt/hf          # http://127.0.0.1:7860
```

命令行里：`/mode rewrite` 改写、`/mode chat` 对话、`/style classical|english|none` 换腔调、`/reset` 清空上下文。改写最适合一两句话的短句；换话题时 `/reset`，否则小模型容易被上文带跑。

## 效果

固定测试集：60 条白话改写、30 个对话开场，temperature 0.7。

| 版本 | 对话 marker | 改写 marker | 改写 keep | 改写 fidelity | 改写长度 |
|---|---|---|---|---|---|
| v2 | 1.000 | 0.367 | 0.561 | 0.863 | 50 |
| **v3（发布）** | 1.000 | 0.917 | 0.555 | 0.703 | 81 |
| v4 | 1.000 | 0.983 | 0.138 | 0.540 | 47 |

`marker`：含"呜呼""岂""没有不""我听说"等标志词的比例。`keep`：原文二元组在改写中保留的比例。`fidelity`：与原文的句向量相似度。测试集输入平均 15 字。

- v2 一半以上的改写几乎照抄原文。
- v3 腔调稳定、原意大体保留，但偏长，长输入容易跑题。
- v4 最短最浓，但变成"我听说＋离谱比喻＋悲夫"的固定套路，原文内容基本丢光。

各版本在测试集上的全部输出见模型仓库的 `eval/`。

## 格式

```
<|im_start|>system
<|style:classical|><|reserved_0|><|im_end|>
<|im_start|>user
大家都觉得这个方案很好。<|im_end|>
<|im_start|>assistant
```

风格 token：`<|style:classical|>`、`<|style:english|>`、`<|style:japanese|>`（未训练）。改写在风格 token 后加任务 token `<|reserved_0|>`，不加是对话；不加 system 是普通对话。

## 模型

| | small | base（发布） |
|---|---|---|
| 参数 | 31M | 113M |
| 层 / hidden | 8 / 512 | 16 / 768 |
| heads / kv | 8 / 2 | 12 / 4 |
| 上下文 | 512 | 1024 |

LLaMA 结构（RMSNorm、RoPE、SwiGLU、GQA），16k byte-level BPE 词表，参数命名与 `LlamaForCausalLM` 一致。

## 完整训练流程

单张 RTX 6000D（85GB）、120GB 内存、180GB 数据盘上跑通。

### 0. 环境

```bash
scripts/setup.sh        # 安装 uv 和依赖
uv run pytest
```

在国内服务器上，先把下面几行加进 `~/.bashrc`；下载 GitHub 上的东西前临时开代理（AutoDL：`source /etc/network_turbo`），用完 `unset http_proxy https_proxy`：

```bash
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/root/autodl-tmp/cache/hf
export UV_CACHE_DIR=/root/autodl-tmp/cache/uv
export UV_DEFAULT_INDEX=https://mirrors.aliyun.com/pypi/simple
export UV_HTTP_TIMEOUT=300
```

### 1. 数据（几小时）

```bash
scripts/run_data.sh                 # 或 scripts/run_data.sh <数据源...>，数据源见 configs/sources.yaml
cat data/pretrain/stats.json
```

下载 → 清洗去重 → 训练分词器 → 按 `configs/data_mix.yaml` 打包预训练数据（约 49 亿 token）→ 组装通用对话 SFT 数据（约 49 万条）。中途失败只重跑没完成的数据源。OPUS 字幕服务器在芬兰，国内很慢：可以在本机下载 `en-zh_cn.txt.zip`、`ja-zh_cn.txt.zip`，放到 `data/raw/opus_en_zh/`、`data/raw/opus_ja_zh/`。

### 2. 预训练

```bash
scripts/run_train.sh pretrain configs/pretrain_small.yaml   # 31M，约 30 分钟，验证流程
scripts/run_train.sh pretrain configs/pretrain.yaml         # 113M，约 16.7 万 token/s，约 9 小时
```

中断后原样重跑会从最近的存档继续。

### 3. SFT 阶段 1：通用对话

```bash
scripts/run_train.sh sft configs/sft_chat.yaml
uv run python -m demo.cli --model ckpt/sft-chat/model.pt --style none
```

### 4. 造风格数据（qwen-flash 批量接口）

```bash
cp .env.example .env                       # 填 DASHSCOPE_API_KEY 和 DASHSCOPE_BASE_URL
scripts/run_synth.sh submit classical      # 提交
scripts/run_synth.sh collect classical     # 批量任务最长 24 小时，完成后再收
scripts/run_synth.sh filter classical      # 训练风格分类器 → 过滤 → 组装风格 SFT 数据
```

不想自己造：从数据集仓库下载 `synth/`、`filtered/` 或现成的 `sft/v3/`、`sft/v4/`，放进 `data/` 对应位置。

### 5. SFT 阶段 2：风格

默认配置是 v4 的数据配方。复现发布的 v3：

```bash
uv run python -m data_pipeline.style_filter --clf data/style_clf.pkl --inputs data/synth/classical_meme.jsonl \
  --out data/filtered/classical_meme_long.jsonl --max_src 1.0
uv run python -m data_pipeline.build_sft --mix configs/sft_mix_v3.yaml --stage style
scripts/run_train.sh sft configs/sft_style.yaml --set out_dir=ckpt/sft-style-v3 \
  train_file=data/sft_v3/style_train.jsonl val_file=data/sft_v3/style_val.jsonl
```

单卡约 10 分钟。

### 6. 评测

```bash
uv run python -m eval.metrics --models v3=ckpt/sft-style-v3/model.pt \
  --clf data/style_clf.pkl --styles classical --out runs/eval/v3
```

`--judge` 会再用 qwen-flash 打 1-5 分（产生费用）。

### 7. 导出与发布

```bash
source /etc/network_turbo                  # 上传必须连 huggingface.co，镜像只能下载
HF_ENDPOINT=https://huggingface.co uv run hf auth login     # 需要有写权限的 token

uv run python -m model.publish --repo hjy271828/translate-style-training --main ckpt/sft-style-v3/model.pt \
  --extra base=ckpt/pretrain-base/model.pt chat=ckpt/sft-chat/model.pt v4=ckpt/sft-style-v4/model.pt \
  --eval_dir runs/eval/classical_cmp --data_repo hjy271828/translate-style-training-data
uv run python -m data_pipeline.publish --repo hjy271828/translate-style-training-data --model_repo hjy271828/translate-style-training
```

两个命令都可以先加 `--dry_run` 在本地检查。`data_pipeline.publish --archive --private [--include_pretrain]` 上传包含全部中间数据的私有存档。只导出 transformers 格式：`uv run python -m model.export --model <.pt> --tokenizer data/tokenizer.json --out <目录>`。

可选：`configs/sft_style_qwen.yaml` 用同样的数据微调 Qwen3-0.6B 做对照；`data_pipeline.build_dpo` + `train.dpo` 做 DPO。

## 经验

- 教材腔改写对（古文译文 ← 白话）不适合现代句子：译文的腔来自古文原文的句式，模型在现代输入上只学会照抄（v2）。
- 改写还是对话必须写进提示里（任务 token），否则模型只能猜（v1）。
- qwen-flash 不会自己控制长度，不论原文多长都写 350 字左右的梗文；给每条写明字数上限后，又只剩套路、不写原文内容（v4）。
- 字符 n-gram 风格分类器会按题材打分：古代题材的白话也得高分。过滤改写对不能靠它，评测里的 `style_p` 参考价值也低，所以表里没放。
- 1.1 亿参数知识很少，事实类内容基本靠编。

## 结构

```
configs/        模型、训练、数据配比、数据源
data_pipeline/  下载、清洗、打包、造数据、过滤、组装 SFT/DPO 数据、发布数据集
tokenizer/      BPE 分词器、特殊 token、ChatML 编码
model/          模型、生成、推理引擎、HF 导出与发布
train/          预训练、SFT、DPO
eval/           风格分类器、测试集、评测
demo/           命令行与 Gradio
scripts/        服务器一键脚本
```

设计见 [docs/plan.md](docs/plan.md)。
