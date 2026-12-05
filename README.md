# translate-style-training

从零训练的翻译腔小语言模型。一个模型，用风格 token 切换三种腔调：古文翻译腔、英文译制片腔、日系轻小说腔。支持白话改写和多轮对话。

设计见 [docs/plan.md](docs/plan.md)。

## 结构

```
configs/        模型、训练、数据配比、数据源
data_pipeline/  下载、清洗、打包、造数据、过滤、组装 SFT/DPO 数据
tokenizer/      BPE 分词器、特殊 token、ChatML 编码
model/          LLaMA 风格模型、生成、推理引擎、HF 导出
train/          预训练、SFT、DPO
eval/           风格分类器、测试集、评测
demo/           命令行与 Gradio
scripts/        服务器一键脚本
```

## 流程

在服务器上：

```bash
scripts/setup.sh

# 1. 数据：下载、清洗、训练分词器、打包预训练数据、通用对话 SFT 数据
scripts/run_data.sh

# 2. 预训练（先用 small 跑通，再上 base）
scripts/run_train.sh pretrain configs/pretrain_small.yaml
scripts/run_train.sh pretrain configs/pretrain.yaml

# 3. SFT 阶段 1：通用对话
scripts/run_train.sh sft configs/sft_chat.yaml

# 4. 造风格数据（千问 qwen-flash Batch 接口），过滤并组装 SFT 阶段 2 数据
cp .env.example .env   # 填写 DASHSCOPE_API_KEY
scripts/run_synth.sh submit classical
scripts/run_synth.sh collect classical   # 批处理完成后
scripts/run_synth.sh filter classical

# 5. SFT 阶段 2：风格
scripts/run_train.sh sft configs/sft_style.yaml

# 对照线：同样的数据微调 Qwen3-0.6B
scripts/run_train.sh sft configs/sft_style_qwen.yaml
```

评测与 demo：

```bash
uv run python -m eval.metrics --models base=ckpt/sft-style/model.pt qwen=ckpt/sft-style-qwen/hf \
    --clf data/style_clf.pkl --styles classical --out runs/eval/latest

uv run python -m demo.cli --model ckpt/sft-style/model.pt --style classical
uv run python -m demo.app --model ckpt/sft-style/model.pt
```

可选 DPO：

```bash
uv run python -m data_pipeline.build_dpo --model ckpt/sft-style/model.pt --clf data/style_clf.pkl \
    --input data/sft/style_train.jsonl --out data/dpo/pairs.jsonl
uv run python -m train.dpo --config configs/dpo.yaml
```

导出为 transformers 格式：

```bash
uv run python -m model.export --model ckpt/sft-style/model.pt --tokenizer data/tokenizer.json --out ckpt/hf/translate-style-training
```

## 模型

| | small | base |
|---|---|---|
| 参数 | 31M | 113M |
| 层 / hidden | 8 / 512 | 16 / 768 |
| heads / kv | 8 / 2 | 12 / 4 |
| 上下文 | 512 | 1024 |

LLaMA 结构（RMSNorm、RoPE、SwiGLU、GQA），词表 16k，参数命名与 `LlamaForCausalLM` 一致。

## 对话格式

```
<|im_start|>system
<|style:classical|><|im_end|>
<|im_start|>user
大家都觉得这个方案很好。<|im_end|>
<|im_start|>assistant
```

风格 token：`<|style:classical|>`、`<|style:english|>`、`<|style:japanese|>`；不加 system 即普通对话。
改写任务在风格 token 后再加任务 token `<|reserved_0|>`（如 `<|style:classical|><|reserved_0|>`），不加则是对话。

## 测试

```bash
uv run pytest
```
