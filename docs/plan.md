# 实现计划

目标：从零训练一个中文小模型，用风格控制 token 切换三种翻译腔（古文 / 英文 / 日文），支持两类任务：

- **改写**：白话文 → 翻译腔文本
- **对话**：多轮对话，回复本身带翻译腔

顺序：先把古文翻译腔完整跑通（数据 → 预训练 → SFT → 评测 → demo），再按同一管线加英文、日文。

---

## 1. 总体路线

```
通用中文语料 + 翻译腔"原生"语料
        │  预训练（从零，~100M 参数）
        ▼
      Base 模型
        │  SFT 阶段 1：通用对话（获得基本对话能力）
        │  SFT 阶段 2：风格改写 + 风格对话（加 style token）
        ▼
   翻译腔模型 ──（可选）DPO：风格强度 / 内容保真偏好
```

关键判断：

1. **从零预训练是可行的**。参考 MiniMind（26M~100M 参数，单卡数小时可训出能对话的中文小模型）。100M 参数、5B token 量级，单张 A100/4090 一到两天以内。
2. **小模型的瓶颈是"会不会说话"，不是"会不会翻译腔"**。所以预训练语料以通用中文为主，翻译腔语料作为一部分混入，让模型在预训练阶段就"见过"这种文风。
3. **翻译腔的"原生"文本其实很多**：
   - 古文翻译腔 = 古译今平行语料的**现代文一侧**（NiuTrans/Classical-Modern 的白话译文就是教材腔）
   - 英文翻译腔 = 英中平行语料/字幕的**中文一侧**（translation2019zh、yyets、open_subtitles en-zh）
   - 日文翻译腔 = 日中字幕/游戏/轻小说的**中文一侧**
   
   缺的是对应的"自然白话"一侧。用大模型做**反向去腔**：把真实翻译腔文本改写成地道白话，得到 (白话 → 翻译腔) 对。目标端是真实翻译腔，避免学到大模型模仿出来的夸张腔调。
4. **大模型只用于造数据和评测，最终产品不依赖 prompt**。
5. 保留一条**微调对照线**：同样的 SFT 数据微调 Qwen3-0.6B，作为效果上限参考。从零模型做不好时也可以退到这条线。

---

## 2. 仓库结构

```
translate-style-training/
├── README.md
├── pyproject.toml            # uv 管理依赖
├── configs/
│   ├── model/                # small.yaml (~25M 调试用), base.yaml (~100M)
│   ├── pretrain.yaml
│   ├── sft_chat.yaml
│   └── sft_style.yaml
├── data_pipeline/
│   ├── download.py           # 只在服务器跑：按配置拉取数据集
│   ├── clean.py              # 清洗、去重（MinHash）、长度/语言过滤
│   ├── style_filter.py       # 风格打分过滤
│   ├── synth_pairs.py        # 调 LLM API 反向去腔，生成平行对
│   ├── build_pretrain.py     # 分词 → 打包成 uint16 .bin
│   └── build_sft.py          # 统一成 jsonl 对话格式
├── tokenizer/
│   └── train_tokenizer.py
├── model/
│   ├── config.py
│   └── modeling.py           # LLaMA 风格：RMSNorm, RoPE, SwiGLU, GQA
├── train/
│   ├── pretrain.py           # torchrun DDP, bf16, grad accumulation, 断点续训
│   ├── sft.py                # 只对 assistant 部分算 loss
│   └── dpo.py
├── eval/
│   ├── style_classifier.py   # 风格分类器训练与打分
│   ├── metrics.py            # 风格强度 / 内容保真 / 流畅度
│   └── testset/              # 手写固定测试集
├── scripts/                  # 服务器一键脚本：setup.sh, run_pretrain.sh ...
└── demo/
    ├── cli.py
    └── app.py                # Gradio
```

数据和 checkpoint 放在 `data/`、`ckpt/`，加入 `.gitignore`。本机只放小样本（每个数据集几百条）用于调试代码。

---

## 3. 数据

### 3.1 预训练语料（目标 ~5B token）

| 类别 | 来源（候选） | 占比 |
|---|---|---|
| 通用中文 | Wikipedia zh、CCI3-HQ、Fineweb-Edu-Chinese、SkyPile 子集 | ~75% |
| 古文/古译今 | NiuTrans/Classical-Modern、Erya、gujilab（古文与译文都放进去） | ~8% |
| 英译中文本 | translation2019zh 中文侧、yyets / shooter 字幕中文侧、open_subtitles en-zh | ~8% |
| 日译中文本 | open_subtitles ja-zh、MNBVC 游戏语料、轻小说译文 | ~5% |
| 通用对话 | 少量对话体文本 | ~4% |

字幕需要额外处理：合并相邻短句为段落，去掉时间轴、特效标签、人名标注。

### 3.2 SFT 阶段 1：通用对话（~50 万条）

MiniMind 整理的 SFT 数据、BelleGroup、firefly 等中文指令数据，清洗后截断到 1024 token。目的是让模型学会对话格式和基本问答。

### 3.3 SFT 阶段 2：风格数据

统一格式（jsonl）：

```json
{"style": "classical", "task": "rewrite", "messages": [
  {"role": "system", "content": "<|style:classical|>"},
  {"role": "user", "content": "<白话原文>"},
  {"role": "assistant", "content": "<翻译腔文本>"}]}
```

对话任务同样格式，system 里只放 style token，`task` 字段区分。

**古文翻译腔**（先做）

| 子类 | 来源 | 目标规模 |
|---|---|---|
| 风格对话 | swift/classical_chinese_translate（origin vs conversations 两个字段直接构成对照） | 6.6k |
| 教材腔改写 | Classical-Modern 现代文侧抽样 → LLM 去腔生成白话 → (白话, 原译文) | 30k |
| 梗文风格改写 | 按 preparation.md 里总结的 5 条套路，LLM 生成（"我听说…"、双重否定、排比反问、离谱对比、"悲夫"结尾） | 10k |
| 风格对话扩充 | 通用对话数据的问题 → LLM 用古文翻译腔回答 | 20k |

**英文翻译腔**：Benson114/Translational-Style-ChatLLM 的对话数据 + 字幕/translation2019zh 中文侧去腔造对 + 风格对话扩充。

**日文翻译腔**：ja-zh 字幕、游戏、轻小说中文侧去腔造对 + 风格对话扩充。

另外混入 ~10% 无 style token 的通用对话，防止遗忘。

### 3.4 风格过滤

不是所有译文都有明显的翻译腔（专业字幕组的译文往往很地道）。流程：

1. 先用 LLM 给 2k 条样本打 0–3 分风格强度
2. 用这批标注训练一个轻量分类器（中文 BERT 小模型或 fastText）
3. 用分类器给全量语料打分，SFT 数据只保留高分样本；预训练语料不过滤

这个分类器同时作为评测时的风格打分器。

### 3.5 造数据成本

单条去腔改写约 300 token 输入输出，10 万条约 3000 万 token，用便宜档模型的批处理接口成本可控。`synth_pairs.py` 支持并发、断点续跑、结果缓存。

---

## 4. Tokenizer

- 用 HF `tokenizers` 训练 byte-level BPE，词表 16k
- 训练样本：从预训练语料按类别比例抽 ~1GB
- 特殊 token：`<|im_start|>`、`<|im_end|>`、`<|pad|>`、`<|style:classical|>`、`<|style:english|>`、`<|style:japanese|>`，预留若干 `<|reserved_i|>`
- 检查：常见汉字、"呜呼"、"伙计"、"纳尼"等是否被合理切分；压缩率（字/token）

---

## 5. 模型

两档配置，先用小档把整条管线跑通：

| | small（调试） | base（正式） |
|---|---|---|
| 参数量 | ~26M | ~110M |
| 层数 | 8 | 16 |
| hidden | 512 | 768 |
| heads / kv heads | 8 / 2 | 12 / 4 |
| FFN | SwiGLU, 1408 | SwiGLU, 2048 |
| 上下文 | 512 | 1024 |
| 词表 | 16k，embedding 与 lm_head 共享 | 同左 |

实现：纯 PyTorch，`F.scaled_dot_product_attention`（走 FlashAttention），bf16，可选 `torch.compile`。保存为 HF 兼容格式，方便之后用 transformers 推理和对照。

---

## 6. 训练

### 6.1 预训练

- 数据：预先分词并打包成连续 uint16 `.bin`，memmap 随机取窗口
- 优化器：AdamW (β=0.9/0.95, wd=0.1)，lr 3e-4 → 3e-5 cosine，warmup 1%
- batch：~0.5M token/step
- 估算：110M 参数 × 5B token × 6 ≈ 3.3e18 FLOPs；单张 A100 约 40% MFU 下 ~8 小时，4090 约 15–20 小时
- 监控：train loss、各类别验证集 loss 分开记录（通用 / 古译今 / 字幕），每 N 步采样生成几条文本

### 6.2 SFT

- 阶段 1 通用对话：1–2 epoch，lr 5e-5
- 阶段 2 风格：2–3 epoch，lr 2e-5，混入 10% 通用对话
- 只对 assistant token 计算 loss；样本打包时做 attention 隔离或直接 padding

### 6.3 DPO（可选）

对同一输入采样多条回复，用风格分类器 + 内容保真分数（或 LLM 评判）构造 chosen/rejected，修正两个常见问题：腔调太弱、为了腔调丢了原意。

### 6.4 微调对照线

同样的阶段 2 数据，全参或 LoRA 微调 Qwen3-0.6B。用于判断从零模型的差距主要在数据还是模型容量。

---

## 7. 评测

固定测试集（手写 + 抽样，每种风格各 100 条改写 + 50 个对话开场），不参与训练。

| 指标 | 方法 |
|---|---|
| 风格强度 | 风格分类器打分；关键标记命中率（如"呜呼""岂不是""伙计""的说"） |
| 内容保真 | 白话原文与输出的句向量相似度（bge 等中文 embedding 模型） |
| 流畅度 | 用对照线大模型算输出困惑度 |
| 综合 | LLM 评判 1–5 分 + 自己人工看 |

每次训练结束跑 `eval/metrics.py` 输出一张对比表（small / base / Qwen 对照，各 checkpoint）。

---

## 8. 里程碑

| # | 内容 | 完成标志 | 运行位置 |
|---|---|---|---|
| M0 | 仓库骨架、uv 环境、服务器脚本 | 服务器 `scripts/setup.sh` 一键装好环境 | 本机写，服务器验证 |
| M1 | 模型 + 训练代码 | small 配置在本机用几 MB 数据过拟合成功 | 本机 |
| M2 | 数据下载、清洗、tokenizer | 预训练 `.bin` 产出，各类别 token 数统计 | 服务器 |
| M3 | small 全流程（预训练 → SFT → 古文改写） | 能输出像样的句子，管线无 bug | 服务器 |
| M4 | 古文数据造对 + 风格分类器 | 古文 SFT 数据 ~60k 条 | 本机/服务器均可（API 调用） |
| M5 | base 预训练 + 古文 SFT | 测试集上风格分、保真分达到可接受水平；Gradio demo | 服务器 |
| M6 | 英文翻译腔 | 同上 | 服务器 |
| M7 | 日文翻译腔，三风格合并训练 | 一个模型通过 style token 切换三种腔 | 服务器 |
| M8 | DPO、发布权重到 HF、README | — | — |

---

## 9. 风险与应对

- **从零模型对话能力差**：先保证 SFT 阶段 1 后能正常闲聊再进阶段 2；不行就加预训练 token 数或升到 ~200M，最后退到 Qwen 微调线。
- **改写时丢原意 / 胡编**：改写任务样本占比调高；DPO 加内容保真偏好。
- **腔调太弱**：风格过滤阈值调高；SFT 阶段 2 多跑一个 epoch；DPO。
- **字幕数据噪声大**：严格长度和重复过滤；风格分类器把关。
- **数据许可**：ZCTC 等申请制语料只在许可范围内使用；发布模型时列明数据来源。
