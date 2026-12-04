#!/usr/bin/env bash
# 下载 -> 清洗 -> 训练分词器 -> 打包预训练数据 -> 通用对话 SFT 数据。
# 用法：scripts/run_data.sh [source ...]   不带参数时下载 configs/sources.yaml 中的全部数据源
set -euo pipefail
export PYTHONUNBUFFERED=1  # 输出经 tee 管道时也实时显示
cd "$(dirname "$0")/.."
PY="uv run python"

if [ $# -gt 0 ]; then $PY -m data_pipeline.download --only "$@"; else $PY -m data_pipeline.download --all; fi

for dir in data/text/*/; do
  cat=$(basename "$dir")
  mkdir -p "data/clean/$cat"
  extra=""
  # 字幕类语料近似重复多，额外做 MinHash
  if [ "$cat" = english ] || [ "$cat" = japanese ]; then extra="--minhash"; fi
  for f in "$dir"*.jsonl; do
    out="data/clean/$cat/$(basename "$f")"
    [ -f "$out" ] && continue
    $PY -m data_pipeline.clean --inputs "$f" --out "$out" $extra
  done
done

if [ ! -f data/tokenizer.json ]; then
  $PY -m tokenizer.train_tokenizer --inputs data/clean/*/*.jsonl --out data/tokenizer.json \
    --max_chars_per_file 20000000 --sample_rate 0.3
fi
$PY -m tokenizer.inspect_tokenizer --tokenizer data/tokenizer.json --sample "$(ls data/clean/general/*.jsonl | head -1)"

$PY -m data_pipeline.build_pretrain --mix configs/data_mix.yaml
$PY -m data_pipeline.build_sft --mix configs/sft_mix.yaml --stage chat
