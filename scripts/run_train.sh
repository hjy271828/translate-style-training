#!/usr/bin/env bash
# 训练，自动使用全部 GPU。
# 用法：scripts/run_train.sh pretrain|sft <config.yaml> [--set key=value ...]
#   scripts/run_train.sh pretrain configs/pretrain_small.yaml
#   scripts/run_train.sh sft configs/sft_chat.yaml
#   scripts/run_train.sh sft configs/sft_style.yaml --set epochs=2
set -euo pipefail
export PYTHONUNBUFFERED=1  # 输出经 tee 管道时也实时显示
cd "$(dirname "$0")/.."
STAGE=$1
CONFIG=$2
shift 2
NGPU=${NGPU:-$(nvidia-smi -L | wc -l)}
uv run torchrun --standalone --nproc_per_node="$NGPU" -m "train.$STAGE" --config "$CONFIG" "$@"
