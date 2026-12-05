#!/usr/bin/env bash
# 用千问 Batch 接口造风格数据（API key 填在 .env，见 .env.example）。
# 用法：
#   scripts/run_synth.sh submit  classical   # 提交 Batches
#   scripts/run_synth.sh collect classical   # 拉取结果，可重复执行直到全部完成
#   scripts/run_synth.sh filter  classical   # 训练风格分类器并过滤，然后组装风格 SFT 数据
set -euo pipefail
export PYTHONUNBUFFERED=1  # 输出经 tee 管道时也实时显示
cd "$(dirname "$0")/.."
PY="uv run python"
CMD=$1
STYLE=$2
S=data/synth
CHATQ=data/sft_raw/minimind_sft.jsonl

case $STYLE in
  classical) DECOLOR_IN="data/pairs/classical/niutrans.jsonl"; SCORE_IN="data/text/classical/swift_classical.jsonl" ;;
  english)   DECOLOR_IN="data/pairs/english/opus_en_zh.jsonl data/pairs/english/mnbvc_yyets.jsonl data/pairs/english/translation2019zh.jsonl"
             SCORE_IN="data/text/english/opus_en_zh.jsonl" ;;
  japanese)  DECOLOR_IN="data/pairs/japanese/opus_ja_zh.jsonl data/pairs/japanese/mnbvc_game.jsonl"
             SCORE_IN="data/text/japanese/opus_ja_zh.jsonl" ;;
  *) echo "unknown style $STYLE"; exit 1 ;;
esac

# 只保留实际下载了的数据源；打分语料缺失时退回到第一个平行语料的译文侧
existing() { for f in "$@"; do [ -f "$f" ] && echo -n "$f "; done; }
DECOLOR_IN=$(existing $DECOLOR_IN)
[ -z "$DECOLOR_IN" ] && { echo "$STYLE 没有可用的平行语料"; exit 1; }
if [ ! -f "$SCORE_IN" ]; then
  first=$(echo $DECOLOR_IN | cut -d' ' -f1)
  SCORE_IN=${first/pairs/text}
fi
echo "decolor 输入: $DECOLOR_IN"
echo "score 输入: $SCORE_IN"

# 各任务：名称 输入 字段 条数
jobs() {
  local n=0
  for f in $DECOLOR_IN; do
    n=$((n + 1))
    echo "decolor_$n $f tgt $((30000 / $(echo $DECOLOR_IN | wc -w)))"
  done
  echo "chat $CHATQ user 20000"
  # 梗文只用短句作输入：日常问题 + 从回答中切出的陈述句；每条带字数上限（见 synth_pairs.meme_limit）
  if [ "$STYLE" = classical ]; then
    echo "meme_q $CHATQ user 6000 --min_chars 6 --max_chars 40"
    echo "meme_s $CHATQ assistant 6000 --sentences --min_chars 8 --max_chars 40"
  fi
  # 打分数据：风格语料 + 平行语料译文侧 + 通用文本，供分类器学习正负例
  echo "score_1 $SCORE_IN text 1000"
  echo "score_2 $(echo $DECOLOR_IN | cut -d' ' -f1) tgt 1000"
  echo "score_3 $(ls data/clean/general/*.jsonl | head -1) text 500"
}

case $CMD in
  submit|collect)
    jobs | while read -r name input field limit extra; do
      task=${name%%_*}
      out=$S/${STYLE}_${name}.jsonl
      if [ "$CMD" = submit ]; then
        [ "$task" = score ] && extra="--truncate"
        $PY -m data_pipeline.synth_pairs submit --task "$task" --style "$STYLE" --input "$input" \
          --field "$field" --limit "$limit" --out "$out" $extra
      else
        $PY -m data_pipeline.synth_pairs collect --out "$out"
      fi
    done ;;
  filter)
    $PY -m eval.style_classifier train --scores $S/*_score_*.jsonl \
      --negatives "$(ls data/clean/general/*.jsonl | head -1)" --out data/style_clf.pkl
    mkdir -p data/filtered
    # 改写对两侧主题相同，分类器按题材打分、分不出两侧（实测差值中位数仅 0.04），
    # 所以不用分类器，只去掉白话侧与译文几乎一样的对
    $PY -m data_pipeline.style_filter --clf data/style_clf.pkl --inputs $S/${STYLE}_decolor_*.jsonl \
      --out data/filtered/${STYLE}_decolor.jsonl --max_sim 0.8
    $PY -m data_pipeline.style_filter --clf data/style_clf.pkl --inputs $S/${STYLE}_chat.jsonl \
      --out data/filtered/${STYLE}_chat.jsonl
    if [ "$STYLE" = classical ]; then
      # 梗文的输入是通用对话里的用户问题，本来就是白话；分类器受题材影响会给其中一半打高分，
      # 所以不检查输入侧（--max_src 1.0），只要求回复够浓
      $PY -m data_pipeline.style_filter --clf data/style_clf.pkl --inputs $S/classical_meme_*.jsonl \
        --out data/filtered/classical_meme.jsonl --max_src 1.0
    fi
    $PY -m data_pipeline.build_sft --mix configs/sft_mix.yaml --stage style ;;
  *) echo "unknown command $CMD"; exit 1 ;;
esac
