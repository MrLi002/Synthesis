#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "用法: bash eval_model.sh <checkpoint> <save_dir> [额外测试参数]"
  exit 1
fi

checkpoint="$1"
save_dir="$2"
shift 2

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

data_root="/home/yuaobo/桌面/ljh/dataset/1_TEST"
# data_root="/home/yuaobo/桌面/ljh/dataset/compare"

# 测试时的补边方式：复制边缘、不把补边区域标为无效（修复 blend 模型最后一行/列出错的问题）
# 所有模型都用同一设置；要复现旧的补黑方式，把这一行改成 pad_args=()
pad_args=(--pad_mode replicate --ignore_padding_validity)

python bsergb_eval.py \
  --dataset bsergb \
  --data_root "$data_root" \
  --checkpoint "$checkpoint" \
  --skips 1 3 \
  --num_worker 8 \
  --save_dir "$save_dir" \
  "${pad_args[@]}" \
  "$@"