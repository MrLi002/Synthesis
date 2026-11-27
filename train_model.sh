#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo 'Usage: bash train_model.sh bsergb /path/to/BSERGB [additional train_model.py arguments]'
  exit 1
fi

dataset="$1"
data_root="$2"
shift 2

python train_model.py \
  --dataset "$dataset" \
  --data_root "$data_root" \
  --stage two_stage \
  --epoch 301 \
  --flow_epochs 101 \
  --lr 1e-4 \
  --voxel_bins 16 \
  --crop_size 256 \
  --batch_size 1 \
  --num_worker 8 \
  --save_dir "train/${dataset}_large" \
  "$@"

# bash train_model.sh bsergb "/home/yuaobo/桌面/ljh/dataset/3_TRAINING"