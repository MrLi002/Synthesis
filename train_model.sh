#!/usr/bin/env bash
set -euo pipefail

# 用法: bash train_model.sh <实验名> [额外 train_model.py 参数]
#   实验名: base | s2，结果保存在 train/sep_<实验名>/{flow,synthesis,joint}
#     base 原始模型；s2 合成阶段改进（blend 输出头 + 遮挡提示 + FlowNet 中间量）
# 例:
#   bash train_model.sh base                                               # 基础，三个阶段一次跑完
#   bash train_model.sh s2                                                 # 改进，三个阶段一次跑完
#   FLOW_WEIGHTS=train/sep_s2_gopro/flow/last.pth JOINT_EPOCHS=0 bash train_model.sh s2                                                 # 用第一阶段最近一次完整保存的 flow/last.pth，就能跳过剩余的光流训练，直接进入第二阶段。
#   JOINT_EPOCHS=0 bash train_model.sh base                                # 不做联合微调
#   FLOW_WEIGHTS=train/sep_base/flow/last.pth bash train_model.sh s2       # 复用 base 的第一阶段
#   SYN_WEIGHTS=train/sep_s2/synthesis/last.pth bash train_model.sh s2     # 只做联合微调
# 断点续训：中断后用同样的命令再运行一次即可。
#   已有 last.pth 的阶段自动 --resume（已跑完的阶段由 train_model.py 判断后直接跳过），
#   没有 last.pth 的阶段从头开始。轮数、学习率等设置必须和中断前一致，否则 train_model.py 会报错。
#   要重训某个阶段（比如换了 FLOW_WEIGHTS），先删除该阶段的目录。

# ================================ 配置区：在这里改 ================================
dataset="bsergb"
data_root="/home/yuaobo/桌面/ljh/dataset/3_TRAINING"

# 合成阶段改进（会写进 checkpoint，同一个实验的三个阶段必须一致）
S2_NET=(--synth_head blend --occ_cues --flow_aux)

# 所有阶段共用的训练选项
shared_args=(--skip_bad_frames train --skips 1 3 --voxel_bins 16 --crop_size 256 --batch_size 1 --num_worker 8)

# 轮数和学习率；也可以在命令前用环境变量临时覆盖，例如 JOINT_EPOCHS=0 bash ...
FLOW_EPOCHS="${FLOW_EPOCHS:-100}"
SYN_EPOCHS="${SYN_EPOCHS:-40}"
JOINT_EPOCHS="${JOINT_EPOCHS:-20}"      # 0 = 不做联合微调
FLOW_LR="${FLOW_LR:-1e-4}"
SYN_LR="${SYN_LR:-1e-4}"
JOINT_LR="${JOINT_LR:-4e-5}"
# =================================================================================

FLOW_WEIGHTS="${FLOW_WEIGHTS:-}"   # 设置后跳过第一阶段
SYN_WEIGHTS="${SYN_WEIGHTS:-}"     # 设置后跳过第一、二阶段

if [ "$#" -lt 1 ]; then
  echo 'Usage: bash train_model.sh <base|s2> [extra train_model.py arguments]' >&2
  exit 1
fi
exp="$1"
shift
extra=("$@")

# 这些参数由脚本按阶段设置；放在额外参数里会覆盖每个阶段（argparse 取最后一次）
for arg in "${extra[@]}"; do
  case "$arg" in
    --stage|--stage=*|--epoch|--epoch=*|--lr|--lr=*|--save_dir|--save_dir=*|\
    --weights_path|--weights_path=*|--resume|--resume=*)
      echo "额外参数里不能有 ${arg%%=*}：它由脚本按阶段设置（续训直接重新运行同样的命令）" >&2
      exit 1 ;;
  esac
done

net_args=()
case "$exp" in
  base) ;;
  s2)   net_args=("${S2_NET[@]}") ;;
  *)    echo "Unknown experiment '$exp'; choose base or s2" >&2; exit 1 ;;
esac

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

save_dir="train/sep_${exp}_${dataset}"
flow_dir="$save_dir/flow"
syn_dir="$save_dir/synthesis"
joint_dir="$save_dir/joint"
common=(--dataset "$dataset" --data_root "$data_root" "${shared_args[@]}" "${net_args[@]}")

# 运行一个阶段：$1 目录，$2 初始化权重（第一阶段为空），其余为该阶段的 train_model.py 参数
# 目录里已有 last.pth 就续训（不会从头覆盖）；已跑完时 train_model.py 打印 already completed 后返回
run_stage() {
  local dir="$1" init="$2"
  shift 2
  local start=()
  if [ -e "$dir/last.pth" ]; then
    echo "   $dir/last.pth exists -> --resume"
    start=(--resume "$dir/last.pth")
  elif [ -n "$init" ]; then
    start=(--weights_path "$init")
  fi
  mkdir -p "$dir"
  python train_model.py "$@" "${start[@]}" --save_dir "$dir" "${extra[@]}" 2>&1 | tee -a "$dir/train.log"
}

echo "== Experiment $exp -> $save_dir"
echo "   network options: ${net_args[*]:-(original model)}"
echo "   extra arguments: ${extra[*]:-(none)}"

if [ -z "$SYN_WEIGHTS" ]; then
  # ---------- 第一阶段：只训 FlowNet ----------
  if [ -z "$FLOW_WEIGHTS" ]; then
    echo "== Stage 1: flow | $FLOW_EPOCHS epochs | lr $FLOW_LR -> 1e-7 | $flow_dir"
    run_stage "$flow_dir" "" "${common[@]}" --stage flow --epoch "$FLOW_EPOCHS" --lr "$FLOW_LR"
    FLOW_WEIGHTS="$flow_dir/last.pth"
  fi
  if [ ! -f "$FLOW_WEIGHTS" ]; then
    echo "Stage-1 checkpoint not found: $FLOW_WEIGHTS" >&2
    exit 1
  fi

  # ---------- 第二阶段：冻结 FlowNet，只训合成网络 ----------
  echo "== Stage 2: synthesis | $SYN_EPOCHS epochs | lr $SYN_LR -> 1e-7 | from $FLOW_WEIGHTS | $syn_dir"
  run_stage "$syn_dir" "$FLOW_WEIGHTS" "${common[@]}" --stage synthesis --epoch "$SYN_EPOCHS" --lr "$SYN_LR"
  SYN_WEIGHTS="$syn_dir/last.pth"
  final="$SYN_WEIGHTS"
elif [ "$JOINT_EPOCHS" -le 0 ]; then
  echo "SYN_WEIGHTS is set but JOINT_EPOCHS=0: nothing to do" >&2
  exit 1
fi

# ---------- 第三阶段（可选）：联合微调，所有参数一起训练 ----------
if [ "$JOINT_EPOCHS" -gt 0 ]; then
  if [ ! -f "$SYN_WEIGHTS" ]; then
    echo "Stage-2 checkpoint not found: $SYN_WEIGHTS" >&2
    exit 1
  fi
  echo "== Stage 3: joint | $JOINT_EPOCHS epochs | lr $JOINT_LR -> 1e-7 | from $SYN_WEIGHTS | $joint_dir"
  run_stage "$joint_dir" "$SYN_WEIGHTS" "${common[@]}" --stage joint --epoch "$JOINT_EPOCHS" --lr "$JOINT_LR"
  final="$joint_dir/last.pth"
fi
 
echo "Done. Final model: $final"