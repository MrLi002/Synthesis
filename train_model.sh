#!/usr/bin/env bash
set -euo pipefail

# 用法: bash train_model_seperate.sh <实验名> [额外 train_model.py 参数]
#   实验名: base | s1 | s2 | s1s2，结果保存在 train/sep_<实验名>/{flow,synthesis,joint}
# 例:
#   bash train_model_seperate.sh s1s2                                        # 三个阶段一次跑完
#   JOINT_EPOCHS=0 bash train_model_seperate.sh base                         # 不做联合微调
#   FLOW_WEIGHTS=train/sep_s1/flow/last.pth bash train_model_seperate.sh s1s2   # 复用 s1 的第一阶段
#   SYN_WEIGHTS=train/sep_s1s2/synthesis/last.pth bash train_model_seperate.sh s1s2  # 只做联合微调

# ================================ 配置区：在这里改 ================================
dataset="bsergb"
data_root="/home/yuaobo/桌面/ljh/dataset/3_TRAINING"

# 网络结构选项（会写进 checkpoint，同一个实验的三个阶段必须一致）
S1_NET=(--flow_rescale consistent --flow_head linear --full_res_refine)   # 第一阶段改进
S2_NET=(--synth_head blend --occ_cues --flow_aux)                          # 合成阶段改进

# 只在第一阶段使用的训练选项（锚点损失不带进合成和联合微调）
S1_FLOW=(--anchor_weight 0.1)

# 所有阶段共用的训练选项
shared_args=(--skip_bad_frames train --skips 1 3 --voxel_bins 16 --crop_size 256 --batch_size 1 --num_worker 8)

# 轮数和学习率；也可以在命令前用环境变量临时覆盖，例如 JOINT_EPOCHS=0 bash ...
FLOW_EPOCHS="${FLOW_EPOCHS:-30}"
SYN_EPOCHS="${SYN_EPOCHS:-30}"
JOINT_EPOCHS="${JOINT_EPOCHS:-10}"      # 0 = 不做联合微调
FLOW_LR="${FLOW_LR:-1e-4}"
SYN_LR="${SYN_LR:-1e-4}"
JOINT_LR="${JOINT_LR:-1e-5}"
# =================================================================================

FLOW_WEIGHTS="${FLOW_WEIGHTS:-}"   # 设置后跳过第一阶段
SYN_WEIGHTS="${SYN_WEIGHTS:-}"     # 设置后跳过第一、二阶段

if [ "$#" -lt 1 ]; then
  echo 'Usage: bash train_model_seperate.sh <base|s1|s2|s1s2> [extra train_model.py arguments]' >&2
  exit 1
fi
exp="$1"
shift

net_args=()
flow_args=()
case "$exp" in
  base) ;;
  s1)   net_args=("${S1_NET[@]}");                 flow_args=("${S1_FLOW[@]}") ;;
  s2)   net_args=("${S2_NET[@]}") ;;
  s1s2) net_args=("${S1_NET[@]}" "${S2_NET[@]}");  flow_args=("${S1_FLOW[@]}") ;;
  *)    echo "Unknown experiment '$exp'; choose base, s1, s2 or s1s2" >&2; exit 1 ;;
esac

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

# s1/s1s2 需要第一阶段改进的参数；当前代码没有实现时立即退出，避免第一阶段才报 unrecognized arguments
case "$exp" in
  s1|s1s2)
    help_text="$(python train_model.py --help)"
    for opt in --flow_rescale --flow_head --full_res_refine --anchor_weight; do
      if ! grep -q -- "$opt" <<< "$help_text"; then
        echo "train_model.py 不支持 $opt：这份代码没有第一阶段改进，只能运行 base 或 s2" >&2
        exit 1
      fi
    done ;;
esac

save_dir="train/sep_$exp"
flow_dir="$save_dir/flow"
syn_dir="$save_dir/synthesis"
joint_dir="$save_dir/joint"
common=(--dataset "$dataset" --data_root "$data_root" "${shared_args[@]}" "${net_args[@]}")

# 防止误把已有结果从头覆盖；中断的阶段请用 train_model.py --resume 续训
new_stage_dir() {
  if [ -e "$1/last.pth" ]; then
    echo "$1/last.pth already exists: use FLOW_WEIGHTS/SYN_WEIGHTS to skip finished stages, or --resume" >&2
    exit 1
  fi
  mkdir -p "$1"
}

echo "== Experiment $exp -> $save_dir"
echo "   network options: ${net_args[*]:-(original model)}"
echo "   stage-1 only:    ${flow_args[*]:-(none)}"
echo "   extra arguments: ${*:-(none)}"

if [ -z "$SYN_WEIGHTS" ]; then
  # ---------- 第一阶段：只训 FlowNet ----------
  if [ -z "$FLOW_WEIGHTS" ]; then
    new_stage_dir "$flow_dir"
    echo "== Stage 1: flow | $FLOW_EPOCHS epochs | lr $FLOW_LR -> 1e-7 | $flow_dir"
    python train_model.py "${common[@]}" "${flow_args[@]}" \
      --stage flow --epoch "$FLOW_EPOCHS" --lr "$FLOW_LR" \
      --save_dir "$flow_dir" "$@" 2>&1 | tee -a "$flow_dir/train.log"
    FLOW_WEIGHTS="$flow_dir/last.pth"
  fi
  if [ ! -f "$FLOW_WEIGHTS" ]; then
    echo "Stage-1 checkpoint not found: $FLOW_WEIGHTS" >&2
    exit 1
  fi

  # ---------- 第二阶段：冻结 FlowNet，只训合成网络 ----------
  new_stage_dir "$syn_dir"
  echo "== Stage 2: synthesis | $SYN_EPOCHS epochs | lr $SYN_LR -> 1e-7 | from $FLOW_WEIGHTS | $syn_dir"
  python train_model.py "${common[@]}" \
    --stage synthesis --epoch "$SYN_EPOCHS" --lr "$SYN_LR" \
    --weights_path "$FLOW_WEIGHTS" \
    --save_dir "$syn_dir" "$@" 2>&1 | tee -a "$syn_dir/train.log"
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
  new_stage_dir "$joint_dir"
  echo "== Stage 3: joint | $JOINT_EPOCHS epochs | lr $JOINT_LR -> 1e-7 | from $SYN_WEIGHTS | $joint_dir"
  python train_model.py "${common[@]}" \
    --stage joint --epoch "$JOINT_EPOCHS" --lr "$JOINT_LR" \
    --weights_path "$SYN_WEIGHTS" \
    --save_dir "$joint_dir" "$@" 2>&1 | tee -a "$joint_dir/train.log"
  final="$joint_dir/last.pth"
fi

echo "Done. Final model: $final"