#!/usr/bin/env bash
set -euo pipefail

# 减少 CUDA 显存碎片，降低高分辨率推理时发生 OOM 的风险
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 用法: bash eval_model.sh <checkpoint> [结果名] [额外测试参数]
#   默认保存到 eval/<数据集>/<YYYY-MM-DD HH-MM-SS>/skip=<skip>/。
#   显式指定结果名时可续跑该目录，BAD_FRAMES=all 会在结果名后加 _nobad。
#   bash eval_model.sh train/bsergb_repro_skipall/synthesis/epoch29.pth
#   bash eval_model.sh train/sep_s2/synthesis/last.pth
#   SAVE_PRED=0 bash eval_model.sh train/epoch29.pth
#   BAD_FRAMES=none bash eval_model.sh train/epoch29.pth
#   bash eval_model.sh train/epoch29.pth --data_root /path/1_TEST/basket_08
#   D:\Users\cxc\Desktop\LJH\code\CBMNet-Large-Simple-feature-synthesis-improvements\train\bsergb_repro_skipall\synthesis
# ================================ 配置区：在这里改 ================================
dataset="bsergb"  # bsergb | gopro | hsergb（需先注册 HS-ERGB 数据集）
data_root="/home/yuaobo/桌面/ljh/dataset/1_TEST"
# 所有模型统一的测试补边方式；要复现旧的补黑方式，改成 pad_args=()
pad_args=(--pad_mode replicate --ignore_padding_validity)
num_worker=8

SAVE_PRED="${SAVE_PRED:-0}"        # 1 = 保存预测图（用于逐帧对比和出图）；0 = 不保存
# =================================================================================

# 密集协议：skip eval_stride。步长等于 skip，让相邻窗口的目标帧首尾相接。
output_base="eval/$dataset"
default_bad_frames=none
case "$dataset" in
  bsergb)
    all_protocols=("1 1" "3 3")
    default_bad_frames=all
    ;;
  gopro)
    all_protocols=("7 7" "15 15")
    ;;
  hsergb)
    all_protocols=("5 5" "7 7")
    ;;
  *)
    echo "未知数据集 '$dataset'，请在配置区选择 bsergb、gopro 或 hsergb" >&2
    exit 1
    ;;
esac
BAD_FRAMES="${BAD_FRAMES:-$default_bad_frames}"

if [ "$#" -lt 1 ]; then
  echo '用法: bash eval_model.sh <checkpoint> [结果名] [额外测试参数]' >&2
  exit 1
fi
if [ ! -f "$1" ]; then
  echo "Checkpoint not found: $1" >&2
  exit 1
fi
case "$BAD_FRAMES" in
  none|all) ;;
  *) echo "BAD_FRAMES 只能是 none 或 all（train 在测试时不去任何帧）: $BAD_FRAMES" >&2; exit 1 ;;
esac
checkpoint="$(realpath -- "$1")"   # 先转成绝对路径，下面 cd 之后相对路径仍然有效
shift

explicit_name=0
if [ "$#" -gt 0 ] && [[ "$1" != -* ]]; then
  name="$1"
  explicit_name=1
  shift
  if [ "$BAD_FRAMES" = "all" ]; then
    name="${name}_nobad"
  fi
fi

# 这些参数由脚本按协议设置；放在额外参数里会覆盖每个协议（argparse 取最后一次）
for arg in "$@"; do
  case "$arg" in
    --dataset|--dataset=*|--checkpoint|--checkpoint=*|--skips|--skips=*|--eval_stride|--eval_stride=*|\
    --skip_bad_frames|--skip_bad_frames=*|--save_dir|--save_dir=*)
      echo "额外参数里不能有 ${arg%%=*}：它由脚本按协议设置（改 skip/步长请编辑 all_protocols，坏帧用 BAD_FRAMES）" >&2
      exit 1 ;;
  esac
done
pred_args=()
[ "$SAVE_PRED" = "1" ] && pred_args=(--save_pred)

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
echo "== Checkpoint $checkpoint"

# 当前代码不认识的网络选项（如第一阶段改进）会被测试入口忽略，导致静默地用错网络；这里直接拒绝
python - "$checkpoint" <<'PY'
import sys
from util.checkpoint import read_checkpoint
from util.common import NETWORK_DEFAULTS
ckpt = read_checkpoint(sys.argv[1])
stored = (ckpt.get('network_config') or {}) if isinstance(ckpt, dict) else {}
unknown = sorted(set(stored) - set(NETWORK_DEFAULTS))
if unknown:
    sys.exit(f'这个 checkpoint 需要当前代码没有的网络选项 {unknown}，请在包含这些改进的代码里测试')
if isinstance(ckpt, dict) and ckpt.get('stage') == 'flow':
    print('警告：这是只训练了光流阶段的 checkpoint，合成网络没有训练，测出的 PSNR 没有意义', file=sys.stderr)
PY

if [ "$explicit_name" = 1 ]; then
  out_root="$output_base/$name"
else
  timestamp="$(date '+%Y-%m-%d %H-%M-%S')"
  mkdir -p -- "$output_base"
  out_root="$output_base/$timestamp"
  index=2
  until mkdir -- "$out_root" 2>/dev/null; do
    if [[ ! -e "$out_root" && ! -L "$out_root" ]]; then
      echo "无法创建结果目录：$out_root" >&2
      exit 1
    fi
    out_root="$output_base/${timestamp}_$index"
    index=$((index + 1))
  done
fi
echo "   dataset: $dataset | results -> $out_root | bad frames: $BAD_FRAMES | save predictions: $SAVE_PRED"

# 显式指定结果名时，可沿用该目录中符合条件的完整结果。
complete() {   # $1 metrics.json, $2 eval_stride
  [ -f "$1" ] && python - "$1" "$checkpoint" "$BAD_FRAMES" "$2" "$dataset" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
ok = (m.get('partial') is False and m.get('checkpoint') == sys.argv[2]
      and m.get('skip_bad_frames') == sys.argv[3] and str(m.get('eval_stride')) == sys.argv[4]
      and m.get('dataset') == sys.argv[5])
sys.exit(0 if ok else 1)
PY
}

runs=()
for entry in "${all_protocols[@]}"; do
  read -r skip stride <<< "$entry"
  protocol="skip=$skip"
  runs+=("$protocol")
  run_dir="$out_root/$protocol"
  if [ "$explicit_name" = 1 ] && complete "$run_dir/metrics.json" "$stride"; then
    echo "== $run_dir already has complete results, skipped"
    continue
  fi
  mkdir -p "$run_dir"
  echo "== $protocol | skip $skip | eval_stride $stride -> $run_dir"
  python eval_model.py \
    --dataset "$dataset" \
    --data_root "$data_root" \
    --checkpoint "$checkpoint" \
    --skips "$skip" \
    --eval_stride "$stride" \
    --skip_bad_frames "$BAD_FRAMES" \
    --num_worker "$num_worker" \
    --save_dir "$run_dir" \
    "${pad_args[@]}" \
    "${pred_args[@]}" \
    "$@" 2>&1 | tee "$run_dir/eval.log"
done

# 汇总表
python - "$out_root" "${runs[@]}" <<'EOF'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
print(f"\n{root}")
print(f"{'protocol':<14}{'frames':>8}{'PSNR':>10}{'SSIM':>10}{'dropped':>9}")
for protocol in sys.argv[2:]:
    path = root / protocol / 'metrics.json'
    if not path.exists():
        print(f"{protocol:<14}{'missing':>8}")
        continue
    m = json.loads(path.read_text())
    note = '  (partial)' if m.get('partial') else ''
    print(f"{protocol:<14}{m['count']:>8}{m['psnr']:>10.4f}{m['ssim']:>10.6f}{m.get('dropped_frames', 0):>9}{note}")
EOF
