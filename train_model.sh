#!/usr/bin/env bash
set -euo pipefail

# 优化 CUDA 显存分配，减少显存碎片
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 设置 tqdm 进度条显示宽度
export TQDM_NCOLS=140

# 用法：bash train_model.sh [s2|base] [训练目录] [输出目录] [额外训练参数]
# 默认 s2，三段依次为 Flow → Direct → Blend。base 的第三段继续训练 Direct，供对照。
# 每段单独运行 train_model.py，余弦退火周期等于该段的轮数，数据轮次从 0 开始。
# 同段重跑优先从 last.pth 恢复，跨段只加载模型权重。续训请保持参数和路径不变。
#   DATASET=hsergb bash train_model.sh

#   chmod +x flow_speed.py
#   DATASET=hsergb CBM_CORR=row CBM_WORKERS=8 PYTHON="$PWD/flow_speed.py" bash train_model.sh
#   DATASET=bsergb CBM_CORR=row CBM_WORKERS=8 PYTHON="$PWD/flow_speed.py" bash train_model.sh
#   DATASET=gopro  CBM_CORR=row CBM_WORKERS=8 PYTHON="$PWD/flow_speed.py" bash train_model.sh

# 换初始化权重、换学习率计划或重新实验时，请用新的输出目录。

# ================================ 配置区 ================================
dataset="${DATASET:-bsergb}"   # bsergb | hsergb | gopro
exp=s2
case "${1:-}" in
    base|s2) exp="$1"; shift ;;
esac

case "$dataset" in
    bsergb)
        data_root="/mnt/d/Users/cxc/Desktop/LJH/dataset/bs_ergb/3_TRAINING"
        data_args=(--skips 1 3 --skip_bad_frames all)
        ;;
    hsergb)
        data_root="/mnt/d/Users/cxc/Desktop/LJH/dataset/HSERGB_CVPR_FULL"
        data_args=(--skips 5 7)
        ;;
    gopro)
        data_root="/mnt/d/Users/cxc/Desktop/LJH/dataset/GOPRO/train"
        data_args=(--skips 7 15)
        ;;
    *) echo "未知数据集 $dataset，请选择 bsergb、hsergb 或 gopro。" >&2; exit 2 ;;
esac
run_dir="train/${dataset}_3stage_independent"
if [[ "$exp" == base ]]; then run_dir="${run_dir}_base"; fi

shared_args=(--voxel_bins 16 --crop_size 256 --batch_size 1 --num_worker 8
             --seed 1234 --warp_mode legacy)
extra_args=()   # 三段通用的额外参数，例如 (--amp)
S2_NET=(--synth_head blend --occ_cues --flow_aux)

# 每段独立设置轮数和学习率。ETA_MIN 指定公共下限，也可单独覆盖某段的下限。
FLOW_EPOCHS="${FLOW_EPOCHS:-50}"
DIRECT_EPOCHS="${DIRECT_EPOCHS:-30}"
SYN_EPOCHS="${SYN_EPOCHS:-30}"
FLOW_LR="${FLOW_LR:-1e-4}"
DIRECT_LR="${DIRECT_LR:-1e-4}"
SYN_LR="${SYN_LR:-6e-5}"
ETA_MIN="${ETA_MIN:-1e-7}"
FLOW_ETA_MIN="${FLOW_ETA_MIN:-$ETA_MIN}"
DIRECT_ETA_MIN="${DIRECT_ETA_MIN:-$ETA_MIN}"
SYN_ETA_MIN="${SYN_ETA_MIN:-$ETA_MIN}"

# 提前切换：先停掉进程，再填已完成的轮数。24 对应当前输出目录下的 epoch23.pth。
# 这些选项只选择已保存的权重，不会自动训练到指定轮次。续训时保留之前的设置。
FLOW_STOP_EPOCH="${FLOW_STOP_EPOCH:-}"
DIRECT_STOP_EPOCH="${DIRECT_STOP_EPOCH:-}"
# 复用其他实验时可直接给出权重路径。相对路径以项目根目录为准。
FLOW_INIT="${FLOW_INIT:-}"            # 从已有权重开始新的 Flow 训练，重置优化器及学习率
FLOW_WEIGHTS="${FLOW_WEIGHTS:-}"      # 跳过 Flow，直接开始 Direct
DIRECT_WEIGHTS="${DIRECT_WEIGHTS:-}"  # 跳过前两段，直接开始第三段
python_bin="${PYTHON:-python}"

# ================================ 运行区 ================================
fail() { echo "错误：$*" >&2; exit 2; }
if [[ $# -gt 0 && "$1" != -* ]]; then data_root="$1"; shift; fi
if [[ $# -gt 0 && "$1" != -* ]]; then run_dir="$1"; shift; fi
extra_args+=("$@")
for arg in "${extra_args[@]}"; do
    case "${arg%%=*}" in
        --dataset|--data_root|--stage|--epoch|--lr|--eta_min|--lr_period_epochs|--epoch_offset|\
        --save_dir|--weights_path|--resume|--synth_head|--occ_cues|--flow_aux)
            fail "${arg%%=*} 由脚本管理，请通过配置区或环境变量设置。" ;;
    esac
done
for key in FLOW_EPOCHS DIRECT_EPOCHS SYN_EPOCHS; do
    [[ "${!key}" =~ ^[1-9][0-9]*$ ]] || fail "$key 必须为正整数。"
done
for key in FLOW_STOP_EPOCH DIRECT_STOP_EPOCH; do
    [[ -z "${!key}" || "${!key}" =~ ^[1-9][0-9]*$ ]] || fail "$key 必须为空或正整数。"
done
[[ -z "$FLOW_STOP_EPOCH" || -z "$FLOW_WEIGHTS" ]] || fail "FLOW_STOP_EPOCH 和 FLOW_WEIGHTS 只能选一个。"
[[ -z "$DIRECT_STOP_EPOCH" || -z "$DIRECT_WEIGHTS" ]] || fail "DIRECT_STOP_EPOCH 和 DIRECT_WEIGHTS 只能选一个。"
if [[ -n "$FLOW_INIT" && -n "$FLOW_WEIGHTS$FLOW_STOP_EPOCH$DIRECT_WEIGHTS$DIRECT_STOP_EPOCH" ]]; then
    fail "FLOW_INIT 会训练第一段，不能同时指定跳过第一段的选项。"
fi
[[ -d "$data_root" ]] || fail "训练目录不存在：$data_root"
data_root="$(realpath -e -- "$data_root")"
# 粗查目录结构，防止数据集和路径对不上（例如 dataset=gopro 却传了 BS-ERGB 的路径）
has_gopro_timeline() {   # 单个场景、train/ 目录或 GoPro 根目录三种层级都认，不深入 images/ 和 events/
    [[ -f "$data_root/timestamps_clean_8x_v2.txt" ]] \
        || compgen -G "$data_root/*/timestamps_clean_8x_v2.txt" > /dev/null \
        || compgen -G "$data_root/*/*/timestamps_clean_8x_v2.txt" > /dev/null
}
case "$dataset" in
    hsergb)
        if [[ ! -d "$data_root/close" || ! -d "$data_root/far" ]]; then
            echo "HS-ERGB 的训练目录应为同时包含 close/ 和 far/ 的根目录: $data_root" >&2
            exit 2
        fi
        ;;
    gopro)
        if ! has_gopro_timeline; then
            echo "没有在 $data_root 下找到 timestamps_clean_8x_v2.txt，这不像 GoPro 的训练目录" >&2
            exit 2
        fi
        ;;
    bsergb)
        if has_gopro_timeline; then
            echo "$data_root 下有 timestamps_clean_8x_v2.txt，这像是 GoPro 数据；dataset 却是 bsergb" >&2
            exit 2
        fi
        ;;
esac

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
[[ -f train_model.py ]] || fail "请将脚本放在 train_model.py 所在的项目根目录。"
flow_dir="$run_dir/flow"
direct_dir="$run_dir/direct"
synthesis_dir="$run_dir/synthesis"
mkdir -p -- "$run_dir"
exec 9>"$run_dir/.train.lock"
flock -n 9 || fail "已有进程使用输出目录：$run_dir"
for cfg in "$flow_dir/config.json" "$direct_dir/config.json"; do
    if [[ -f "$cfg" ]] && grep -Eq '"(lr_period_epochs|epoch_offset)"[[:space:]]*:[[:space:]]*[0-9]|"stage"[[:space:]]*:[[:space:]]*"two_stage"' "$cfg"; then
        fail "$run_dir 使用旧训练计划。请换新目录，用 FLOW_INIT、FLOW_WEIGHTS 或 DIRECT_WEIGHTS 复用权重。"
    fi
done

common=(--dataset "$dataset" --data_root "$data_root" "${data_args[@]}" "${shared_args[@]}" "${extra_args[@]}")
echo "== 实验 $exp | 数据集 $dataset | 输出 $run_dir"
echo "   数据目录 $data_root"
echo "   数据选项 ${data_args[*]} | 额外参数 ${extra_args[*]:-(none)}"

# 依次传入目录、初始化权重、阶段、轮数、初始学习率、最低学习率和网络选项。
# 不传跨阶段调度参数，train_model.py 自动用本段总步数作为 CosineAnnealingLR 的 T_max。
run_stage() {
    local dir="$1" init="$2" stage="$3" epochs="$4" lr="$5" eta="$6"
    shift 6
    local start=()
    if [[ -f "$dir/last.pth" ]]; then
        start=(--resume "$dir/last.pth")
    elif [[ -n "$init" ]]; then
        [[ -f "$init" ]] || fail "找不到初始化权重：$init"
        start=(--weights_path "$init")
    fi
    mkdir -p -- "$dir"
    echo "== ${dir##*/} | $epochs 轮 | lr $lr → $eta | $*" | tee -a "$dir/train.log"
    echo "   起点 ${start[*]:-从头训练}" | tee -a "$dir/train.log"
    "$python_bin" -u train_model.py "${common[@]}" --stage "$stage" --epoch "$epochs" \
        --lr "$lr" --eta_min "$eta" "$@" --save_dir "$dir" "${start[@]}" 2>&1 | tee -a "$dir/train.log"
}

if [[ -n "$DIRECT_STOP_EPOCH" ]]; then
    DIRECT_WEIGHTS="$direct_dir/epoch$((DIRECT_STOP_EPOCH - 1)).pth"
fi
if [[ -z "$DIRECT_WEIGHTS" ]]; then
    # 第一段：只训练 FlowNet。
    if [[ -n "$FLOW_STOP_EPOCH" ]]; then
        FLOW_WEIGHTS="$flow_dir/epoch$((FLOW_STOP_EPOCH - 1)).pth"
    fi
    if [[ -z "$FLOW_WEIGHTS" ]]; then
        run_stage "$flow_dir" "$FLOW_INIT" flow "$FLOW_EPOCHS" "$FLOW_LR" "$FLOW_ETA_MIN" --synth_head direct
        FLOW_WEIGHTS="$flow_dir/last.pth"
    else
        echo "== 跳过 Flow，使用 $FLOW_WEIGHTS"
    fi
    # 第二段：冻结 FlowNet，训练 Direct 合成网络。
    run_stage "$direct_dir" "$FLOW_WEIGHTS" synthesis "$DIRECT_EPOCHS" "$DIRECT_LR" "$DIRECT_ETA_MIN" --synth_head direct
    DIRECT_WEIGHTS="$direct_dir/last.pth"
else
    echo "== 跳过 Flow 和 Direct，使用 $DIRECT_WEIGHTS"
fi

# 第三段：保持 FlowNet 冻结，s2 切换到改进输出头，base 继续用 Direct。
net_args=(--synth_head direct)
if [[ "$exp" == s2 ]]; then net_args=("${S2_NET[@]}"); fi
run_stage "$synthesis_dir" "$DIRECT_WEIGHTS" synthesis "$SYN_EPOCHS" "$SYN_LR" "$SYN_ETA_MIN" "${net_args[@]}"
echo "训练已完成：$synthesis_dir/last.pth"
