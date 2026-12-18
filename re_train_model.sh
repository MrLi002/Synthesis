#!/usr/bin/env bash
set -euo pipefail

# 用法: bash re_train_model.sh [训练目录] [输出目录]
#   不带参数时使用配置区中所选数据集的 data_root 和 run_dir；带参数时覆盖它们。
#   换数据集：改配置区的 dataset，或临时用环境变量，例如 DATASET=gopro bash re_train_model.sh
# 三段训练，每段单独保存在 <输出目录>/flow、direct、synthesis：
#   第一段  光流：FLOW_EPOCHS 轮。
#   第二段  原始合成头（direct）：DIRECT_EPOCHS 轮，从第一段的权重开始。
#   第三段  改进合成头（S2_NET）：SYN_EPOCHS 轮，从第二段的权重开始，学习率 SYN_LR → ETA_MIN。
#   前两段共用一条 TOTAL_EPOCHS 轮的余弦学习率：第一段走前 FLOW_EPOCHS 轮，第二段接着走 DIRECT_EPOCHS 轮，
#   学习率和数据随机性都与原来的两段式脚本逐步一致。
# 断点续训：中断后用同样的命令（同样的数据集和输出目录）再运行一次即可；已完成的段会自动跳过。
#   轮数、学习率、数据选项等必须和中断前一致，否则 train_model.py 会报错；改了设置请换一个输出目录。

# ================================ 配置区：在这里改 ================================
dataset="${DATASET:-bsergb}"          # bsergb | hsergb | gopro

# 每个数据集各自的路径、输出目录和数据选项（skip 按各自的评估协议设置）
case "$dataset" in
    bsergb)
        data_root="/mnt/d/Users/cxc/Desktop/LJH/dataset/bs_ergb/3_TRAINING"
        run_dir="train/bsergb_3stage"
        data_args=(--skips 1 3 --skip_bad_frames all)   # 评估协议 skip 1、3；坏帧只对 BS-ERGB 生效
        ;;
    hsergb)
        data_root="/mnt/d/Users/cxc/Desktop/LJH/dataset/HSERGB_CVPR_FULL"   # 含 close/ 和 far/ 的根目录
        run_dir="train/hsergb_3stage"
        data_args=(--skips 5 7)                # 评估协议 skip 5、7
        ;;
    gopro)
        data_root="/mnt/d/Users/cxc/Desktop/LJH/dataset/GOPRO/train"
        run_dir="train/gopro_3stage"
        data_args=(--skips 7 15)               # 评估协议 skip 7、15；代码默认是 7 15 23 31
        ;;
    *)
        echo "未知数据集 '$dataset'，请选择 bsergb、hsergb 或 gopro" >&2
        exit 2
        ;;
esac

# 所有数据集共用的训练选项
shared_args=(--voxel_bins 16 --crop_size 256 --batch_size 1 --num_worker 8
             --seed 1234 --warp_mode legacy --eta_min 1e-7)

# 额外参数，三段都会传入。基线留空；方案 B 的代码里改成 (--anchor_weight 0.1)
extra_args=()

# 第一、二段共用的余弦学习率（301 / 101 / 33 沿用官方 CBMNet 在 BS-ERGB 上的设置）
TOTAL_EPOCHS="${TOTAL_EPOCHS:-301}"    # 余弦曲线总长（轮）
FLOW_EPOCHS="${FLOW_EPOCHS:-101}"      # 第一段：光流
DIRECT_EPOCHS="${DIRECT_EPOCHS:-33}"   # 第二段：原始合成头
WARMUP_LR="${WARMUP_LR:-1e-4}"         # 余弦曲线起点
ETA_MIN="1e-7"                         # 与 shared_args 里的 --eta_min 一致

# 提前结束光流：填第一段已跑完的轮数（例如 50），第一段不再继续，第二段从 flow/epoch49.pth 开始
#   （checkpoint 编号从 0 开始，第 50 轮结束时保存的是 epoch49.pth）。留空则第一段跑满 FLOW_EPOCHS 轮。
#   第二段的学习率和数据随机性不受影响，仍是 7.47e-5 → 5.86e-5。第二段开始后不要再改这一项。
FLOW_STOP_EPOCH="${FLOW_STOP_EPOCH:-}"

# 提前结束原始头：填第二段已跑完的轮数（例如 20），第二段不再继续，第三段从 direct/epoch19.pth 开始。
#   留空则第二段跑满 DIRECT_EPOCHS 轮。第三段的学习率不受影响，仍是 6.00e-5 → 1.00e-7。第三段开始后不要再改这一项。
#   修改配置前先按 Ctrl+C 停掉正在运行的脚本，不要在脚本运行时改这个文件。
DIRECT_STOP_EPOCH="${DIRECT_STOP_EPOCH:-}"

# 第三段：改进合成头（会写进 checkpoint，续训时必须一致）
S2_NET=(--synth_head blend --occ_cues --flow_aux)
SYN_EPOCHS="${SYN_EPOCHS:-30}"
SYN_LR="${SYN_LR:-6e-5}"               # 约等于第二段结束时的学习率

python_bin="${PYTHON:-python}"
# =================================================================================

# ================================ 运行区：一般不用改 ================================
if [[ $# -gt 2 ]]; then
    echo "用法: bash re_train_model.sh [训练目录] [输出目录]" >&2
    exit 2
fi
data_root="${1:-$data_root}"
run_dir="${2:-$run_dir}"

if [[ ! -d "$data_root" ]]; then
    echo "训练目录不存在: $data_root" >&2
    exit 2
fi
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

if (( FLOW_EPOCHS < 1 || DIRECT_EPOCHS < 1 || SYN_EPOCHS < 1 || FLOW_EPOCHS + DIRECT_EPOCHS > TOTAL_EPOCHS )); then
    echo "需要各段轮数 ≥ 1，且 FLOW_EPOCHS + DIRECT_EPOCHS ≤ TOTAL_EPOCHS" >&2
    exit 2
fi
if [[ -n "$FLOW_STOP_EPOCH" ]] && ! { [[ "$FLOW_STOP_EPOCH" =~ ^[1-9][0-9]*$ ]] && (( FLOW_STOP_EPOCH <= FLOW_EPOCHS )); }; then
    echo "FLOW_STOP_EPOCH 应为 1 到 $FLOW_EPOCHS 之间的整数，或留空" >&2
    exit 2
fi
if [[ -n "$DIRECT_STOP_EPOCH" ]] && ! { [[ "$DIRECT_STOP_EPOCH" =~ ^[1-9][0-9]*$ ]] && (( DIRECT_STOP_EPOCH <= DIRECT_EPOCHS )); }; then
    echo "DIRECT_STOP_EPOCH 应为 1 到 $DIRECT_EPOCHS 之间的整数，或留空" >&2
    exit 2
fi
cosine_lr() {   # 余弦曲线在第 $1 轮处的学习率
    awk -v lr="$WARMUP_LR" -v m="$ETA_MIN" -v k="$1" -v n="$TOTAL_EPOCHS" \
        'BEGIN { pi = atan2(0, -1); printf "%.2e", m + 0.5 * (lr - m) * (1 + cos(pi * k / n)) }'
}
flow_end_lr="$(cosine_lr "$FLOW_EPOCHS")"
direct_end_lr="$(cosine_lr "$((FLOW_EPOCHS + DIRECT_EPOCHS))")"

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ ! -f train_model.py ]]; then
    echo "请把 re_train_model.sh 放到 Synthesis 根目录。" >&2
    exit 2
fi
if ! grep -q -- "--epoch_offset" train_model.py; then
    echo "train_model.py 还没有 --lr_period_epochs / --epoch_offset，请先更新 train_model.py。" >&2
    exit 2
fi

flow_dir="$run_dir/flow"
direct_dir="$run_dir/direct"
synthesis_dir="$run_dir/synthesis"
if [[ -f "$direct_dir/config.json" ]] && grep -q '"stage": "two_stage"' "$direct_dir/config.json"; then
    echo "$run_dir 是旧的两段式脚本训练的，不能接着用三段式训练；请换一个新的输出目录。" >&2
    exit 2
fi

mkdir -p -- "$run_dir"
exec 9>"$run_dir/.train.lock"
if ! flock -n 9; then
    echo "已有训练进程使用输出目录: $run_dir" >&2
    exit 1
fi

common=(--dataset "$dataset" --data_root "$data_root" "${data_args[@]}" "${shared_args[@]}" "${extra_args[@]}")

echo "== 数据集: $dataset | 输出目录: $run_dir"
echo "   数据: $data_root"
echo "   数据选项: ${data_args[*]}"
echo "   额外参数: ${extra_args[*]:-(none)}"

# 运行一段：$1 目录，$2 初始化权重（第一段为空），其余为该段的 train_model.py 参数。
# 目录里已有 last.pth 就续训；已跑完时 train_model.py 打印 already completed 后返回。
run_stage() {
    local dir="$1" init="$2"
    shift 2
    local start=()
    if [[ -f "$dir/last.pth" ]]; then
        start=(--resume "$dir/last.pth")
    elif [[ -n "$init" ]]; then
        if [[ ! -f "$init" ]]; then
            echo "找不到上一段的权重: $init" >&2
            exit 1
        fi
        start=(--weights_path "$init")
    fi
    mkdir -p -- "$dir"
    echo "   起点: ${start[*]:-从头训练}" | tee -a "$dir/train.log"
    "$python_bin" -u train_model.py "${common[@]}" "$@" --save_dir "$dir" "${start[@]}" \
        2>&1 | tee -a "$dir/train.log"
}

if [[ -n "$FLOW_STOP_EPOCH" ]]; then
    flow_init="$flow_dir/epoch$((FLOW_STOP_EPOCH - 1)).pth"
    echo "== 第一段 光流: 在第 $FLOW_STOP_EPOCH 轮提前结束，第二段从 $flow_init 开始"
else
    flow_init="$flow_dir/last.pth"
    echo "== 第一段 光流: $FLOW_EPOCHS 轮 | lr $WARMUP_LR → $flow_end_lr | $flow_dir"
    run_stage "$flow_dir" "" \
        --stage flow --epoch "$FLOW_EPOCHS" --lr "$WARMUP_LR" --lr_period_epochs "$TOTAL_EPOCHS"
fi

if [[ -n "$DIRECT_STOP_EPOCH" ]]; then
    direct_init="$direct_dir/epoch$((DIRECT_STOP_EPOCH - 1)).pth"
    echo "== 第二段 原始合成头: 在第 $DIRECT_STOP_EPOCH 轮提前结束，第三段从 $direct_init 开始"
else
    direct_init="$direct_dir/last.pth"
    echo "== 第二段 原始合成头: $DIRECT_EPOCHS 轮 | lr $flow_end_lr → $direct_end_lr | $direct_dir"
    run_stage "$direct_dir" "$flow_init" \
        --stage synthesis --synth_head direct --epoch "$DIRECT_EPOCHS" --lr "$WARMUP_LR" \
        --lr_period_epochs "$TOTAL_EPOCHS" --epoch_offset "$FLOW_EPOCHS"
fi

echo "== 第三段 改进合成头: ${S2_NET[*]} | $SYN_EPOCHS 轮 | lr $SYN_LR → $ETA_MIN | $synthesis_dir"
run_stage "$synthesis_dir" "$direct_init" \
    --stage synthesis --epoch "$SYN_EPOCHS" --lr "$SYN_LR" "${S2_NET[@]}"

echo "训练已完成: $synthesis_dir/last.pth"
