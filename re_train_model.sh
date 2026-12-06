#!/usr/bin/env bash
set -euo pipefail

# 用法: bash re_train_model.sh [训练目录] [输出目录]
#   不带参数时使用配置区中所选数据集的 data_root 和 run_dir；带参数时覆盖它们。
#   换数据集：改配置区的 dataset，或临时用环境变量，例如 DATASET=gopro bash re_train_model.sh
# 流程：
#   第一段  原始模型（direct）：光流 FLOW_EPOCHS 轮 + 原始合成 DIRECT_EPOCHS 轮，
#           二者共用一条 TOTAL_EPOCHS 轮的余弦学习率，在第 STOP_EPOCH 轮保存后截断。
#   第二段  改进合成（S2_NET）：从第一段的 epoch<STOP_EPOCH>.pth 开始，SYN_EPOCHS 轮。
# 例:
#   bash re_train_model.sh
#   bash re_train_model.sh "/mnt/d/Users/cxc/Desktop/LJH/dataset/bs_ergb/3_TRAINING" train/bsergb_repro_skipall
#   DATASET=gopro bash re_train_model.sh
# 断点续训：中断后用同样的命令（同样的数据集和输出目录）再运行一次即可。
#   轮数、学习率、数据选项等必须和中断前一致，否则 train_model.py 会报错；改了设置请换一个输出目录。

# ================================ 配置区：在这里改 ================================
dataset="${DATASET:-bsergb}"          # bsergb | hsergb | gopro

# 每个数据集各自的路径、输出目录和数据选项（skip 按各自的评估协议设置）
case "$dataset" in
    bsergb)
        data_root="/mnt/d/Users/cxc/Desktop/LJH/dataset/bs_ergb/3_TRAINING"
        run_dir="train/bsergb_repro_skipall"   # train/bsergb_repro 是用 --skip_bad_frames none 跑的，不能续训成 all
        data_args=(--skips 1 3 --skip_bad_frames all)   # 评估协议 skip 1、3；坏帧只对 BS-ERGB 生效
        ;;
    hsergb)
        data_root="/mnt/d/Users/cxc/Desktop/LJH/dataset/HSERGB_CVPR_FULL"   # 含 close/ 和 far/ 的根目录
        run_dir="train/hsergb_repro"
        data_args=(--skips 5 7)                # 评估协议 skip 5、7
        ;;
    gopro)
        data_root="/mnt/d/Users/cxc/Desktop/LJH/dataset/GOPRO/train"
        run_dir="train/gopro_repro"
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

# 额外参数，两段都会传入。基线留空；方案 B 的代码里改成 (--anchor_weight 0.1)
extra_args=()

# 第一段：原始模型（301 / 101 / 33 沿用官方 CBMNet 在 BS-ERGB 上的设置；GoPro 每轮更长，可按需缩短）
TOTAL_EPOCHS="${TOTAL_EPOCHS:-301}"    # 余弦学习率的周期（轮）
FLOW_EPOCHS="${FLOW_EPOCHS:-101}"      # 只训光流的轮数
DIRECT_EPOCHS="${DIRECT_EPOCHS:-33}"   # 接着训练原始合成（direct）的轮数，之后截断
WARMUP_LR="${WARMUP_LR:-1e-4}"
ETA_MIN="1e-7"                         # 与 shared_args 里的 --eta_min 一致，只用于下面的学习率提示

# 第二段：改进合成（会写进 checkpoint，续训时必须一致）
S2_NET=(--synth_head blend --occ_cues --flow_aux)
SYN_EPOCHS="${SYN_EPOCHS:-30}"
SYN_LR="${SYN_LR:-6e-5}"               # 约等于第一段余弦曲线在截断处的学习率；改了轮数请按启动时的提示调整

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

stop_epoch=$((FLOW_EPOCHS + DIRECT_EPOCHS - 1))
if (( FLOW_EPOCHS < 1 || DIRECT_EPOCHS < 1 || stop_epoch >= TOTAL_EPOCHS )); then
    echo "需要 FLOW_EPOCHS ≥ 1、DIRECT_EPOCHS ≥ 1，且 FLOW_EPOCHS + DIRECT_EPOCHS < TOTAL_EPOCHS" >&2
    exit 2
fi
# 第一段截断处的学习率，第二段的 SYN_LR 最好与它接近
cutoff_lr="$(awk -v lr="$WARMUP_LR" -v m="$ETA_MIN" -v k="$((stop_epoch + 1))" -v n="$TOTAL_EPOCHS" \
    'BEGIN { pi = atan2(0, -1); printf "%.2e", m + 0.5 * (lr - m) * (1 + cos(pi * k / n)) }')"

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ ! -f train_model.py ]]; then
    echo "请把 re_train_model.sh 放到 Synthesis 根目录。" >&2
    exit 2
fi

mkdir -p -- "$run_dir"
exec 9>"$run_dir/.train.lock"
if ! flock -n 9; then
    echo "已有训练进程使用输出目录: $run_dir" >&2
    exit 1
fi

warmup_dir="$run_dir/direct"
synthesis_dir="$run_dir/synthesis"
warmup_checkpoint="$warmup_dir/epoch$stop_epoch.pth"
mkdir -p -- "$warmup_dir" "$synthesis_dir"

common=(--dataset "$dataset" --data_root "$data_root" "${data_args[@]}" "${shared_args[@]}" "${extra_args[@]}")

echo "== 数据集: $dataset | 输出目录: $run_dir"
echo "   数据: $data_root"
echo "   数据选项: ${data_args[*]}"
echo "   额外参数: ${extra_args[*]:-(none)}"
echo "   第一段截断处学习率约 $cutoff_lr；第二段 SYN_LR=$SYN_LR"

warmup_resume=()
if [[ -f "$warmup_dir/last.pth" ]]; then
    warmup_resume=(--resume "$warmup_dir/last.pth")
fi

echo "== 第一段 原始模型: 光流 $FLOW_EPOCHS 轮 + 合成 $DIRECT_EPOCHS 轮，余弦周期 $TOTAL_EPOCHS 轮 | lr $WARMUP_LR | $warmup_dir"
"$python_bin" -u - "$stop_epoch" "${common[@]}" \
    --stage two_stage --epoch "$TOTAL_EPOCHS" --flow_epochs "$FLOW_EPOCHS" --lr "$WARMUP_LR" \
    --synth_head direct --save_every "$((stop_epoch + 1))" \
    --save_dir "$warmup_dir" "${warmup_resume[@]}" \
    <<'PY' 2>&1 | tee -a "$warmup_dir/train.log"
import sys
from pathlib import Path

import train_model


class WarmupFinished(Exception):
    """The checkpoint at the warmup boundary has been saved."""


stop_epoch = int(sys.argv[1])
args = train_model.parser().parse_args(sys.argv[2:])
target = Path(args.save_dir) / f"epoch{stop_epoch}.pth"
atomic_save = train_model.atomic_save


def check_boundary(checkpoint):
    if checkpoint["epoch"] != stop_epoch or checkpoint["stage"] != "synthesis":
        raise ValueError(f"检查点必须来自第 {stop_epoch} 个 epoch 的合成阶段")
    saved_args = checkpoint["args"]
    ignored = {"resume", "save_dir", "device", "num_worker"}
    for key, value in vars(args).items():
        if key not in ignored and saved_args.get(key) != value:
            raise ValueError(f"检查点的 {key} 与当前训练配置不一致")


def save_then_stop(checkpoint, path):
    atomic_save(checkpoint, path)
    if Path(path) == target:
        raise WarmupFinished


def run_warmup():
    if target.is_file():
        check_boundary(train_model.read_checkpoint(target))
        return

    if args.resume:
        resume_state = train_model.read_checkpoint(args.resume)
        if resume_state["epoch"] >= stop_epoch:
            # 上次刚保存 last.pth 就中断时，补写同一份阶段衔接权重。
            check_boundary(resume_state)
            atomic_save(resume_state, target)
            return
        del resume_state

    # 先完成原有原子保存，再退出当前训练进程。args.epoch 保持 TOTAL_EPOCHS。
    train_model.atomic_save = save_then_stop
    try:
        train_model.train(args)
    except WarmupFinished:
        pass
    else:
        raise RuntimeError(f"第一段未保存预期检查点: {target}")


run_warmup()
print(f"第一段已完成: {target}", flush=True)
PY

if [[ -f "$synthesis_dir/last.pth" ]]; then
    synthesis_start=(--resume "$synthesis_dir/last.pth")
else
    synthesis_start=(--weights_path "$warmup_checkpoint")
fi

echo "== 第二段 改进合成: ${S2_NET[*]} | $SYN_EPOCHS 轮 | lr $SYN_LR | $synthesis_dir"
"$python_bin" -u train_model.py "${common[@]}" \
    --stage synthesis --epoch "$SYN_EPOCHS" --lr "$SYN_LR" \
    "${S2_NET[@]}" \
    --save_dir "$synthesis_dir" "${synthesis_start[@]}" \
    2>&1 | tee -a "$synthesis_dir/train.log"

echo "训练已完成: $synthesis_dir/last.pth"