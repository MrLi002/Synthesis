#!/usr/bin/env bash
set -euo pipefail

# 用法: bash re_train_model.sh <BS-ERGB 训练目录> [输出目录]
# bash re_train_model.sh "/mnt/d/Users/cxc/Desktop/LJH/dataset/bs_ergb/3_TRAINING"
# 用相同参数重跑会从最近一次完整保存的 epoch 续训。
if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "用法: bash re_train_model.sh <BS-ERGB 训练目录> [输出目录]" >&2
    exit 2
fi

if [[ ! -d "$1" ]]; then
    echo "训练目录不存在: $1" >&2
    exit 2
fi
data_root="$(realpath -e -- "$1")"

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ ! -f train_model.py ]]; then
    echo "请把 re_train_model.sh 放到 Synthesis 根目录。" >&2
    exit 2
fi

run_dir="${2:-train/bsergb_repro}"
mkdir -p -- "$run_dir"
exec 9>"$run_dir/.train.lock"
if ! flock -n 9; then
    echo "已有训练进程使用输出目录: $run_dir" >&2
    exit 1
fi

warmup_dir="$run_dir/direct"
synthesis_dir="$run_dir/synthesis"
stop_epoch=133
warmup_checkpoint="$warmup_dir/epoch$stop_epoch.pth"
mkdir -p -- "$warmup_dir" "$synthesis_dir"

python_bin="${PYTHON:-python}"
common=(
    --dataset bsergb --data_root "$data_root"
    --skips 1 3 --skip_bad_frames none
    --voxel_bins 16 --crop_size 256 --batch_size 1 --num_worker 8
    --seed 1234 --warp_mode legacy --eta_min 1e-7
)

warmup_resume=()
if [[ -f "$warmup_dir/last.pth" ]]; then
    warmup_resume=(--resume "$warmup_dir/last.pth")
fi

echo "== 原始模型: 光流 101 轮 + 合成 33 轮，余弦周期 301 轮"
"$python_bin" -u - "$stop_epoch" "${common[@]}" \
    --stage two_stage --epoch 301 --flow_epochs 101 --lr 1e-4 \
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

    # 先完成原有原子保存，再退出当前训练进程。args.epoch 保持 301。
    train_model.atomic_save = save_then_stop
    try:
        train_model.train(args)
    except WarmupFinished:
        pass
    else:
        raise RuntimeError(f"第一段未保存预期检查点: {target}")


run_warmup()
print(f"光流 101 轮和原始合成 33 轮已完成: {target}", flush=True)
PY

if [[ -f "$synthesis_dir/last.pth" ]]; then
    synthesis_start=(--resume "$synthesis_dir/last.pth")
else
    synthesis_start=(--weights_path "$warmup_checkpoint")
fi

echo "== 改进合成: blend + occ_cues + flow_aux，30 轮"
"$python_bin" -u train_model.py "${common[@]}" \
    --stage synthesis --epoch 30 --lr 6e-5 \
    --synth_head blend --occ_cues --flow_aux \
    --save_dir "$synthesis_dir" "${synthesis_start[@]}" \
    2>&1 | tee -a "$synthesis_dir/train.log"

echo "训练已完成: $synthesis_dir/last.pth"
