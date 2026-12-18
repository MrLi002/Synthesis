"""在 PyCharm 里运行或调试的三段式训练入口，流程和参数与 re_train_model.sh 完全相同。

两者传给 train_model 的参数一致，可以互相续训。
三段训练，每段单独保存在 <输出目录>/flow、direct、synthesis：
  第一段  光流 FLOW_EPOCHS 轮；第二段  原始合成头 DIRECT_EPOCHS 轮；第三段  改进合成头 SYN_EPOCHS 轮。
  前两段共用一条 TOTAL_EPOCHS 轮的余弦学习率，第三段另起一条 SYN_LR → ETA_MIN 的余弦曲线。
用法：
  PyCharm 里直接 Run / Debug 本文件（解释器选 WSL 里的 ljh-cbmnet 环境）。
  换数据集：改配置区的 DATASET，或在运行配置的环境变量里设 DATASET=hsergb。
  命令行也可以：python re_train_model.py [训练目录] [输出目录]
断点续训：中断后用同样的数据集和输出目录再运行一次即可；已完成的段会自动跳过。
"""
import fcntl
import math
import os
import sys
from pathlib import Path

# ================================ 配置区：在这里改 ================================
DATASET = os.environ.get('DATASET', 'bsergb')          # bsergb | hsergb | gopro

# 每个数据集各自的路径、输出目录和数据选项（skip 按各自的评估协议设置）
DATASETS = {
    'bsergb': dict(data_root='/mnt/d/Users/cxc/Desktop/LJH/dataset/bs_ergb/3_TRAINING',
                   run_dir='train/bsergb_3stage',
                   data_args=['--skips', '1', '3', '--skip_bad_frames', 'all']),
    'hsergb': dict(data_root='/mnt/d/Users/cxc/Desktop/LJH/dataset/HSERGB_CVPR_FULL',  # 含 close/ 和 far/ 的根目录
                   run_dir='train/hsergb_3stage',
                   data_args=['--skips', '5', '7']),
    'gopro': dict(data_root='/mnt/d/Users/cxc/Desktop/LJH/dataset/GOPRO/train',
                  run_dir='train/gopro_3stage',
                  data_args=['--skips', '7', '15']),
}

# 所有数据集共用的训练选项
SHARED_ARGS = ['--voxel_bins', '16', '--crop_size', '256', '--batch_size', '1', '--num_worker', '8',
               '--seed', '1234', '--warp_mode', 'legacy', '--eta_min', '1e-7']

# 额外参数，三段都会传入。基线留空；方案 B 的代码里改成 ['--anchor_weight', '0.1']
EXTRA_ARGS = []

# 第一、二段共用的余弦学习率
TOTAL_EPOCHS = int(os.environ.get('TOTAL_EPOCHS', 301))     # 余弦曲线总长（轮）
FLOW_EPOCHS = int(os.environ.get('FLOW_EPOCHS', 101))       # 第一段：光流
DIRECT_EPOCHS = int(os.environ.get('DIRECT_EPOCHS', 33))    # 第二段：原始合成头
WARMUP_LR = os.environ.get('WARMUP_LR', '1e-4')             # 余弦曲线起点
ETA_MIN = 1e-7                                              # 与 SHARED_ARGS 里的 --eta_min 一致

# 提前结束光流：填第一段已跑完的轮数（例如 50），第一段不再继续，第二段从 flow/epoch49.pth 开始
#   （checkpoint 编号从 0 开始，第 50 轮结束时保存的是 epoch49.pth）。None 则第一段跑满 FLOW_EPOCHS 轮。
#   第二段的学习率和数据随机性不受影响，仍是 7.47e-5 → 5.86e-5。第二段开始后不要再改这一项。
FLOW_STOP_EPOCH = int(os.environ['FLOW_STOP_EPOCH']) if os.environ.get('FLOW_STOP_EPOCH') else None

# 提前结束原始头：填第二段已跑完的轮数（例如 20），第二段不再继续，第三段从 direct/epoch19.pth 开始。
#   None 则第二段跑满 DIRECT_EPOCHS 轮。第三段的学习率不受影响，仍是 6.00e-5 → 1.00e-7。第三段开始后不要再改这一项。
DIRECT_STOP_EPOCH = int(os.environ['DIRECT_STOP_EPOCH']) if os.environ.get('DIRECT_STOP_EPOCH') else None

# 第三段：改进合成头（会写进 checkpoint，续训时必须一致）
S2_NET = ['--synth_head', 'blend', '--occ_cues', '--flow_aux']
SYN_EPOCHS = int(os.environ.get('SYN_EPOCHS', 30))
SYN_LR = os.environ.get('SYN_LR', '6e-5')                  # 约等于第二段结束时的学习率
# =================================================================================


class Tee:
    """同时写到屏幕和日志文件，相当于脚本里的 2>&1 | tee -a。"""

    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, text):
        self.stream.write(text)
        self.log.write(text)
        return len(text)

    def flush(self):
        self.stream.flush()
        self.log.flush()

    def isatty(self):
        return self.stream.isatty()


class LogTo:
    def __init__(self, path):
        self.path = path

    def __enter__(self):
        self.log = open(self.path, 'a', encoding='utf-8')
        self.saved = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = Tee(sys.__stdout__, self.log), Tee(sys.__stderr__, self.log)

    def __exit__(self, *exc):
        sys.stdout, sys.stderr = self.saved
        self.log.close()


def has_gopro_timeline(root):
    name = 'timestamps_clean_8x_v2.txt'
    return (root / name).is_file() or any(root.glob(f'*/{name}')) or any(root.glob(f'*/*/{name}'))


def check_layout(dataset, root):
    """粗查目录结构，防止数据集和路径对不上。"""
    if dataset == 'hsergb' and not ((root / 'close').is_dir() and (root / 'far').is_dir()):
        sys.exit(f'HS-ERGB 的训练目录应为同时包含 close/ 和 far/ 的根目录: {root}')
    if dataset == 'gopro' and not has_gopro_timeline(root):
        sys.exit(f'没有在 {root} 下找到 timestamps_clean_8x_v2.txt，这不像 GoPro 的训练目录')
    if dataset == 'bsergb' and has_gopro_timeline(root):
        sys.exit(f'{root} 下有 timestamps_clean_8x_v2.txt，这像是 GoPro 数据；dataset 却是 bsergb')


def cosine_lr(epoch):
    lr0 = float(WARMUP_LR)
    return ETA_MIN + 0.5 * (lr0 - ETA_MIN) * (1 + math.cos(math.pi * epoch / TOTAL_EPOCHS))


def run_stage(train_model, common, directory, init, stage_args):
    """运行一段：目录里已有 last.pth 就续训，否则从上一段的权重开始（第一段从头训练）。"""
    if Path(directory, 'last.pth').is_file():
        start = ['--resume', f'{directory}/last.pth']
    elif init:
        if not Path(init).is_file():
            sys.exit(f'找不到上一段的权重: {init}')
        start = ['--weights_path', init]
    else:
        start = []
    Path(directory).mkdir(parents=True, exist_ok=True)
    with LogTo(Path(directory) / 'train.log'):
        print(f'   起点: {" ".join(start) or "从头训练"}', flush=True)
        train_model.train(train_model.parser().parse_args([*common, *stage_args, '--save_dir', directory, *start]))
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()   # 三段在同一进程里跑，释放上一段留下的显存缓存


def main():
    if len(sys.argv) > 3:
        sys.exit('用法: python re_train_model.py [训练目录] [输出目录]')
    if DATASET not in DATASETS:
        sys.exit(f"未知数据集 '{DATASET}'，请选择 bsergb、hsergb 或 gopro")
    config = DATASETS[DATASET]
    data_root = Path(sys.argv[1] if len(sys.argv) > 1 else config['data_root'])
    run_dir = sys.argv[2] if len(sys.argv) > 2 else config['run_dir']
    if not data_root.is_dir():
        sys.exit(f'训练目录不存在: {data_root}')
    data_root = data_root.resolve(strict=True)
    check_layout(DATASET, data_root)
    if min(FLOW_EPOCHS, DIRECT_EPOCHS, SYN_EPOCHS) < 1 or FLOW_EPOCHS + DIRECT_EPOCHS > TOTAL_EPOCHS:
        sys.exit('需要各段轮数 ≥ 1，且 FLOW_EPOCHS + DIRECT_EPOCHS ≤ TOTAL_EPOCHS')
    if FLOW_STOP_EPOCH is not None and not 1 <= FLOW_STOP_EPOCH <= FLOW_EPOCHS:
        sys.exit(f'FLOW_STOP_EPOCH 应为 1 到 {FLOW_EPOCHS} 之间的整数，或设为 None')
    if DIRECT_STOP_EPOCH is not None and not 1 <= DIRECT_STOP_EPOCH <= DIRECT_EPOCHS:
        sys.exit(f'DIRECT_STOP_EPOCH 应为 1 到 {DIRECT_EPOCHS} 之间的整数，或设为 None')

    root = Path(__file__).resolve().parent
    os.chdir(root)
    if not (root / 'train_model.py').is_file():
        sys.exit('请把 re_train_model.py 放到 Synthesis 根目录。')
    if '--epoch_offset' not in (root / 'train_model.py').read_text(encoding='utf-8'):
        sys.exit('train_model.py 还没有 --lr_period_epochs / --epoch_offset，请先更新 train_model.py。')
    sys.path.insert(0, str(root))

    flow_dir, direct_dir, synthesis_dir = f'{run_dir}/flow', f'{run_dir}/direct', f'{run_dir}/synthesis'
    old_config = Path(direct_dir, 'config.json')
    if old_config.is_file() and '"stage": "two_stage"' in old_config.read_text(encoding='utf-8'):
        sys.exit(f'{run_dir} 是旧的两段式脚本训练的，不能接着用三段式训练；请换一个新的输出目录。')

    Path(run_dir).mkdir(parents=True, exist_ok=True)
    lock = open(Path(run_dir) / '.train.lock', 'w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)   # 和脚本里的 flock 是同一把锁
    except BlockingIOError:
        sys.exit(f'已有训练进程使用输出目录: {run_dir}')

    common = ['--dataset', DATASET, '--data_root', str(data_root), *config['data_args'], *SHARED_ARGS, *EXTRA_ARGS]
    print(f'== 数据集: {DATASET} | 输出目录: {run_dir}')
    print(f'   数据: {data_root}')
    print(f'   数据选项: {" ".join(config["data_args"])}')
    print(f'   额外参数: {" ".join(EXTRA_ARGS) or "(none)"}')

    import train_model   # 切到项目根目录后再导入

    flow_end, direct_end = cosine_lr(FLOW_EPOCHS), cosine_lr(FLOW_EPOCHS + DIRECT_EPOCHS)
    if FLOW_STOP_EPOCH is not None:
        flow_init = f'{flow_dir}/epoch{FLOW_STOP_EPOCH - 1}.pth'
        print(f'== 第一段 光流: 在第 {FLOW_STOP_EPOCH} 轮提前结束，第二段从 {flow_init} 开始', flush=True)
    else:
        flow_init = f'{flow_dir}/last.pth'
        print(f'== 第一段 光流: {FLOW_EPOCHS} 轮 | lr {float(WARMUP_LR):.2e} → {flow_end:.2e} | {flow_dir}', flush=True)
        run_stage(train_model, common, flow_dir, None,
                  ['--stage', 'flow', '--epoch', str(FLOW_EPOCHS), '--lr', WARMUP_LR,
                   '--lr_period_epochs', str(TOTAL_EPOCHS)])

    if DIRECT_STOP_EPOCH is not None:
        direct_init = f'{direct_dir}/epoch{DIRECT_STOP_EPOCH - 1}.pth'
        print(f'== 第二段 原始合成头: 在第 {DIRECT_STOP_EPOCH} 轮提前结束，第三段从 {direct_init} 开始', flush=True)
    else:
        direct_init = f'{direct_dir}/last.pth'
        print(f'== 第二段 原始合成头: {DIRECT_EPOCHS} 轮 | lr {flow_end:.2e} → {direct_end:.2e} | {direct_dir}', flush=True)
        run_stage(train_model, common, direct_dir, flow_init,
                  ['--stage', 'synthesis', '--synth_head', 'direct', '--epoch', str(DIRECT_EPOCHS), '--lr', WARMUP_LR,
                   '--lr_period_epochs', str(TOTAL_EPOCHS), '--epoch_offset', str(FLOW_EPOCHS)])

    print(f'== 第三段 改进合成头: {" ".join(S2_NET)} | {SYN_EPOCHS} 轮 | lr {SYN_LR} → {ETA_MIN:g} | {synthesis_dir}',
          flush=True)
    run_stage(train_model, common, synthesis_dir, direct_init,
              ['--stage', 'synthesis', '--epoch', str(SYN_EPOCHS), '--lr', SYN_LR, *S2_NET])
    print(f'训练已完成: {synthesis_dir}/last.pth')


if __name__ == '__main__':
    main()
