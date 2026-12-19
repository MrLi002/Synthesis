#!/usr/bin/env python
"""Synthesis 单卡 Flow 性能对照和可选启动器。放在项目根目录，在该目录运行。
python flow_speed.py                     # 只做短测，不保存训练进度
python flow_speed.py --workers 8 4 6 --steps 200
chmod +x flow_speed.py
CBM_WORKERS=8 CBM_CORR=row PYTHON="$PWD/flow_speed.py" bash train_model.sh
仅单独的 flow 阶段应用选择的实现。去掉环境变量即恢复原脚本。
"""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import tempfile
import time

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
import torch
from torch.nn import functional as F
import train_model as tm
from models.correlation import LocalCorrelation

original = LocalCorrelation.forward


def row_corr(self, first, second):
    """每次同时算同一个 dy 的全部 dx，保持 dy 优先、dx 次优先的顺序。"""
    if first.ndim != 4 or first.shape != second.shape:
        raise ValueError('Correlation expects equal NCHW tensors')
    b, c, h, w = first.shape
    r = self.radius
    d = 2*r+1
    # 在大特征图上回退，避免评测时误用。每个显式乘积最多约 128 MiB。
    if b*c*h*w*d*first.element_size() > 128*1024**2:
        return original(self, first, second)
    # [B,C,H+2r,2r+1,W] 是视图，不生成所有 81 个偏移的完整特征副本。
    views = F.pad(second, (r,r,r,r)).unfold(3,w,1)
    anchor = first.unsqueeze(3)
    corr = []
    for y in range(d):
        block = (anchor * views[:, :, y:y+h]).mean(dim=1)
        corr.append(block.transpose(1,2))
    return torch.cat(corr, dim=1)


def check(device):
    with torch.random.fork_rng(devices=[] if device.type=='cpu' else [torch.cuda.current_device()]):
        gen = torch.Generator(device=device).manual_seed(1234)
        for shape in ((2,32,13,19),(1,64,16,16),(1,96,9,9)):
            layer = LocalCorrelation(4)
            x,y = [torch.randn(shape, generator=gen, device=device, requires_grad=True) for _ in range(2)]
            ref = original(layer,x,y)
            new = row_corr(layer,x,y)
            g = torch.randn(ref.shape, generator=gen, device=device)
            for a,b in zip((ref,*torch.autograd.grad(ref,(x,y),g)),
                           (new,*torch.autograd.grad(new,(x,y),g))):
                torch.testing.assert_close(a,b,rtol=1e-4,atol=1e-5)
    print('局部相关前向和两个输入梯度检查通过', flush=True)


def configure(mode, workers):
    if mode not in ('orig','row') or workers < 0:
        raise ValueError('CBM_CORR 仅支持 orig 或 row，CBM_WORKERS 不能为负数')
    LocalCorrelation.forward = row_corr if mode=='row' else original


class EndTest(Exception):
    pass


def measure(cfg, mode, workers, warmup, steps, ckpt):
    configure(mode,workers)
    device = torch.device(cfg.device)
    sync = (lambda: torch.cuda.synchronize(device)) if device.type=='cuda' else (lambda:None)
    loader_type = tm.DataLoader
    progress = tm.tqdm
    state = dict(wait=0.0, n=0)
    class TimedLoader(loader_type):
        def __iter__(self):
            batches = super().__iter__()
            for _ in range(len(self)):
                before = time.perf_counter()
                batch = next(batches)
                elapsed = time.perf_counter()-before
                if state['n'] >= warmup:
                    state['wait'] += elapsed
                yield batch
    class Meter:
        def __init__(self, total, **kw):
            if total < warmup+steps:
                raise ValueError('总步数不够，请调小 --steps 或 --warmup')
        def set_postfix(self, **kw):
            state['loss']=kw.get('loss')
        def update(self, n=1):
            state['n'] += n
            if state['n']==warmup:
                sync()
                if device.type=='cuda':
                    torch.cuda.reset_peak_memory_stats(device)
                state['start']=time.perf_counter()
            if state['n']==warmup+steps:
                sync()
                state['duration']=time.perf_counter()-state['start']
                raise EndTest()
        def close(self):
            pass
    # 使用原版 train() 及原学习率、优化器和随机数状态。所有写入隔离至临时目录。
    opts=argparse.Namespace(**vars(cfg))
    opts.num_worker=workers
    opts.resume=str(ckpt)
    opts.weights_path=None
    opts.val_root=None
    with tempfile.TemporaryDirectory(prefix='cbm_speed_') as tmp:
        opts.save_dir=tmp
        tm.DataLoader,tm.tqdm=TimedLoader,Meter
        try:
            tm.train(opts)
        except EndTest:
            pass
        finally:
            tm.DataLoader,tm.tqdm=loader_type,progress
    if 'duration' not in state:
        raise RuntimeError('未运行足够步数，请检查 Flow 是否已完成或本地训练入口有无变化')
    dt=state['duration']
    peak=torch.cuda.max_memory_allocated(device)/1024**3 if device.type=='cuda' else 0
    print(f"{mode:4} workers={workers} | {steps/dt:.2f} it/s | {dt*1e3/steps:.1f} ms/步"
          f" | 取批等待约 {100*state['wait']/dt:.1f}% | 分配峰值 {peak:.2f} GiB"
          f" | 累计均值 loss={state.get('loss')}",flush=True)
    return (steps/dt,mode,workers)


def bench():
    import fcntl
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--flow-dir',type=Path,default=Path('train/hsergb_3stage_independent/flow'))
    p.add_argument('--workers',type=int,nargs='+',default=[8,4])
    p.add_argument('--warmup',type=int,default=20)
    p.add_argument('--steps',type=int,default=100)
    a=p.parse_args()
    if min(a.workers)<0 or min(a.warmup,a.steps)<1:
        p.error('workers 不能为负，warmup 和 steps 必须为正')
    path=a.flow_dir.resolve()
    ckpt=path/'last.pth'
    if not ckpt.is_file() or not (path/'config.json').is_file():
        p.error(f'请先完成至少一轮并检查 {path} 下的 last.pth 和 config.json')
    with open(path.parent/'.train.lock','a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            p.error('该训练目录正在运行。请等本轮保存后停止训练再测速。')
        cfg=argparse.Namespace(**json.loads((path/'config.json').read_text()))
        if cfg.stage!='flow' or cfg.dataset!='hsergb':
            p.error('请指定 HS-ERGB 的独立 flow 目录')
        check(torch.device(cfg.device))
        runs=[]
        # 交错次序，最后再跑一次默认方案，观察缓存及负载波动。
        for i,w in enumerate(a.workers):
            for mode in (('row','orig') if i%2 else ('orig','row')):
                gc.collect()
                if torch.cuda.is_available(): torch.cuda.empty_cache()
                runs.append(measure(cfg,mode,w,a.warmup,a.steps,ckpt))
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        runs.append(measure(cfg,'orig',a.workers[0],a.warmup,a.steps,ckpt))
        print('结果汇总（相同断点、相同批次，短测未保存模型）')
        for speed,mode,w in runs:
            print(f'CBM_CORR={mode} CBM_WORKERS={w}   {speed:.2f} it/s')
        print('两次基线若相差明显请增加 --steps 复测。')


def launch():
    # 作为 train_model.sh 的 PYTHON 启动器，沿用 Shell 中的目录和三段调度。
    sys.argv=sys.argv[2:]
    args=tm.parser().parse_args()
    if args.stage=='flow':
        mode=os.environ.get('CBM_CORR','orig')
        args.num_worker=int(os.environ.get('CBM_WORKERS',args.num_worker))
        if mode=='row': check(torch.device(args.device))
        configure(mode,args.num_worker)
        print(f'Flow 加速选项 CBM_CORR={mode} CBM_WORKERS={args.num_worker}',flush=True)
    tm.train(args)


if __name__=='__main__':
    if len(sys.argv)>=3 and sys.argv[1]=='-u' and Path(sys.argv[2]).name=='train_model.py':
        launch()
    else:
        bench()
