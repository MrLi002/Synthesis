"""Offline Flow training diagnostics. Run from the root of the Synthesis project."""
import argparse
import fcntl
import gc
import json
import os
from pathlib import Path
import sys
import tempfile
import time

from setup_flow import ROOT, staging
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
os.environ.setdefault('TQDM_NCOLS','140')
import torch


def check(device):
    from models.correlation import LocalCorrelation
    gen = torch.Generator(device=device).manual_seed(1234)
    for shape in [(2,7,11,17),(1,32,128,128),(1,64,64,64),(1,96,32,32)]:
        layer = LocalCorrelation(4).to(device).train()
        a,b = [torch.randn(shape,device=device,generator=gen,requires_grad=True) for _ in range(2)]
        g = torch.randn((shape[0],81,*shape[-2:]),device=device,generator=gen)
        def compute(mode):
            layer.mode=mode
            out=layer(a,b)
            assert layer.last_mode==mode
            return [out.detach(), *torch.autograd.grad(out,(a,b),g)]
        ref=compute('orig')
        for mode in ('row','full'):
            actual=compute(mode)
            errors=[]
            for x,y in zip(actual,ref):
                torch.testing.assert_close(x,y,rtol=1e-4,atol=1e-5)
                errors.append((x-y).abs().max().item())
            print(f'{mode} {shape} max_abs(out, dx, dy) = {errors}',flush=True)
        with torch.no_grad():
            layer(a,b)
            assert layer.last_mode=='orig'
    print('PASS: FP32 correlation output, gradients, and no_grad path',flush=True)


class Probe:
    def __init__(self,device,warmup,steps,folder,profile):
        self.device=device
        self.cuda=device.type=='cuda'
        self.warmup=warmup
        self.steps=steps
        self.total=steps+warmup
        self.folder=folder
        self.profile=profile
        self.rec=None
        self.result=None

    def sync(self):
        if self.cuda:
            torch.cuda.synchronize(self.device)

    def tick(self,n,summed,modes):
        if n==self.warmup:
            self.sync()
            if self.cuda:
                torch.cuda.reset_peak_memory_stats(self.device)
            if self.profile:
                activities=[torch.profiler.ProfilerActivity.CPU]
                if self.cuda and torch.profiler.ProfilerActivity.CUDA in torch.profiler.supported_activities():
                    activities.append(torch.profiler.ProfilerActivity.CUDA)
                elif self.cuda:
                    print('CUDA tracing unavailable, CPU events only.')
                self.rec=torch.profiler.profile(activities=activities,record_shapes=False,
                                                profile_memory=False,with_stack=False)
                self.rec.start()
            self.start=time.perf_counter()
        elif n==self.total:
            self.sync()
            elapsed=time.perf_counter()-self.start
            self.result={'steps':self.steps,'modes_seen':sorted(modes),'mean_loss_including_warmup':summed/n}
            if self.profile:
                self.finish_trace()
            else:
                self.result.update(it_s=self.steps/elapsed,ms_step=1000*elapsed/self.steps)
            if self.cuda:
                self.result.update(allocated_GiB=torch.cuda.max_memory_allocated(self.device)/2**30,
                                   reserved_GiB=torch.cuda.max_memory_reserved(self.device)/2**30)

    def finish_trace(self):
        rec,self.rec=self.rec,None
        rec.stop()
        rec.export_chrome_trace(str(self.folder/'trace.json'))
        avgs=rec.key_averages()
        parts=['CPU self time',avgs.table(sort_by='self_cpu_time_total',row_limit=25)]
        has_cuda=any(getattr(e,'self_device_time_total',0)>0 for e in avgs)
        if has_cuda:
            parts.extend(['Device self time',avgs.table(sort_by='self_device_time_total',row_limit=25)])
        else:
            parts.append('No device timing recorded. Check CUPTI or profiling permissions if using CUDA.')
        parts.append('Region | calls | CPU total ms/step | device total ms/step (nested; do not sum)')
        for e in avgs:
            if e.key.startswith('flow/') or e.key in ('aten::item','aten::_local_scalar_dense','cudaStreamSynchronize'):
                parts.append(f'{e.key} | {e.count} | {e.cpu_time_total/1000/self.steps:.3f} | '
                             f'{getattr(e,"device_time_total",0)/1000/self.steps:.3f}')
        text='\n'.join(parts)
        (self.folder/'profile.txt').write_text(text,encoding='utf8')
        print(text[text.rfind('Region |'):])
        if not has_cuda:
            print('无 GPU 计时。使用 CUDA 时请检查 CUPTI 和容器权限。')


def run_one(tm,settings,ckpt,device,options,folder,name,do_profile):
    mode,every,sync_each=options
    probe=Probe(device,settings.warmup,settings.active if do_profile else settings.steps,folder,do_profile)
    cfg=json.loads((ckpt.parent/'config.json').read_text(encoding='utf8'))
    cfg.update(resume=str(ckpt), weights_path=None, val_root=None,flow_corr=mode,
               flow_sync_each=sync_each,flow_log_every=every)
    if settings.workers is not None:
        cfg['num_worker']=settings.workers
    print(f'\n{name} corr={mode} log_every={every} sync_each={sync_each}',flush=True)
    with tempfile.TemporaryDirectory(prefix='flow-perf-') as tmp:
        cfg['save_dir']=tmp
        try:
            tm.train(argparse.Namespace(**cfg),probe=probe)
        finally:
            if probe.rec is not None:
                probe.rec.stop()
    if probe.result is None:
        raise RuntimeError('未采集到训练步。请选用 Flow 尚未完成时保存的断点，如 --checkpoint epoch2.pth。')
    if mode not in probe.result['modes_seen'] or len(probe.result['modes_seen'])!=1:
        print('注意：部分或全部尺度使用了回退计算，不能当作纯 full 的速度。')
    return dict(name=name,corr=mode,log_every=every,sync_each=sync_each,**probe.result)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['check','profile','bench'])
    p.add_argument('--flow-dir',type=Path,default=Path('train/hsergb_3stage_independent/flow'))
    p.add_argument('--checkpoint',default='last.pth',help='filename within the flow directory')
    p.add_argument('--steps',type=int,default=200)
    p.add_argument('--warmup',type=int,default=20)
    p.add_argument('--active',type=int,default=4,help='profiled steps only')
    p.add_argument('--workers',type=int)
    p.add_argument('--every',type=int,default=50)
    p.add_argument('--repeat',type=int,default=1)
    p.add_argument('--case',choices=['base','bar','buffer','full'],default='base',help='profile case')
    a=p.parse_args()
    if min(a.warmup,a.steps,a.active,a.repeat,a.every)<1 or (a.workers is not None and a.workers<0):
        p.error('步数必须为正整数，workers 不能小于 0')
    if Path(a.checkpoint).name!=a.checkpoint:
        p.error('请只传文件名，例如 --checkpoint epoch2.pth')
    path=a.flow_dir.resolve()
    ckpt=path/a.checkpoint
    if not ckpt.is_file() or not (path/'config.json').is_file():
        p.error('请通过 --flow-dir 指定包含 config.json 和训练断点的 Flow 目录。')
    cfg=json.loads((path/'config.json').read_text(encoding='utf8'))
    if cfg['stage']!='flow':
        p.error('只对独立 Flow 阶段测速。')
    device=torch.device(cfg['device'])
    if device.type=='cuda' and not torch.cuda.is_available():
        p.error('当前环境没有可用的 CUDA。')
    cases={'base':('row',1,True),'bar':('row',a.every,True),
           'buffer':('row',a.every,False),'full':('full',a.every,False)}
    with (path.parent/'.train.lock').open('a') as lock, staging() as folder:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            p.error('该训练目录仍被占用。等本轮保存完，停止正式训练后再运行。')
        sys.path[:0]=[str(folder),str(ROOT)]
        import train_model as tm
        if a.action=='check':
            check(device)
            return
        out=ROOT/'flow_reports'/f'{a.action}_{time.time_ns()}'
        out.mkdir(parents=True)
        info=dict(torch=str(torch.__version__),device=str(device),dataset=cfg['dataset'],checkpoint=str(ckpt),
                  warmup=a.warmup,amp=cfg.get('amp'),batch_size=cfg['batch_size'],crop=cfg['crop_size'],
                  workers=cfg['num_worker'] if a.workers is None else a.workers,
                  gpu=torch.cuda.get_device_name(device) if device.type=='cuda' else None)
        print(info, '\nReports:',out,flush=True)
        results=[]
        tracing=a.action=='profile'
        order=[a.case] if tracing else []
        if not tracing:
            for i in range(a.repeat):
                order.extend(['base','bar','buffer','full'] if not i%2 else ['full','buffer','bar','base'])
            order.append('base')
        for name in order:
            gc.collect()
            if device.type=='cuda':
                torch.cuda.empty_cache()
            try:
                result=run_one(tm,a,ckpt,device,cases[name],out,name,tracing)
            except torch.cuda.OutOfMemoryError:
                if name!='full' or tracing:
                    raise
                result={'name':name,'status':'OOM'}
            results.append(result)
            (out/'summary.json').write_text(json.dumps(dict(info=info,runs=results),indent=2),encoding='utf8')
        for r in results:
            if 'it_s' in r:
                peak=r.get('allocated_GiB',0)
                print(f"{r['name']:7s} {r['it_s']:6.2f} it/s | {r['ms_step']:6.1f} ms/step | "
                      f"{peak:.2f} GiB | loss {r['mean_loss_including_warmup']:.7f} | {r['modes_seen']}")
            elif r.get('status'):
                print(r)
        print('Reports:',out)


if __name__=='__main__':
    main()
