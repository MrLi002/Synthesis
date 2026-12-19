"""OF-AF-style training entry point for CBMNet-Large only."""
import argparse
from contextlib import nullcontext
# CBM Flow profiling v1
from pathlib import Path
import json
import math
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from datasets import get_dataset
from models.model import MyModel
from models.losses import flow_loss, image_loss
from util.common import add_data_arguments, checkpoint_network_config, network_config, seed_everything, to_device
from util.checkpoint import atomic_save, load_weights, read_checkpoint, restore_rng, rng_state
from util.evaluate import evaluate


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(p)
    p.add_argument('--epoch', type=int, default=20)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--eta_min', type=float, default=1e-7)
    # 默认 None：不使用时与旧 checkpoint 的参数完全一致，旧脚本续训和阶段衔接检查不受影响
    p.add_argument('--lr_period_epochs', type=int, default=None,
                   help='Length of the cosine learning-rate curve in epochs; default is this run\'s --epoch')
    p.add_argument('--epoch_offset', type=int, default=None,
                   help='Epochs of a longer schedule already run before this one: shifts the position on the '
                        'cosine curve and the per-epoch data randomness (e.g. 101 for a run that follows 101 flow epochs)')
    p.add_argument('--batch_size', type=int, default=1)
    p.add_argument('--save_dir', default='train/cbmnet_large')
    p.add_argument('--stage', choices=('two_stage','flow','synthesis','joint'), default='two_stage')
    p.add_argument('--flow_epochs', type=int, default=10, help='First flow_epochs epochs of two_stage train flow only')
    p.add_argument('--smoothness_weight', type=float, default=10.0)
    p.add_argument('--flow_loss_weight', type=float, default=1.0, help='Additional flow loss in optional joint finetuning')
    p.add_argument('--grad_clip', type=float, default=0.1)
    p.add_argument('--weights_path', help='Initialize from an official Large or simplified checkpoint')
    p.add_argument('--only_weights', action='store_true', help='OF-AF-compatible alias; weights_path always loads weights only')
    p.add_argument('--resume', help='Restore a complete training checkpoint at the next epoch')
    p.add_argument('--val_root', help='Optional explicit validation root; BS-ERGB uses 2_VALIDATION')
    p.add_argument('--val_every', type=int, default=1)
    p.add_argument('--save_every', type=int, default=1)
    p.add_argument('--all_train_targets', action='store_true', help='Enumerate every GT; default chooses one GT per training window per epoch')
    p.add_argument('--amp', action='store_true', help='Optional CUDA mixed precision; CPU uses float32')
    p.add_argument('--max_steps_per_epoch', type=int, default=0, help='Debug cap; 0 means complete epochs')
    p.add_argument('--max_eval_samples', type=int, default=0, help='Debug cap; 0 means full validation')
    p.add_argument('--flow_corr', choices=('orig', 'row', 'full'), default='row')
    p.add_argument('--flow_log_every', type=int, default=50)
    p.add_argument('--flow_sync_each', action='store_true', help='Read loss on every step for comparison')
    return p


def stage_at(args, epoch):
    return ('flow' if epoch < args.flow_epochs else 'synthesis') if args.stage == 'two_stage' else args.stage


def make_scheduler(optimizer, args, steps_per_epoch):
    if args.lr_period_epochs is None and args.epoch_offset is None:
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epoch*steps_per_epoch, eta_min=args.eta_min)
    # 取一条更长余弦曲线中的一段：曲线共 lr_period_epochs 轮，本次从第 epoch_offset 轮的位置开始，走 epoch 轮
    period = (args.lr_period_epochs or args.epoch) * steps_per_epoch
    offset = (args.epoch_offset or 0) * steps_per_epoch

    def factor(step):
        position = min(offset + step, period)
        return (args.eta_min + 0.5*(args.lr - args.eta_min)*(1 + math.cos(math.pi*position/period))) / args.lr

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def train(args, probe=None):
    if not 1 <= args.flow_log_every <= 10000:
        raise ValueError('--flow_log_every must be between 1 and 10000')
    if args.epoch < 1 or args.batch_size < 1 or args.save_every < 1 or args.val_every < 1:
        raise ValueError('epoch, batch_size, save_every and val_every must be positive')
    if args.num_worker < 0 or args.eval_stride < 0 or args.max_steps_per_epoch < 0 or args.max_eval_samples < 0:
        raise ValueError('Worker counts, strides and debug limits cannot be negative')
    if args.stage == 'two_stage' and not 0 < args.flow_epochs < args.epoch:
        raise ValueError('two_stage requires 0 < flow_epochs < epoch')
    if args.lr <= 0 or (args.epoch_offset or 0) < 0 or (args.lr_period_epochs or 0) < 0:
        raise ValueError('lr must be positive; epoch_offset and lr_period_epochs cannot be negative')
    if (args.epoch_offset or 0) + args.epoch > (args.lr_period_epochs or args.epoch):
        raise ValueError('epoch_offset + epoch must not exceed lr_period_epochs')
    if args.resume and args.weights_path:
        raise ValueError('Choose either --resume or --weights_path')
    if args.stage == 'synthesis' and not (args.weights_path or args.resume):
        raise ValueError('synthesis freezes flow: initialize from trained flow/full weights first')
    seed_everything(args.seed)
    device = torch.device(args.device)
    dataset = get_dataset(args)
    generator = torch.Generator()
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_worker,
                        drop_last=True, pin_memory=device.type == 'cuda', generator=generator)
    if not len(loader):
        raise ValueError('No complete batches; reduce batch_size or provide more data')
    val_loader = None
    if args.val_root:
        validation = get_dataset(args, split='val', root=args.val_root)
        if dataset.image_paths & validation.image_paths:
            raise ValueError('Training and validation contain the same image files')
        val_loader = DataLoader(validation, batch_size=1, shuffle=False, num_workers=args.num_worker,
                                pin_memory=device.type == 'cuda')
    model = MyModel(**network_config(args)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9,0.999))
    steps_per_epoch = min(len(loader), args.max_steps_per_epoch) if args.max_steps_per_epoch else len(loader)
    scheduler = make_scheduler(optimizer, args, steps_per_epoch)
    use_amp = args.amp and device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    start_epoch, global_step, best_psnr = 0, 0, -math.inf
    resume = None
    if args.weights_path:
        dropped = load_weights(model, read_checkpoint(args.weights_path), allow_synthesis_upgrade=True)
        print(f'Loaded weights; skipped {len(dropped)} unused source parameter tensors')
    if args.resume:
        resume = read_checkpoint(args.resume)
        if checkpoint_network_config(resume) != network_config(args):
            raise ValueError('Resume network_config differs (voxel_bins, warp_mode, synth_head, occ_cues or flow_aux)')
        previous = {'skip_bad_frames': 'none', **resume['args']}
        stable = ('dataset','data_root','stage','flow_epochs','batch_size','skips','crop_size','coordinate_scale',
                  'image_fps','time_origin','seed','all_train_targets','max_steps_per_epoch',
                  'lr','eta_min','smoothness_weight','flow_loss_weight','grad_clip','amp','skip_bad_frames','lr_period_epochs','epoch_offset')
        for key in stable:
            if previous.get(key) != vars(args).get(key):
                raise ValueError(f'Resume argument {key} differs; use --weights_path for a new experiment')
        if resume['steps_per_epoch'] != steps_per_epoch:
            raise ValueError('Resume loader length differs; dataset or batch configuration changed')
        if previous['epoch'] != args.epoch:
            raise ValueError('Resume must keep the original total --epoch for the same cosine schedule; use --weights_path to extend training')
        load_weights(model, resume)
        optimizer.load_state_dict(resume['optimizer'])
        scheduler.load_state_dict(resume['scheduler'])
        scaler.load_state_dict(resume['scaler'])
        start_epoch, global_step = resume['epoch']+1, resume['global_step']
        best_psnr = resume['best_psnr']
        restore_rng(resume['rng'])
    output = Path(args.save_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output/'config.json').write_text(json.dumps(vars(args), indent=2, ensure_ascii=False))
    print(f'CBMNet-Large: {sum(p.numel() for p in model.parameters()):,} active registered parameters; {len(dataset)} samples, {steps_per_epoch} steps/epoch')
    print(f'Synthesis options: {network_config(args)}')
    if start_epoch >= args.epoch:
        print('Checkpoint already completed the requested epochs.')
        return
    for epoch in range(start_epoch, args.epoch):
        stage = stage_at(args, epoch)
        model.set_stage(stage)
        model.train()
        data_epoch = (args.epoch_offset or 0) + epoch   # 接续更长流程时，数据随机性也按全局轮次
        dataset.set_epoch(data_epoch)
        generator.manual_seed(args.seed+data_epoch)
        # Only the standalone flow stage uses the performance flags.
        flow_run = args.stage == 'flow'
        every = args.flow_log_every if flow_run else 1
        buffered = flow_run and not args.flow_sync_each and every > 1
        corr = model.flownet.corr
        corr.mode = args.flow_corr if flow_run else 'orig'
        corr.trace = probe is not None and probe.profile
        mark = torch.profiler.record_function if corr.trace else nullcontext
        limit = steps_per_epoch
        if probe is not None:
            if not flow_run or probe.total > limit:
                raise ValueError('要求独立 Flow 阶段，且预热步数加采样步数不超过每轮步数')
            limit = probe.total
        if flow_run:
            print(f'Flow corr={corr.mode} | progress={every} | buffered_loss={buffered}', flush=True)
        summed = 0.0
        pending = []
        shown = 0
        batches = iter(loader)
        with tqdm(total=limit, desc=f'Epoch {epoch}/{args.epoch-1} [{stage}]') as bar:
            for step in range(limit):
                with mark('flow/data'):
                    batch = next(batches)
                with mark('flow/to_device'):
                    batch = to_device(batch, device)
                    optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=use_amp):
                    with mark('flow/forward'):
                        result = model(batch)
                    with mark('flow/loss'):
                        loss = batch['target'].new_zeros(())
                        if stage != 'synthesis':
                            loss_f, _, _ = flow_loss(result['flow_out'], batch['image_input0'], batch['image_input1'], batch['target'], args.smoothness_weight)
                            loss = loss + (args.flow_loss_weight if stage == 'joint' else 1.0)*loss_f
                        if stage != 'flow':
                            loss = loss + image_loss(result['interp_out'], batch['target'])
                with mark('flow/finite_check'):
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f'Non-finite loss at epoch {epoch}, step {step}')
                with mark('flow/backward'):
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                with mark('flow/clip'):
                    if args.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip, error_if_nonfinite=not use_amp)
                with mark('flow/optimizer'):
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    global_step += 1
                done = step + 1
                refresh = done % every == 0 or done == limit
                with mark('flow/loss_readback'):
                    if buffered:
                        pending.append(loss.detach())
                        if refresh:
                            # One host transfer per block. Preserve Python's original sum order.
                            for value in torch.stack(pending).tolist():
                                summed += value
                            pending.clear()
                    else:
                        summed += loss.item()
                if refresh:
                    with mark('flow/tqdm'):
                        bar.set_postfix(loss=f'{summed/done:.5f}', lr=f'{optimizer.param_groups[0]["lr"]:.2e}',
                                        refresh=(every == 1))
                        bar.update(done - shown)
                        shown = done
                if probe is not None:
                    probe.tick(done, summed, corr.modes_seen)
        del batches
        if probe is not None:
            return  # No checkpoint or official log writes during a diagnostic.
        record = {'epoch':epoch, 'stage':stage, 'loss':summed/steps_per_epoch, 'global_step':global_step}
        improved = False
        if val_loader is not None and stage != 'flow' and (epoch+1) % args.val_every == 0:
            metrics = evaluate(model, val_loader, device, max_samples=args.max_eval_samples)
            record['validation'] = metrics
            improved = metrics['psnr'] > best_psnr
            if improved:
                best_psnr = metrics['psnr']
            print(json.dumps(metrics, ensure_ascii=False))
        with (output/'train_log.jsonl').open('a') as handle:
            handle.write(json.dumps(record, ensure_ascii=False)+'\n')
        checkpoint = {'format_version':1, 'model':model.state_dict(), 'optimizer':optimizer.state_dict(),
                      'scheduler':scheduler.state_dict(), 'scaler':scaler.state_dict(), 'epoch':epoch,
                      'global_step':global_step, 'best_psnr':best_psnr, 'stage':stage, 'rng':rng_state(),
                      'network_config':network_config(args), 'args':vars(args), 'steps_per_epoch':steps_per_epoch}
        atomic_save(checkpoint, output/'last.pth')
        if (epoch+1) % args.save_every == 0:
            atomic_save(checkpoint, output/f'epoch{epoch}.pth')
        if improved:
            atomic_save(checkpoint, output/'best.pth')


if __name__ == '__main__':
    train(parser().parse_args())
