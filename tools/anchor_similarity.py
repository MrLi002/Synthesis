"""Anchor-feature similarity diagnostic (no training).

For each FlowNet level, compares the synthesized anchor feat_t with the features
of the real target frame, encoder_image_flow(I_t), and with three baselines that
use no events: F0, F1 and their average. Two similarities are reported:

  cos  per-pixel cosine similarity of the raw feature vectors
  ncc  zero-offset normalized correlation: channels standardized over the image,
       then averaged products -- the same quantity LocalCorrelation computes
       between the anchor and a perfectly aligned frame feature

Scores are given over all pixels and over the moving region, where the target
frame differs from both endpoints. Static background scores high for every
candidate, so the moving region is the informative one.

Run from the repository root on the feature/synthesis-improvements branch:
  python -m tools.anchor_similarity --dataset bsergb --data_root /path/1_TEST \
      --checkpoint train/init_snapshot.pth --skips 1 3 --max_samples 300
"""
import argparse
import json
from pathlib import Path
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from datasets import get_dataset
from models.model import MyModel
from util.checkpoint import read_checkpoint, load_weights
from util.common import NETWORK_DEFAULTS, add_data_arguments, checkpoint_network_config, network_config, to_device

KEYS = ('image_input0', 'image_input1', 'event_input_0t', 'event_input_t0', 'event_input_t1', 'target')
LEVELS = ('level0_H/8', 'level1_H/4', 'level2_H/2')
FACTORS = (8, 4, 2)
CANDIDATES = ('anchor', 'avg(F0,F1)', 'F0', 'F1', 'best_endpoint')


def standardize(x):
    """Per-channel standardization over the spatial extent, as in FlowNet.normalize_features."""
    x = x.float()
    mean = x.mean(dim=(2, 3), keepdim=True)
    std = x.var(dim=(2, 3), keepdim=True).add(1e-16).sqrt()
    return (x - mean) / std


def similarity_maps(candidate, target):
    cos = F.cosine_similarity(candidate.float(), target.float(), dim=1, eps=1e-8)[:, None]
    ncc = (standardize(candidate) * standardize(target)).mean(dim=1, keepdim=True)
    return {'cos': cos, 'ncc': ncc}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_data_arguments(parser)
    parser.set_defaults(**{key: None for key in NETWORK_DEFAULTS})
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--split', choices=('val', 'test'), default='test')
    parser.add_argument('--motion_tau', type=float, default=0.05,
                        help='a pixel is moving if |I_t - I_0| and |I_t - I_1| both exceed this (RGB mean, [0,1])')
    parser.add_argument('--max_samples', type=int, default=300, help='0 uses the complete split')
    parser.add_argument('--save_dir', default='eval/anchor_similarity')
    args = parser.parse_args()
    checkpoint = read_checkpoint(args.checkpoint)
    config = checkpoint_network_config(checkpoint)
    for key in NETWORK_DEFAULTS:
        if getattr(args, key) is None:
            setattr(args, key, config[key])
    device = torch.device(args.device)
    model = MyModel(**network_config(args)).to(device).eval()
    load_weights(model, checkpoint)
    flownet = model.flownet
    loader = DataLoader(get_dataset(args, split=args.split), batch_size=1, shuffle=False,
                        num_workers=args.num_worker)

    # sums[region][level][candidate][metric] = (value sum, pixel count)
    regions = ('all', 'moving')
    sums = {r: {l: {c: {'cos': [0.0, 0], 'ncc': [0.0, 0]} for c in CANDIDATES} for l in LEVELS} for r in regions}
    moving_fraction = {l: [0, 0] for l in LEVELS}
    samples = 0
    for index, sample in enumerate(loader):
        if args.max_samples and index >= args.max_samples:
            break
        sample = to_device(sample, device)
        # 裁到 8 的倍数，避免补零区干扰统计（BS-ERGB 970×625 → 968×624）
        h, w = (s - s % 8 for s in sample['image_input0'].shape[-2:])
        batch = {key: sample[key][..., :h, :w] for key in KEYS}
        anchors = flownet(batch, return_aux=True)['aux']['anchor']           # 粗→细：96@H/8, 64@H/4, 32@H/2
        target_feats = flownet.encoder_image_flow(batch['target'])[::-1]     # 真实 t 时刻帧的特征，同样粗→细
        f0_feats = flownet.encoder_image_flow(batch['image_input0'])[::-1]
        f1_feats = flownet.encoder_image_flow(batch['image_input1'])[::-1]
        diff0 = (batch['target'] - batch['image_input0']).abs().mean(1, keepdim=True)
        diff1 = (batch['target'] - batch['image_input1']).abs().mean(1, keepdim=True)
        moving_full = ((diff0 > args.motion_tau) & (diff1 > args.motion_tau)).float()
        for level, factor, anchor, target, f0, f1 in zip(LEVELS, FACTORS, anchors, target_feats, f0_feats, f1_feats):
            maps = {'anchor': similarity_maps(anchor, target),
                    'avg(F0,F1)': similarity_maps((f0 + f1) / 2, target),
                    'F0': similarity_maps(f0, target),
                    'F1': similarity_maps(f1, target)}
            # 不用事件时的最好情况：每个像素选更像目标的那个端点
            maps['best_endpoint'] = {m: torch.maximum(maps['F0'][m], maps['F1'][m]) for m in ('cos', 'ncc')}
            moving = F.max_pool2d(moving_full, factor, factor).bool()
            moving_fraction[level][0] += int(moving.sum())
            moving_fraction[level][1] += moving.numel()
            for region, mask in (('all', torch.ones_like(moving)), ('moving', moving)):
                count = int(mask.sum())
                if count == 0:
                    continue
                for candidate, metric_maps in maps.items():
                    for metric, value in metric_maps.items():
                        entry = sums[region][level][candidate][metric]
                        entry[0] += float((value * mask).sum())
                        entry[1] += count
        samples += 1

    result = {'samples': samples, 'motion_tau': args.motion_tau, 'checkpoint': str(Path(args.checkpoint).resolve()),
              'moving_fraction': {l: (a / b if b else None) for l, (a, b) in moving_fraction.items()}}
    for region in regions:
        result[region] = {l: {c: {m: (s / n if n else None) for m, (s, n) in metrics.items()}
                              for c, metrics in per_level.items()} for l, per_level in sums[region].items()}
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / 'anchor_similarity.json').write_text(json.dumps(result, indent=2, ensure_ascii=False))

    print(f'samples={samples}  moving fraction per level: ' +
          ', '.join(f'{l}={v:.3f}' for l, v in result['moving_fraction'].items() if v is not None))
    for region in regions:
        for metric in ('ncc', 'cos'):
            print(f'\n[{region}] {metric}')
            print('level'.ljust(14) + ''.join(c.rjust(15) for c in CANDIDATES))
            for level in LEVELS:
                row = result[region][level]
                print(level.ljust(14) + ''.join(
                    (f'{row[c][metric]:.4f}' if row[c][metric] is not None else '-').rjust(15) for c in CANDIDATES))


if __name__ == '__main__':
    main()
