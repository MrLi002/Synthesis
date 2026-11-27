"""Linear probe for the FlowNet anchor features (no network training).

Question: does the anchor feat_t carry the target-frame features in a different
"basis"? For each level, a per-pixel linear map (1x1: channel mixing + bias) is
fitted by ridge least squares from a source feature to encoder_image_flow(I_t),
on samples from half of the scenes, and scored on samples from the other half.

Sources (all standardized per channel over the image, like I-BiOF's correlation):
  anchor        the synthesized anchor feat_t
  F0|F1         both endpoint features; a per-pixel linear map cannot move content,
                so this is the no-event linear baseline
  anchor|F0|F1  all three; minus F0|F1 = what the anchor adds beyond the endpoints

Scores on the held-out scenes, over all pixels and over the moving region:
  r2    fraction of the (standardized) target variance explained, pooled
  ncc   zero-offset normalized correlation, the quantity I-BiOF correlates
  cos   cosine similarity between mapped and target feature vectors
plus the unmapped anchor and best-endpoint scores, as in anchor_similarity.

Run from the repository root (works on feature/synthesis-improvements and later):
  python -m tools.anchor_probe --dataset bsergb --data_root /path/1_TEST --skips 1 3 \
      --checkpoint train/bsergb_large/last.pth --fit_samples 150 --eval_samples 150
"""
import argparse
import json
from bisect import bisect_right
from pathlib import Path
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from datasets import get_dataset
from models.model import MyModel
from util.checkpoint import read_checkpoint, load_weights
from util.common import NETWORK_DEFAULTS, add_data_arguments, checkpoint_network_config, network_config, to_device

KEYS = ('image_input0', 'image_input1', 'event_input_0t', 'event_input_t0', 'event_input_t1', 'target')
LEVELS = ('level0_H/8', 'level1_H/4', 'level2_H/2')
FACTORS = (8, 4, 2)
SOURCES = ('anchor', 'F0|F1', 'anchor|F0|F1')
REGIONS = ('all', 'moving')


def standardize(x):
    """Same definition as tools/anchor_similarity.py, so the raw scores are comparable."""
    x = x.float()
    mean = x.mean(dim=(2, 3), keepdim=True)
    std = x.var(dim=(2, 3), keepdim=True).add(1e-16).sqrt()
    return (x - mean) / std


def flatten(x):
    """[1, C, h, w] -> [C, h*w] in float64."""
    return x[0].reshape(x.shape[1], -1).double()


def scene_of(dataset, index):
    group = bisect_right(dataset.cumulative, index) - 1
    return dataset.groups[group][0]


def split_by_scene(dataset, fit_count, eval_count):
    """Spread samples over the split; even-numbered scenes fit, odd-numbered scenes evaluate."""
    step = max(1, len(dataset) // max(1, fit_count + eval_count))
    fit, held_out = [], []
    for index in range(0, len(dataset), step):
        (fit if scene_of(dataset, index) % 2 == 0 else held_out).append(index)
    return fit[:fit_count], held_out[:eval_count]


def level_features(model, batch, motion_tau):
    """Per level: standardized target, raw-source maps, and the moving mask, all at that level."""
    flownet = model.flownet
    anchors = flownet(batch, return_aux=True)['aux']['anchor'][:3]
    encoder = flownet.encoder_image_flow
    targets = list(encoder(batch['target'])[::-1])
    f0s = list(encoder(batch['image_input0'])[::-1])
    f1s = list(encoder(batch['image_input1'])[::-1])
    diff0 = (batch['target'] - batch['image_input0']).abs().mean(1, keepdim=True)
    diff1 = (batch['target'] - batch['image_input1']).abs().mean(1, keepdim=True)
    moving_full = ((diff0 > motion_tau) & (diff1 > motion_tau)).float()
    out = []
    for factor, anchor, target, f0, f1 in zip(FACTORS, anchors, targets, f0s, f1s):
        a, z0, z1, y = standardize(anchor), standardize(f0), standardize(f1), standardize(target)
        sources = {'anchor': a, 'F0|F1': torch.cat((z0, z1), 1), 'anchor|F0|F1': torch.cat((a, z0, z1), 1)}
        moving = F.max_pool2d(moving_full, factor, factor).reshape(-1).bool()
        out.append({'target': y, 'sources': sources, 'raw': (a, z0, z1),
                    'regions': {'all': torch.ones_like(moving), 'moving': moving}})
    return out


def with_bias(x):
    flat = flatten(x)
    return torch.cat((flat, torch.ones(1, flat.shape[1], dtype=flat.dtype, device=flat.device)), 0)


def pixel_ncc(a, b):
    """Zero-offset normalized correlation per pixel: mean over channels of standardized products."""
    return (standardize(a) * standardize(b)).mean(1)[0].reshape(-1).double()


def pixel_cos(a, b):
    return F.cosine_similarity(a.float(), b.float(), dim=1, eps=1e-8)[0].reshape(-1).double()


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_data_arguments(parser)
    parser.set_defaults(**{key: None for key in NETWORK_DEFAULTS})
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--split', choices=('val', 'test'), default='test')
    parser.add_argument('--fit_samples', type=int, default=150)
    parser.add_argument('--eval_samples', type=int, default=150)
    parser.add_argument('--fit_region', choices=REGIONS, default='all', help='pixels used to fit the linear maps')
    parser.add_argument('--ridge', type=float, default=1e-3, help='ridge strength relative to the mean diagonal')
    parser.add_argument('--motion_tau', type=float, default=0.05,
                        help='moving pixels: |I_t - I_0| and |I_t - I_1| both exceed this (RGB mean)')
    parser.add_argument('--save_dir', default='eval/anchor_probe')
    args = parser.parse_args()
    checkpoint = read_checkpoint(args.checkpoint)
    config = checkpoint_network_config(checkpoint)
    for key in NETWORK_DEFAULTS:
        if getattr(args, key) is None:
            setattr(args, key, config[key])
    device = torch.device(args.device)
    model = MyModel(**network_config(args)).to(device).eval()
    load_weights(model, checkpoint)
    dataset = get_dataset(args, split=args.split)
    fit_indices, eval_indices = split_by_scene(dataset, args.fit_samples, args.eval_samples)
    if not fit_indices or not eval_indices:
        raise ValueError('Need samples from at least two scenes to fit and evaluate')
    print(f'fit samples={len(fit_indices)}, held-out samples={len(eval_indices)} (scenes split by parity)')

    def samples(indices):
        loader = DataLoader(Subset(dataset, indices), batch_size=1, shuffle=False, num_workers=args.num_worker)
        for sample in loader:
            sample = to_device(sample, device)
            # 裁到 8 的倍数，避免补零（BS-ERGB 970×625 → 968×624）
            h, w = (s - s % 8 for s in sample['image_input0'].shape[-2:])
            yield {key: sample[key][..., :h, :w] for key in KEYS}

    # 1) 在一半场景上累积最小二乘的正规方程
    normal = [{name: None for name in SOURCES} for _ in LEVELS]
    for batch in samples(fit_indices):
        for level, feats in enumerate(level_features(model, batch, args.motion_tau)):
            y = flatten(feats['target'])
            keep = feats['regions'][args.fit_region]
            for name, source in feats['sources'].items():
                x = with_bias(source)[:, keep]
                xtx, xty = x @ x.T, x @ y[:, keep].T
                if normal[level][name] is None:
                    normal[level][name] = [xtx, xty]
                else:
                    normal[level][name][0] += xtx
                    normal[level][name][1] += xty
    weights = [{} for _ in LEVELS]
    for level in range(len(LEVELS)):
        for name, (xtx, xty) in normal[level].items():
            ridge = args.ridge * xtx.diagonal().mean()
            weights[level][name] = torch.linalg.solve(xtx + ridge * torch.eye(xtx.shape[0], dtype=xtx.dtype,
                                                                                device=xtx.device), xty)

    # 2) 在另一半场景上评估：映射后的特征与真实中间帧特征有多像
    columns = ['raw_anchor', 'raw_best_endpoint'] + [f'probe_{name}' for name in SOURCES]
    sums = {r: [{c: {'r2': [0.0, 0.0], 'ncc': [0.0, 0], 'cos': [0.0, 0]} for c in columns} for _ in LEVELS]
            for r in REGIONS}
    for batch in samples(eval_indices):
        for level, feats in enumerate(level_features(model, batch, args.motion_tau)):
            y_map = feats['target']
            y = flatten(y_map)
            a, z0, z1 = feats['raw']
            maps = {'raw_anchor': a}
            for name, source in feats['sources'].items():
                mapped = weights[level][name].T @ with_bias(source)                  # [C, P]
                maps[f'probe_{name}'] = mapped.float().reshape(y_map.shape)
            scores = {c: {'ncc': pixel_ncc(m, y_map), 'cos': pixel_cos(m, y_map)} for c, m in maps.items()}
            scores['raw_best_endpoint'] = {
                'ncc': torch.maximum(pixel_ncc(z0, y_map), pixel_ncc(z1, y_map)),
                'cos': torch.maximum(pixel_cos(z0, y_map), pixel_cos(z1, y_map))}
            for region, mask in feats['regions'].items():
                count = int(mask.sum())
                if count == 0:
                    continue
                for column in columns:
                    entry = sums[region][level][column]
                    for metric in ('ncc', 'cos'):
                        entry[metric][0] += float(scores[column][metric][mask].sum())
                        entry[metric][1] += count
                    if column in maps:
                        residual = flatten(maps[column]) - y
                        entry['r2'][0] += float(residual[:, mask].square().sum())
                        entry['r2'][1] += float(y[:, mask].square().sum())

    result = {'checkpoint': str(Path(args.checkpoint).resolve()), 'fit_samples': len(fit_indices),
              'eval_samples': len(eval_indices), 'fit_region': args.fit_region, 'ridge': args.ridge,
              'motion_tau': args.motion_tau}
    for region in REGIONS:
        result[region] = {}
        for level, name in enumerate(LEVELS):
            result[region][name] = {}
            for column in columns:
                entry = sums[region][level][column]
                result[region][name][column] = {
                    'ncc': entry['ncc'][0] / entry['ncc'][1] if entry['ncc'][1] else None,
                    'cos': entry['cos'][0] / entry['cos'][1] if entry['cos'][1] else None,
                    'r2': 1 - entry['r2'][0] / entry['r2'][1] if entry['r2'][1] else None}
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / 'anchor_probe.json').write_text(json.dumps(result, indent=2, ensure_ascii=False))

    fmt = lambda v: f'{v:.4f}' if v is not None else '-'
    for region in REGIONS:
        for metric in ('ncc', 'r2'):
            shown = columns if metric == 'ncc' else [c for c in columns if c != 'raw_best_endpoint']
            print(f'\n[{region}] {metric} (held-out scenes)')
            print('level'.ljust(13) + ''.join(c.rjust(20) for c in shown))
            for name in LEVELS:
                print(name.ljust(13) + ''.join(fmt(result[region][name][c][metric]).rjust(20) for c in shown))


if __name__ == '__main__':
    main()
