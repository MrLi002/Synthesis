"""Compare the FlowNet from two checkpoints on the same interpolation samples."""

import argparse
import json
from collections import defaultdict
from itertools import islice
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from datasets import get_dataset
from models.model import MyModel, blend_warped_frames
from tools.oracle_flow import psnr
from util.checkpoint import load_weights, read_checkpoint
from util.common import (
    NETWORK_DEFAULTS,
    add_data_arguments,
    add_padding_arguments,
    checkpoint_network_config,
    padding_config,
    seed_everything,
    to_device,
)


INPUT_KEYS = (
    'image_input0', 'image_input1', 'event_input_0t',
    'event_input_t0', 'event_input_t1',
)
LABELS = ('run1', 'run2')


def load_flow_model(path, args, device):
    checkpoint = read_checkpoint(path)
    config = checkpoint_network_config(checkpoint)
    config.update({
        key: getattr(args, key)
        for key in NETWORK_DEFAULTS
        if getattr(args, key) is not None
    })
    model = MyModel(**config)
    load_weights(model, checkpoint)
    model.set_stage('flow')
    model.set_padding(**padding_config(args))
    info = {
        'checkpoint': str(Path(path).resolve()),
        'stage': checkpoint.get('stage'),
        'epoch': checkpoint.get('epoch'),
        'network_config': config,
    }
    return model.to(device).eval(), info


def warp_inputs(model, sample):
    batch = model.interpolation_batch(*(sample[key] for key in INPUT_KEYS))
    flows = model(batch)['flow_out']
    h, w = sample['target'].shape[-2:]
    warps, masks = [], []
    for endpoint in (0, 1):
        warped, valid = model.bwarp(
            batch[f'image_input{endpoint}'],
            flows[f'flow_t{endpoint}_dict'][0],
            return_mask=True,
            source_validity=batch.get('source_validity'),
        )
        warps.append(warped[..., :h, :w])
        masks.append(valid[..., :h, :w].bool())
    return warps, masks


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    add_padding_arguments(parser)
    parser.set_defaults(**dict.fromkeys(NETWORK_DEFAULTS))
    parser.add_argument('--checkpoints', nargs=2, required=True, metavar=('RUN1', 'RUN2'))
    parser.add_argument('--split', choices=('val', 'test'), default='test')
    parser.add_argument('--max_samples', type=int, default=0, help='0 uses the complete split')
    parser.add_argument('--save_dir', type=Path, default=Path('eval/compare_flow'))
    args = parser.parse_args()
    if min(args.max_samples, args.eval_stride, args.num_worker) < 0:
        parser.error('max_samples, eval_stride and num_worker must be nonnegative')

    seed_everything(args.seed)
    device = torch.device(args.device)
    models, info = zip(*(load_flow_model(path, args, device) for path in args.checkpoints))
    if models[0].voxel_bins != models[1].voxel_bins:
        parser.error('The two checkpoints must use the same voxel_bins for a shared input')
    args.voxel_bins = models[0].voxel_bins
    dataset = get_dataset(args, split=args.split)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=args.num_worker,
                        pin_memory=device.type == 'cuda')

    by_skip = {}
    for sample in islice(loader, args.max_samples or None):
        skip = str(int(sample['skip'][0]))
        group = by_skip.setdefault(skip, {'frames': 0, 'run1': defaultdict(list),
                                         'run2': defaultdict(list)})
        group['frames'] += 1
        sample = to_device(sample, device)
        target = sample['target']
        both_runs = [warp_inputs(model, sample) for model in models]
        shared0 = both_runs[0][1][0] & both_runs[1][1][0]
        shared1 = both_runs[0][1][1] & both_runs[1][1][1]
        weight0 = 1 - sample['time'].to(target).reshape(-1, 1, 1, 1)
        for label, ((warp0, warp1), (valid0, valid1)) in zip(LABELS, both_runs):
            blend = blend_warped_frames(warp0, warp1, valid0, valid1, weight0)
            values = {
                'warp0_psnr': psnr(warp0, target, shared0),
                'warp1_psnr': psnr(warp1, target, shared1),
                'blend_psnr': psnr(blend, target),
                'valid0_pct': float(valid0.float().mean()) * 100,
                'valid1_pct': float(valid1.float().mean()) * 100,
            }
            for metric, value in values.items():
                group[label][metric].append(value)

    for skip, group in by_skip.items():
        print(f"skip={skip} | frames={group['frames']}")
        for label in LABELS:
            for metric, samples in group[label].items():
                valid = [value for value in samples if value is not None]
                group[label][metric] = sum(valid) / len(valid) if valid else None
        first, second = group['run1'], group['run2']
        delta = group['run2_minus_run1'] = {}
        print(f"{'metric':<16}{'run1':>11}{'run2':>11}{'run2-run1':>12}")
        for metric, a in first.items():
            b = second[metric]
            delta[metric] = b - a if a is not None and b is not None else None
            cells = ['-' if value is None else f'{value:.4f}' for value in (a, b, delta[metric])]
            print(f'{metric:<16}{cells[0]:>11}{cells[1]:>11}{cells[2]:>12}')

    report = {
        **dict(zip(LABELS, info)),
        'dataset': args.dataset,
        'data_root': str(Path(args.data_root).expanduser().resolve()),
        'split': args.split,
        'eval_stride': args.eval_stride,
        'skip_bad_frames': args.skip_bad_frames,
        **padding_config(args),
        'partial': bool(args.max_samples and args.max_samples < len(dataset)),
        'by_skip': by_skip,
    }
    args.save_dir.mkdir(parents=True, exist_ok=True)
    output = args.save_dir / 'flow_comparison.json'
    output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'Saved comparison to {output}')


if __name__ == '__main__':
    main()
