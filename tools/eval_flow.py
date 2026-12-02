"""Evaluate stage-one flow with fixed-region PSNR and sampling coverage."""
import argparse
import json
import math
from collections import defaultdict
from itertools import islice
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from datasets import get_dataset
from models.model import MyModel, blend_warped_frames
from models.warp import backward_warp
from util.checkpoint import read_checkpoint, load_weights
from util.common import NETWORK_DEFAULTS, add_data_arguments, checkpoint_network_config, network_config, to_device

IMAGE_KEYS = ('image_input0', 'image_input1')
BATCH_KEYS = (*IMAGE_KEYS, 'event_input_0t', 'event_input_t0', 'event_input_t1', 'target')


def diagnostic_parser(description, default_dir):
    parser = argparse.ArgumentParser(description=description)
    add_data_arguments(parser)
    parser.set_defaults(**{key: None for key in NETWORK_DEFAULTS})
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--split', choices=('val', 'test'), default='test')
    parser.add_argument('--motion_tau', type=float, default=0.05,
                        help='RGB mean difference threshold against both unwarped endpoints')
    parser.add_argument('--max_samples', type=int, default=0, help='0 uses the complete split')
    parser.add_argument('--save_dir', default=default_dir)
    return parser


def load_diagnostic(args):
    if not 0 <= args.motion_tau <= 1 or args.max_samples < 0:
        raise ValueError('motion_tau must be in [0, 1] and max_samples must be nonnegative')
    checkpoint = read_checkpoint(args.checkpoint)
    for key, value in checkpoint_network_config(checkpoint).items():
        if key in NETWORK_DEFAULTS and getattr(args, key) is None:
            setattr(args, key, value)
    model = MyModel(**network_config(args)).to(args.device).eval()
    load_weights(model, checkpoint)
    loader = DataLoader(get_dataset(args, split=args.split), batch_size=1,
                        shuffle=False, num_workers=args.num_worker)
    return model, checkpoint, loader


def flow_samples(args, loader):
    limit = args.max_samples or None
    for sample in islice(loader, limit):
        skip = str(int(sample['skip'][0]))
        sample = to_device(sample, args.device)
        h, w = (size - size % 8 for size in sample['image_input0'].shape[-2:])
        if min(h, w) < 16:
            raise ValueError('Flow diagnostics need at least 16 pixels per dimension after cropping')
        batch = {key: sample[key][..., :h, :w] for key in BATCH_KEYS}
        diff0 = (batch['target'] - batch['image_input0']).abs().mean(1, keepdim=True)
        diff1 = (batch['target'] - batch['image_input1']).abs().mean(1, keepdim=True)
        moving = (diff0 > args.motion_tau) & (diff1 > args.motion_tau)
        yield skip, batch, {'all': torch.ones_like(moving), 'moving': moving}


def load_raft(device):
    from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

    weights = Raft_Large_Weights.DEFAULT
    return raft_large(weights=weights, progress=True).to(device).eval(), weights.transforms()


def raft_flows(batch, raft, transforms):
    target = batch['target']
    if min(target.shape[-2:]) < 128:
        raise ValueError('torchvision RAFT requires at least 128 pixels per dimension after cropping')
    flows = []
    for key in IMAGE_KEYS:
        target_input, endpoint_input = transforms(target, batch[key])
        flows.append(raft(target_input, endpoint_input)[-1])
    return flows


def mean(values):
    return sum(values) / len(values) if values else None


def psnr(error, region):
    count = int(region.sum())
    if not count:
        return None
    mse = float(error.masked_select(region.bool()).mean())
    return -10 * math.log10(max(mse, 1e-15))


def warped_predictions(batch, flow0, flow1):
    target = batch['target']
    w0, m0 = backward_warp(batch['image_input0'], flow0, return_mask=True)
    w1, m1 = backward_warp(batch['image_input1'], flow1, return_mask=True)
    valid0, valid1 = m0.bool(), m1.bool()
    available = valid0 | valid1
    error0 = (w0 - target).square().mean(1, keepdim=True)
    error1 = (w1 - target).square().mean(1, keepdim=True)
    choose_left = valid0 & (~valid1 | (error0 <= error1))
    best = torch.where(choose_left, w0, w1)
    average = blend_warped_frames(w0, w1, valid0, valid1, 0.5)
    return {'warp0': (w0, valid0), 'warp1': (w1, valid1),
            'avg': (average, available), 'best_pixel': (best, available)}


def save_report(args, filename, result):
    result.update(checkpoint=str(Path(args.checkpoint).resolve()), dataset=args.dataset,
                  split=args.split, motion_tau=args.motion_tau, **network_config(args))
    output = Path(args.save_dir)
    output.mkdir(parents=True, exist_ok=True)
    path = output / filename
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f'Saved {path}')


@torch.no_grad()
def main():
    parser = diagnostic_parser(__doc__, 'eval/flow')
    parser.add_argument('--raft', action='store_true', help='also report EPE against an image-only RAFT estimate')
    args = parser.parse_args()
    model, _, loader = load_diagnostic(args)
    raft = load_raft(args.device) if args.raft else None

    scores = defaultdict(lambda: defaultdict(list))
    coverage = defaultdict(lambda: [0, 0])
    counts = defaultdict(int)
    epe = defaultdict(list)
    for skip, batch, regions in flow_samples(args, loader):
        flows = model.flownet(batch)
        flow0, flow1 = flows['flow_t0_dict'][0], flows['flow_t1_dict'][0]
        predictions = warped_predictions(batch, flow0, flow1)
        errors = {name: ((pred.clamp(0, 1) - batch['target']).square().mean(1, keepdim=True), valid)
                  for name, (pred, valid) in predictions.items()}
        if raft is not None:
            ref0, ref1 = raft_flows(batch, *raft)
            endpoint_error = ((flow0 - ref0).norm(dim=1, keepdim=True) +
                              (flow1 - ref1).norm(dim=1, keepdim=True)) * 0.5
        for group in ('overall', skip):
            counts[group] += 1
            for region_name, region in regions.items():
                pixels = int(region.sum())
                if not pixels:
                    continue
                for quantity, (error, valid) in errors.items():
                    support = valid & region
                    key = group, region_name, quantity
                    scores['warp_psnr'][key].append(psnr(error, region))
                    valid_score = psnr(error, support)
                    if valid_score is not None:
                        scores['valid_warp_psnr'][key].append(valid_score)
                    coverage[key][0] += int(support.sum())
                    coverage[key][1] += pixels
                if raft is not None:
                    epe[group, region_name].append(float(endpoint_error[region].mean()))

    quantities = ('warp0', 'warp1', 'avg', 'best_pixel')
    region_names = ('all', 'moving')
    result = {'samples': counts['overall'], 'samples_by_skip': {k: v for k, v in counts.items() if k != 'overall'}}
    for field in ('warp_psnr', 'valid_warp_psnr', 'valid_coverage'):
        result[field] = {}
        for group in counts:
            result[field][group] = {}
            for region in region_names:
                result[field][group][region] = {}
                for quantity in quantities:
                    key = group, region, quantity
                    if field == 'valid_coverage':
                        valid, total = coverage[key]
                        value = valid / total if total else None
                    else:
                        value = mean(scores[field][key])
                    result[field][group][region][quantity] = value
    if raft is not None:
        result['epe_vs_raft_px'] = {group: {r: mean(epe[group, r]) for r in region_names} for group in counts}
    save_report(args, 'flow_metrics.json', result)


if __name__ == '__main__':
    main()
