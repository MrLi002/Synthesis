"""Warp agreement, sampling validity, and blend residual diagnostics.

Disagreement is measured only where both warped samples are inside the original
image. With identical frozen flow weights, variants use the same regions.
"""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from PIL import Image
from datasets import get_dataset
from models.model import MyModel
from util.checkpoint import read_checkpoint, load_weights
from util.common import (NETWORK_DEFAULTS, add_data_arguments, add_padding_arguments, checkpoint_network_config,
                         network_config, padding_config, to_device)

KEYS = ('image_input0', 'image_input1', 'event_input_0t', 'event_input_t0', 'event_input_t1')


def to_png(array, path):
    Image.fromarray(np.rint(np.clip(array, 0, 1) * 255).astype(np.uint8)).save(path)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    add_padding_arguments(parser)
    parser.set_defaults(**{key: None for key in NETWORK_DEFAULTS})
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--split', choices=('val', 'test'), default='test')
    parser.add_argument('--save_dir', default='eval/analysis')
    parser.add_argument('--tau', type=float, default=0.1, help='RGB disagreement threshold where both warps are valid')
    parser.add_argument('--min_pixels', type=int, default=64, help='skip a region with fewer pixels in a frame')
    parser.add_argument('--max_samples', type=int, default=0, help='0 analyzes the complete split')
    parser.add_argument('--save_images', type=int, default=20, help='save mask/residual/region PNGs for the first N samples')
    args = parser.parse_args()
    if not 0 <= args.tau <= 1 or args.min_pixels < 1 or args.max_samples < 0 or args.save_images < 0:
        parser.error('tau must be in [0, 1], min_pixels positive, and sample/image limits non-negative')
    checkpoint = read_checkpoint(args.checkpoint)
    config = checkpoint_network_config(checkpoint)
    for key in NETWORK_DEFAULTS:
        if getattr(args, key) is None:
            setattr(args, key, config[key])
    device = torch.device(args.device)
    model = MyModel(**network_config(args)).to(device).eval()
    load_weights(model, checkpoint)
    model.set_padding(**padding_config(args))
    loader = DataLoader(get_dataset(args, split=args.split), batch_size=1, shuffle=False,
                        num_workers=args.num_worker)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    region_names = ('both_valid_agree', 'both_valid_disagree', 'only_left_valid', 'only_right_valid', 'neither_valid')
    psnr = {name: [] for name in ('all', *region_names)}
    fractions = {name: [] for name in region_names}
    for index, sample in enumerate(loader):
        if args.max_samples and index >= args.max_samples:
            break
        sample = to_device(sample, device)
        h, w = sample['image_input0'].shape[-2:]
        batch = model.interpolation_batch(*(sample[key] for key in KEYS))
        out = model(batch)
        pred = out['interp_out'][0][..., :h, :w].clamp(0, 1)
        flows = out['flow_out']
        w0, valid0 = model.bwarp(batch['image_input0'], flows['flow_t0_dict'][0], return_mask=True,
                                 source_validity=batch.get('source_validity'))
        w1, valid1 = model.bwarp(batch['image_input1'], flows['flow_t1_dict'][0], return_mask=True,
                                 source_validity=batch.get('source_validity'))
        valid0, valid1 = valid0[..., :h, :w].bool(), valid1[..., :h, :w].bool()
        both_valid = valid0 & valid1
        disagreement = (w0[..., :h, :w] - w1[..., :h, :w]).abs().mean(1, keepdim=True) > args.tau
        regions = dict(zip(region_names, (
            both_valid & ~disagreement, both_valid & disagreement,
            valid0 & ~valid1, valid1 & ~valid0, ~(valid0 | valid1),
        )))
        error = (pred - sample['target']).square().mean(1, keepdim=True)
        for name, region in {'all': torch.ones_like(both_valid), **regions}.items():
            count = int(region.sum())
            if name != 'all':
                fractions[name].append(count / region.numel())
            if count >= args.min_pixels or name == 'all':
                mse = float((error * region).sum()) / count
                psnr[name].append(-10 * math.log10(max(mse, 1e-15)))
        if index < args.save_images:
            start, target, end = (int(sample[key][0]) for key in ('start_index', 'target_index', 'end_index'))
            stem = f"{sample['scene'][0]}_{start:06d}-{target:06d}-{end:06d}_skip{int(sample['skip'][0])}"
            for name in ('both_valid_disagree', 'only_left_valid', 'only_right_valid', 'neither_valid'):
                to_png(regions[name][0, 0].float().cpu().numpy(), save_dir / f'{stem}_{name}.png')
            details = out.get('synth_details') or {}
            if 'mask' in details:
                # The learned mask determines the blend where both warps are valid.
                to_png(details['mask'][0][0, 0, :h, :w].cpu().numpy(), save_dir / f'{stem}_mask.png')
                to_png(4 * details['residual'][0][0, :, :h, :w].abs().mean(0).cpu().numpy(),
                       save_dir / f'{stem}_residual_x4.png')
    result = {name: {'psnr': float(np.mean(values)) if values else None, 'frames': len(values)}
              for name, values in psnr.items()}
    result.update(mean_region_fraction={name: float(np.mean(values)) if values else None
                                        for name, values in fractions.items()}, tau=args.tau,
                  checkpoint=str(Path(args.checkpoint).resolve()), **network_config(args),
                  **padding_config(args))
    (save_dir / 'warp_region_metrics.json').write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
