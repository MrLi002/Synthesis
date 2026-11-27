"""Evaluate CBMNet-Large on BS-ERGB or synthetic-event GoPro."""
import argparse
from pathlib import Path
import json
import torch
from torch.utils.data import DataLoader
from datasets import get_dataset
from models.model import MyModel
from util.common import (NETWORK_DEFAULTS, add_data_arguments, add_padding_arguments, checkpoint_network_config,
                         network_config, padding_config, seed_everything)
from util.checkpoint import read_checkpoint, load_weights
from util.evaluate import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    add_padding_arguments(parser)
    # 未在命令行指定的网络选项一律从 checkpoint 读取
    parser.set_defaults(**{key: None for key in NETWORK_DEFAULTS})
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--save_dir', default='eval/cbmnet_large')
    parser.add_argument('--save_pred', action='store_true')
    parser.add_argument('--split', choices=('val','test'), default='test')
    parser.add_argument('--max_samples', type=int, default=0, help='0 evaluates the complete split')
    args = parser.parse_args()
    if args.eval_stride < 0 or args.max_samples < 0:
        parser.error('eval_stride and max_samples cannot be negative')
    checkpoint = read_checkpoint(args.checkpoint)
    config = checkpoint_network_config(checkpoint)
    for key in NETWORK_DEFAULTS:
        if getattr(args, key) is None:
            setattr(args, key, config[key])
    seed_everything(args.seed)
    model = MyModel(**network_config(args)).to(args.device)
    dropped = load_weights(model, checkpoint)
    model.set_padding(**padding_config(args))
    print(f'Loaded CBMNet-Large; {network_config(args)}; padding {padding_config(args)}; '
          f'removed {len(dropped)} unused source entries', flush=True)
    dataset = get_dataset(args, split=args.split)

    # Keep scene order within each skip and use the existing sample windows.
    skip_order = {skip: position for position, skip in enumerate(dataset.skips)}
    group_order = sorted(range(len(dataset.groups)), key=lambda index: skip_order[dataset.groups[index][1]])
    sample_indices = []
    scene_counts = {}
    for index in group_order:
        scene_index, skip, _ = dataset.groups[index]
        start, stop = dataset.cumulative[index:index + 2]
        sample_indices.extend(range(start, stop))
        scene_counts[str(skip), dataset.scenes[scene_index].name] = stop - start

    loader = DataLoader(dataset, batch_size=1, sampler=sample_indices, num_workers=args.num_worker,
                        pin_memory=torch.device(args.device).type == 'cuda')
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    metrics = evaluate(model, loader, torch.device(args.device),
                       save_dir/'predictions' if args.save_pred else None, args.max_samples,
                       scene_counts=scene_counts)
    metrics.update(dataset=args.dataset, split=args.split, checkpoint=str(Path(args.checkpoint).resolve()),
                   **network_config(args), **padding_config(args), eval_stride=args.eval_stride,
                   skip_bad_frames=args.skip_bad_frames, dropped_windows=dataset.dropped_windows,
                   dropped_frames=dataset.dropped_samples,
                   partial=bool(args.max_samples and metrics['count'] < len(dataset)))
    metrics_path = save_dir/'metrics.json'
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    label = 'Overall (partial)' if metrics['partial'] else 'Overall'
    print(f"{label} | frames={metrics['count']} | PSNR={metrics['psnr']:.4f} dB | SSIM={metrics['ssim']:.6f}", flush=True)
    print(f'Saved metrics to {metrics_path}', flush=True)


if __name__ == '__main__':
    main()
