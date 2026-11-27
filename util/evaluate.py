"""Per-frame RGB float PSNR/SSIM with explicit protocol and optional outputs."""
from collections import defaultdict
from pathlib import Path
import math
import numpy as np
import torch
from PIL import Image
from .common import to_device


def empty_totals():
    return {'psnr': 0.0, 'ssim': 0.0, 'count': 0}


def mean_metrics(totals, calculate_ssim):
    count = totals['count']
    metrics = {'count': count, 'psnr': totals['psnr'] / count}
    if calculate_ssim:
        metrics['ssim'] = totals['ssim'] / count
    return metrics


def print_metrics(label, totals, calculate_ssim):
    metrics = mean_metrics(totals, calculate_ssim)
    message = f"{label} | frames={metrics['count']} | PSNR={metrics['psnr']:.4f} dB"
    if calculate_ssim:
        message += f" | SSIM={metrics['ssim']:.6f}"
    print(message, flush=True)


@torch.no_grad()
def evaluate(model, loader, device, save_dir=None, max_samples=0, calculate_ssim=True, *, scene_counts=None):
    from skimage.metrics import structural_similarity
    previous_stage, previous_training = model.stage, model.training
    model.stage = 'joint'
    model.eval()
    totals = defaultdict(empty_totals)
    scene_totals = defaultdict(lambda: defaultdict(empty_totals))
    skip_counts = defaultdict(int)
    if scene_counts is not None:
        for (skip, _), frames in scene_counts.items():
            skip_counts[skip] += frames
    count = 0
    try:
        for sample in loader:
            sample = to_device(sample, device)
            pred = model.interpolate(sample['image_input0'], sample['image_input1'],
                                     sample['event_input_0t'], sample['event_input_t0'], sample['event_input_t1'])
            for i in range(pred.shape[0]):
                result = pred[i].float().clamp(0,1).cpu().permute(1,2,0).numpy()
                gt = sample['target'][i].float().cpu().permute(1,2,0).numpy()
                mse = float(np.mean((result-gt)**2))
                psnr = -10*math.log10(max(mse, 1e-15))
                ssim = 0.0
                if calculate_ssim:
                    win = min(7, min(gt.shape[:2]))
                    win = win if win % 2 else win-1
                    if win < 3:
                        raise ValueError('SSIM requires images at least 3x3')
                    ssim = float(structural_similarity(gt, result, data_range=1.0, channel_axis=2, win_size=win))
                key = str(int(sample['skip'][i]))
                scene = sample['scene'][i] if scene_counts is not None or save_dir is not None else None
                groups = [totals[key]]
                if scene_counts is not None:
                    groups.append(scene_totals[key][scene])
                for group in groups:
                    group['psnr'] += psnr
                    group['ssim'] += ssim
                    group['count'] += 1
                count += 1
                if save_dir is not None:
                    dest = Path(save_dir)/f'{key}skip'/scene
                    dest.mkdir(parents=True, exist_ok=True)
                    name = f"{int(sample['start_index'][i]):06d}-{int(sample['target_index'][i]):06d}-{int(sample['end_index'][i]):06d}.png"
                    Image.fromarray(np.rint(result*255).astype(np.uint8)).save(dest/name)
                if scene_counts is not None:
                    scene_stats = scene_totals[key][scene]
                    if scene_stats['count'] == scene_counts[key, scene]:
                        print_metrics(f'Skip {key} | scene={scene}', scene_stats, calculate_ssim)
                    if totals[key]['count'] == skip_counts[key]:
                        print_metrics(f'Skip {key} | all scenes', totals[key], calculate_ssim)
                if max_samples and count >= max_samples:
                    break
            if max_samples and count >= max_samples:
                break
    finally:
        model.stage = previous_stage
        model.train(previous_training)
    if not count:
        raise ValueError('Evaluation dataset is empty')
    by_skip = {key: mean_metrics(v, calculate_ssim) for key, v in totals.items()}
    result = {'count':count, 'psnr':sum(v['psnr'] for v in totals.values())/count,
              'by_skip':by_skip,
              'protocol':'mean per-frame RGB float [0,1]; all intermediate GTs; SSIM skimage default local window'}
    if calculate_ssim:
        result['ssim'] = sum(v['ssim'] for v in totals.values())/count
    if scene_counts is not None:
        result['by_scene'] = {
            skip: {scene: mean_metrics(stats, calculate_ssim) for scene, stats in scenes.items()}
            for skip, scenes in scene_totals.items()
        }
    return result
