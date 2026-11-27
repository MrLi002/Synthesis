"""Compare two models' saved predictions on one scene and locate where the PSNR gap comes from.

Usage (predictions come from eval_model.sh ... --save_pred):
  python -m tools.compare_preds \
      --scene_dir /path/1_TEST/basket_08 \
      --pred_a eval/diag_master_basket08/predictions/1skip/basket_08 \
      --pred_b eval/diag_e3_basket08/predictions/1skip/basket_08 \
      --save_dir eval/compare_basket08

Reports:
  * mean per-frame PSNR of A and B after excluding a k-pixel image border
  * how much of B's extra squared error lies in the outer border band
  * the rows / columns with the largest extra error
  * the frames with the largest PSNR drop
  * heatmaps: mean extra error (B - A) and B's mean error
"""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from PIL import Image


def load(path):
    return np.asarray(Image.open(path).convert('RGB'), dtype=np.float64) / 255


def psnr(mse):
    return -10 * math.log10(max(float(mse), 1e-15))


def crop(x, k):
    return x if k == 0 else x[k:-k, k:-k]


def save_heatmap(array, path):
    """Linear map of a non-negative array to 0..255, saturating at its 99.9th percentile."""
    top = float(np.percentile(array, 99.9)) or 1.0
    Image.fromarray(np.rint(np.clip(array / top, 0, 1) * 255).astype(np.uint8)).save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scene_dir', required=True, help='scene folder that contains images/')
    parser.add_argument('--pred_a', required=True, help='reference model predictions (e.g. master)')
    parser.add_argument('--pred_b', required=True, help='model being diagnosed (e.g. E3)')
    parser.add_argument('--borders', type=int, nargs='+', default=[0, 1, 2, 4, 8, 16])
    parser.add_argument('--band', type=int, default=4, help='width of the border band for the error share')
    parser.add_argument('--top', type=int, default=8)
    parser.add_argument('--save_dir', default='eval/compare')
    args = parser.parse_args()

    images = sorted(p for p in (Path(args.scene_dir) / 'images').iterdir()
                    if p.suffix.lower() in ('.png', '.jpg', '.jpeg'))
    names = sorted(p.name for p in Path(args.pred_a).glob('*.png') if (Path(args.pred_b) / p.name).exists())
    if not names:
        raise SystemExit('No prediction file names shared by pred_a and pred_b')

    per_border = {k: ([], []) for k in args.borders}
    frames, sum_a, sum_b = [], None, None
    for name in names:
        target = int(name.split('-')[1])
        gt = load(images[target])
        err_a = ((load(Path(args.pred_a) / name) - gt) ** 2).mean(2)
        err_b = ((load(Path(args.pred_b) / name) - gt) ** 2).mean(2)
        sum_a = err_a if sum_a is None else sum_a + err_a
        sum_b = err_b if sum_b is None else sum_b + err_b
        for k in args.borders:
            per_border[k][0].append(psnr(crop(err_a, k).mean()))
            per_border[k][1].append(psnr(crop(err_b, k).mean()))
        frames.append((name, psnr(err_a.mean()), psnr(err_b.mean())))

    n = len(names)
    mean_a, mean_b = sum_a / n, sum_b / n
    extra = mean_b - mean_a
    h, w = extra.shape
    band = np.zeros_like(extra, dtype=bool)
    band[:args.band], band[-args.band:], band[:, :args.band], band[:, -args.band:] = True, True, True, True
    total_extra = float(extra.sum())
    row_extra, col_extra = extra.mean(1), extra.mean(0)

    result = {
        'frames': n,
        'image_size': [h, w],
        'psnr_excluding_border': {
            str(k): {'A': float(np.mean(a)), 'B': float(np.mean(b)), 'B_minus_A': float(np.mean(b) - np.mean(a))}
            for k, (a, b) in per_border.items()},
        'border_band_px': args.band,
        'border_band_pixel_fraction': float(band.mean()),
        'share_of_extra_error_in_band': float(extra[band].sum() / total_extra) if total_extra > 0 else None,
        'worst_rows': [[int(i), float(row_extra[i])] for i in np.argsort(row_extra)[::-1][:args.top]],
        'worst_cols': [[int(i), float(col_extra[i])] for i in np.argsort(col_extra)[::-1][:args.top]],
        'worst_frames': [[name, a, b, b - a] for name, a, b in sorted(frames, key=lambda f: f[2] - f[1])[:args.top]],
    }
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    save_heatmap(np.clip(extra, 0, None), save_dir / 'extra_error_B_minus_A.png')
    save_heatmap(mean_b, save_dir / 'mean_error_B.png')
    save_heatmap(mean_a, save_dir / 'mean_error_A.png')
    (save_dir / 'compare.json').write_text(json.dumps(result, indent=2, ensure_ascii=False))

    print(f'{n} frames, image {h}x{w}')
    print('PSNR excluding a k-pixel border (mean per frame):')
    for k, value in result['psnr_excluding_border'].items():
        print(f"  k={k:>2}: A={value['A']:.4f}  B={value['B']:.4f}  B-A={value['B_minus_A']:+.4f}")
    share = result['share_of_extra_error_in_band']
    print(f"outer {args.band}px band = {100 * result['border_band_pixel_fraction']:.2f}% of pixels, "
          f"holds {'n/a' if share is None else f'{100 * share:.1f}%'} of B's extra squared error")
    print('worst rows  [index, extra mse]:', [[i, f'{v:.2e}'] for i, v in result['worst_rows']])
    print('worst cols  [index, extra mse]:', [[i, f'{v:.2e}'] for i, v in result['worst_cols']])
    print('worst frames [name, A, B, B-A]:')
    for name, a, b, d in result['worst_frames']:
        print(f'  {name}  {a:.2f}  {b:.2f}  {d:+.2f}')
    print(f'Saved heatmaps and compare.json to {save_dir}')


if __name__ == '__main__':
    main()
