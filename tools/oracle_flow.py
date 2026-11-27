"""Oracle-flow headroom diagnostic (no training).

Replaces the FlowNet flows with pseudo ground-truth flows that RAFT computes from
the ground-truth middle frame I_t to each endpoint, and measures how much better
the warps and the final interpolation become. The oracle sees I_t, so it is an
upper-bound reference for flow quality, not a method.

Reported per frame and averaged (PSNR in dB, RGB in [0, 1]):
  warp0 / warp1   backward warp of I0 / I1 alone
  avg             (W0 + W1) / 2 over pixels where both warps are valid
  best_pixel      per pixel, the warp closer to the ground truth (oracle blend)
  final           the synthesis network's output when fed these flows
and the end-point error of the FlowNet flows against the RAFT flows.

Run from the repository root on the feature/synthesis-improvements branch:
  python -m tools.oracle_flow --dataset bsergb --data_root /path/1_TEST \
      --checkpoint train/bsergb_large/last.pth --skips 1 3 --max_samples 300
torchvision downloads the RAFT weights on first use.
"""
import argparse
import json
import math
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from datasets import get_dataset
from models.model import MyModel
from models.warp import backward_warp
from util.checkpoint import read_checkpoint, load_weights
from util.common import NETWORK_DEFAULTS, add_data_arguments, checkpoint_network_config, network_config, to_device

KEYS = ('image_input0', 'image_input1', 'event_input_0t', 'event_input_t0', 'event_input_t1', 'target')
QUANTITIES = ('warp0', 'warp1', 'avg', 'best_pixel', 'final')


def psnr(pred, target, mask=None):
    error = (pred.clamp(0, 1) - target).square().mean(1, keepdim=True)
    if mask is not None:
        count = float(mask.sum())
        if count == 0:
            return None
        mse = float((error * mask).sum()) / count
    else:
        mse = float(error.mean())
    return -10 * math.log10(max(mse, 1e-15))


def load_raft(device):
    from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
    weights = Raft_Large_Weights.DEFAULT
    return raft_large(weights=weights, progress=True).to(device).eval(), weights.transforms()


def evaluate_flows(model, batch, flow_out, v0, v1):
    target = batch['target']
    w0, m0 = backward_warp(batch['image_input0'], v0, return_mask=True)
    w1, m1 = backward_warp(batch['image_input1'], v1, return_mask=True)
    both = m0 * m1
    closer0 = ((w0 - target).abs().mean(1, keepdim=True) <= (w1 - target).abs().mean(1, keepdim=True)).float()
    # 两侧都有效时取更接近 GT 的一侧；只有一侧有效时取有效的一侧
    pick0 = torch.where(both.bool(), closer0, m0)
    best = pick0 * w0 + (1 - pick0) * w1
    outputs, _ = model.synthesis(batch, {**flow_out, 'flow_t0_dict': [v0], 'flow_t1_dict': [v1]})
    return {'warp0': psnr(w0, target, m0), 'warp1': psnr(w1, target, m1),
            'avg': psnr((w0 + w1) / 2, target, both), 'best_pixel': psnr(best, target),
            'final': psnr(outputs[0], target)}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_data_arguments(parser)
    parser.set_defaults(**{key: None for key in NETWORK_DEFAULTS})
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--split', choices=('val', 'test'), default='test')
    parser.add_argument('--motion_tau', type=float, default=0.05,
                        help='moving pixels: |I_t - I_0| and |I_t - I_1| both exceed this (RGB mean)')
    parser.add_argument('--max_samples', type=int, default=300, help='0 uses the complete split')
    parser.add_argument('--save_dir', default='eval/oracle_flow')
    args = parser.parse_args()
    checkpoint = read_checkpoint(args.checkpoint)
    config = checkpoint_network_config(checkpoint)
    for key in NETWORK_DEFAULTS:
        if getattr(args, key) is None:
            setattr(args, key, config[key])
    device = torch.device(args.device)
    model = MyModel(**network_config(args)).to(device).eval()
    load_weights(model, checkpoint)
    if model.flow_aux:
        print('Note: --flow_aux hints still come from FlowNet when oracle flows are injected.')
    raft, raft_transforms = load_raft(device)
    loader = DataLoader(get_dataset(args, split=args.split), batch_size=1, shuffle=False,
                        num_workers=args.num_worker)

    values = {source: {q: [] for q in QUANTITIES} for source in ('flownet', 'oracle')}
    values['by_skip'] = {}
    epe = {'all': [], 'moving': []}
    samples = 0
    for index, sample in enumerate(loader):
        if args.max_samples and index >= args.max_samples:
            break
        sample = to_device(sample, device)
        # 裁到 8 的倍数：FlowNet 和 RAFT 都要求，且无需补零（BS-ERGB 970×625 → 968×624）
        h, w = (s - s % 8 for s in sample['image_input0'].shape[-2:])
        batch = {key: sample[key][..., :h, :w] for key in KEYS}
        flow_out = model.flownet(batch, return_aux=model.flow_aux)
        v0_model, v1_model = flow_out['flow_t0_dict'][0], flow_out['flow_t1_dict'][0]
        # RAFT(I_t, I_k)：I_t(p) 对应 I_k(p + V(p))，与反向变形 W_k(p) = I_k(p + V_t→k(p)) 的约定一致
        target_in, i0_in = raft_transforms(batch['target'], batch['image_input0'])
        _, i1_in = raft_transforms(batch['target'], batch['image_input1'])
        v0_oracle = raft(target_in, i0_in)[-1]
        v1_oracle = raft(target_in, i1_in)[-1]

        results = {'flownet': evaluate_flows(model, batch, flow_out, v0_model, v1_model),
                   'oracle': evaluate_flows(model, batch, flow_out, v0_oracle, v1_oracle)}
        skip = str(int(sample['skip'][0]))
        per_skip = values['by_skip'].setdefault(skip, {'flownet_final': [], 'oracle_final': []})
        per_skip['flownet_final'].append(results['flownet']['final'])
        per_skip['oracle_final'].append(results['oracle']['final'])
        for source, quantities in results.items():
            for name, value in quantities.items():
                if value is not None:
                    values[source][name].append(value)

        moving = (((batch['target'] - batch['image_input0']).abs().mean(1, keepdim=True) > args.motion_tau) &
                  ((batch['target'] - batch['image_input1']).abs().mean(1, keepdim=True) > args.motion_tau)).float()
        error = 0.5 * ((v0_model - v0_oracle).norm(dim=1, keepdim=True) +
                       (v1_model - v1_oracle).norm(dim=1, keepdim=True))
        epe['all'].append(float(error.mean()))
        if moving.sum() > 0:
            epe['moving'].append(float((error * moving).sum() / moving.sum()))
        samples += 1

    mean = lambda xs: (sum(xs) / len(xs)) if xs else None
    result = {'samples': samples, 'checkpoint': str(Path(args.checkpoint).resolve()), **network_config(args)}
    for source in ('flownet', 'oracle'):
        result[source] = {q: mean(v) for q, v in values[source].items()}
    result['gain_oracle_minus_flownet'] = {q: (result['oracle'][q] - result['flownet'][q])
                                           if None not in (result['oracle'][q], result['flownet'][q]) else None
                                           for q in QUANTITIES}
    result['final_by_skip'] = {skip: {k: mean(v) for k, v in d.items()} for skip, d in values['by_skip'].items()}
    result['epe_flownet_vs_raft_px'] = {k: mean(v) for k, v in epe.items()}
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / 'oracle_flow.json').write_text(json.dumps(result, indent=2, ensure_ascii=False))

    print(f'samples={samples}')
    print('quantity'.ljust(12) + 'FlowNet'.rjust(10) + 'oracle'.rjust(10) + 'gain'.rjust(10))
    for q in QUANTITIES:
        f, o, g = result['flownet'][q], result['oracle'][q], result['gain_oracle_minus_flownet'][q]
        fmt = lambda x: f'{x:.3f}' if x is not None else '-'
        print(q.ljust(12) + fmt(f).rjust(10) + fmt(o).rjust(10) + fmt(g).rjust(10))
    for skip, d in sorted(result['final_by_skip'].items()):
        print(f'skip {skip}: final FlowNet {d["flownet_final"]:.3f}  oracle {d["oracle_final"]:.3f}')
    print('EPE FlowNet vs RAFT (px): ' + ', '.join(f'{k}={v:.3f}' for k, v in result['epe_flownet_vs_raft_px'].items()
                                                if v is not None))


if __name__ == '__main__':
    main()
