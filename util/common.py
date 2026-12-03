import random
import numpy as np
import torch


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def to_device(batch, device):
    return {key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()}


def add_data_arguments(parser):
    parser.add_argument('--dataset', choices=('bsergb','gopro','hsergb'), default='bsergb')
    parser.add_argument('--data_root', required=True, help='Dataset root, explicit split folder, or scene folder')
    parser.add_argument('--skips', nargs='+', type=int, help='Skipped GT counts, so frame interval = skip+1')
    parser.add_argument('--voxel_bins', type=int, default=16)
    parser.add_argument('--crop_size', type=int, default=256)
    parser.add_argument('--num_worker', type=int, default=8)
    parser.add_argument('--coordinate_scale', type=float, default=None,
                        help='Raw x/y divisor; default BS-ERGB=32, GoPro=1, HS-ERGB=1; already decoded coordinates use 1')
    parser.add_argument('--image_fps', type=float, default=240.0)
    parser.add_argument('--time_origin', type=float, default=0.0)
    parser.add_argument('--eval_stride', type=int, default=0, help='0 uses disjoint frame intervals as CBMNet; positive uses fixed start stride')
    parser.add_argument('--skip_bad_frames', choices=('none', 'train', 'all'), default='none',
                        help='BS-ERGB: exclude windows touching OF-AF-listed frames')
    parser.add_argument('--hsergb_val_scenes', nargs='+', default=None, metavar='GROUP/SCENE',
                        help='HS-ERGB: training scenes held out as the val split and removed from train, '
                             'e.g. close/waving_arms far/lake_09; pass the same list to training and evaluation')
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--warp_mode', choices=('legacy','consistent'), default='legacy',
                        help='legacy preserves official weight conventions; consistent changes FlowNet sampling alignment')
    parser.add_argument('--synth_head', choices=('direct', 'blend'), default='direct',
                        help='direct: regress the image (original); blend: occlusion-aware blend of two warps + residual')
    parser.add_argument('--occ_cues', action='store_true',
                        help='Inject validity, warp-disagreement and event-density cues into the synthesis queries')
    parser.add_argument('--flow_aux', action='store_true',
                        help='Inject FlowNet anchor features, correlation peaks and fusion masks into the synthesis queries')


# 网络结构相关的配置；旧 checkpoint 缺少的键按默认值补齐（即原始模型）
NETWORK_DEFAULTS = {'voxel_bins': 16, 'warp_mode': 'legacy', 'synth_head': 'direct',
                    'occ_cues': False, 'flow_aux': False}


def network_config(args):
    return {key: getattr(args, key) for key in NETWORK_DEFAULTS}


def checkpoint_network_config(checkpoint):
    stored = checkpoint.get('network_config', {}) if isinstance(checkpoint, dict) else {}
    return {**NETWORK_DEFAULTS, **(stored or {})}


def add_padding_arguments(parser):
    """Test-time padding options; they change neither training nor the stored network config."""
    parser.add_argument('--pad_mode', choices=('zeros', 'replicate'), default='zeros',
                        help='image content of the padding to a multiple of 64: zeros (original) or replicate the edge')
    parser.add_argument('--ignore_padding_validity', action='store_true',
                        help='treat the padding as ordinary image content instead of an invalid warp source')


def padding_config(args):
    return {'pad_mode': args.pad_mode, 'padding_validity': not args.ignore_padding_validity}
