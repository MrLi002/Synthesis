"""Interpolate a pair using three query-specific voxels, without a GT image."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from models.model import MyModel
from util.checkpoint import read_checkpoint, load_weights
from util.common import checkpoint_network_config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('image0','image1','voxel_0t','voxel_t0','voxel_t1','checkpoint'):
        p.add_argument('--'+name, required=True)
    p.add_argument('--output', default='output/interpolated.png')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--voxel_bins', type=int, default=None)
    p.add_argument('--warp_mode', choices=('legacy','consistent'), default=None)
    args = p.parse_args()
    checkpoint = read_checkpoint(args.checkpoint)
    # 网络结构（含 synth_head/occ_cues/flow_aux）从 checkpoint 读取，命令行只能覆盖 bins 和 warp_mode
    config = checkpoint_network_config(checkpoint)
    if args.voxel_bins is not None:
        config['voxel_bins'] = args.voxel_bins
    if args.warp_mode:
        config['warp_mode'] = args.warp_mode
    model = MyModel(**config).to(args.device).eval()
    load_weights(model, checkpoint)
    images = []
    for path in (args.image0, args.image1):
        with Image.open(path) as image:
            array = np.array(image.convert('RGB'))
        images.append(torch.from_numpy(array).permute(2,0,1).float()[None].to(args.device)/255)
    voxels = []
    for path in (args.voxel_0t, args.voxel_t0, args.voxel_t1):
        with np.load(path, allow_pickle=False) as data:
            array = np.array(data['data'], dtype=np.float32)
        if array.shape != (model.voxel_bins, *images[0].shape[-2:]):
            raise ValueError(f'{path}: voxel shape must be bins x H x W matching the images')
        voxels.append(torch.from_numpy(array)[None].to(args.device))
    if images[0].shape != images[1].shape:
        raise ValueError('Input image dimensions differ')
    with torch.no_grad():
        pred = model.interpolate(*images, *voxels)[0].cpu().permute(1,2,0).numpy()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.rint(pred.clip(0,1)*255).astype(np.uint8)).save(output)
    print(output.resolve())


if __name__ == '__main__':
    main()
