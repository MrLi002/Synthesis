"""Shared scene indexing, aligned cropping and online three-voxel construction."""
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from util.events import load_events, make_voxels


@dataclass
class Scene:
    name: str
    images: list
    events: list
    boundaries: np.ndarray


def image_files(folder):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in ('.png', '.jpg', '.jpeg'))


def discover_scenes(root, image_folder, event_folder, boundary_builder):
    root = Path(root).expanduser().resolve()
    candidates = [root] if (root/image_folder).is_dir() else sorted(p for p in root.iterdir() if p.is_dir())
    result = []
    for scene in candidates:
        if not (scene/image_folder).is_dir():
            continue
        images = image_files(scene/image_folder)
        events = sorted((scene/event_folder).glob('*.npz'))
        if len(images) < 3:
            continue
        boundaries = boundary_builder(scene, images, events)
        result.append(Scene(scene.name, images, events, boundaries))
    if not result:
        raise ValueError(f'No scenes with at least 3 images found under {root}')
    return result


class InterpolationDataset(Dataset):
    def __init__(self, scenes, skips, training, crop_size=256, voxel_bins=16,
                 coordinate_scale=1.0, seed=1234, all_targets=False, eval_stride=0, bad_frames=None):
        self.scenes = scenes
        self.training = training
        self.crop_size = crop_size
        self.voxel_bins = voxel_bins
        self.coordinate_scale = coordinate_scale
        self.seed, self.epoch = seed, 0
        self.skips = tuple(int(s) for s in skips)
        if not self.skips or min(self.skips) < 1 or len(set(self.skips)) != len(self.skips):
            raise ValueError('skips must be unique positive skipped-frame counts')
        self.all_targets = all_targets or not training
        self.groups, self.cumulative = [], [0]
        bad_frames = bad_frames or {}
        self.dropped_windows = 0
        self.dropped_samples = 0
        for scene_idx, scene in enumerate(scenes):
            excluded = set(bad_frames.get(scene.name, ()))
            for skip in self.skips:
                gap = skip + 1
                stride = 1 if training else (eval_stride or gap)
                starts = range(0, len(scene.images)-gap, stride)
                targets_per_window = skip if self.all_targets else 1
                if excluded:
                    kept = [s for s in starts if excluded.isdisjoint(range(s, s + gap + 1))]
                    dropped = len(starts) - len(kept)
                    self.dropped_windows += dropped
                    self.dropped_samples += dropped * targets_per_window
                    starts = kept
                count = len(starts) * targets_per_window
                if count:
                    self.groups.append((scene_idx, skip, starts))
                    self.cumulative.append(self.cumulative[-1]+count)
        if not self.groups:
            raise ValueError('No valid frame windows; reduce skips or check the image folders')

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return self.cumulative[-1]

    def __getitem__(self, index):
        if index < 0 or index >= len(self):
            raise IndexError(index)
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, int(index)]))
        group = bisect_right(self.cumulative, index)-1
        scene_idx, skip, starts = self.groups[group]
        local = index-self.cumulative[group]
        target_count = skip if self.all_targets else 1
        start = starts[local//target_count]
        offset = local % target_count+1 if self.all_targets else int(rng.integers(1, skip+1))
        middle, end = start+offset, start+skip+1
        scene = self.scenes[scene_idx]
        images = [np.asarray(Image.open(scene.images[i]).convert('RGB')).copy() for i in (start, middle, end)]
        if len({im.shape for im in images}) != 1:
            raise ValueError(f'{scene.name}: inconsistent image dimensions')
        h, w = images[0].shape[:2]
        # Each event file spans one timeline interval; boundaries map image indices
        # to that interval list. BS-ERGB uses identity, GoPro uses its 8x timeline.
        a, b, c = (int(scene.boundaries[i]) for i in (start, middle, end))
        left_events = load_events(scene.events[a:b], self.coordinate_scale, w, h)
        right_events = load_events(scene.events[b:c], self.coordinate_scale, w, h)
        crop = None
        if self.training:
            if self.crop_size < 16 or self.crop_size % 8 or self.crop_size > min(h, w):
                raise ValueError(f'crop_size must be divisible by 8, at least 16 and <= image size; got {self.crop_size} for {h}x{w}')
            top = int(rng.integers(0, h-self.crop_size+1))
            left = int(rng.integers(0, w-self.crop_size+1))
            crop = (top, left, self.crop_size, self.crop_size)
            images = [im[top:top+self.crop_size, left:left+self.crop_size] for im in images]
            h = w = self.crop_size
        voxels = make_voxels(left_events, right_events, self.voxel_bins, h, w, crop)
        sample = {
            'image_input0': torch.from_numpy(images[0].copy()).permute(2,0,1).float()/255,
            'target': torch.from_numpy(images[1].copy()).permute(2,0,1).float()/255,
            'image_input1': torch.from_numpy(images[2].copy()).permute(2,0,1).float()/255,
            **{key: torch.from_numpy(value) for key, value in voxels.items()},
        }
        if self.training:
            for dim in (1, 2):
                if rng.random() < 0.5:
                    sample = {key: tensor.flip(dim) for key, tensor in sample.items()}
        sample.update(scene=scene.name, start_index=start, target_index=middle,
                      end_index=end, skip=skip, time=offset/(skip+1))
        return sample

    @property
    def image_paths(self):
        return {p.resolve() for scene in self.scenes for p in scene.images}
