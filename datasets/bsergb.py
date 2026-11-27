import numpy as np
from .base import InterpolationDataset, discover_scenes


def _boundaries(scene, images, events):
    if len(events) < len(images)-1:
        raise ValueError(f'{scene}: need at least image_count-1 event files, got {len(events)}')
    return np.arange(len(images), dtype=np.int64)


class BSERGBDataset(InterpolationDataset):
    def __init__(self, root, skips=(1,3), training=True, coordinate_scale=32.0, **kwargs):
        scenes = discover_scenes(root, 'images', 'events', _boundaries)
        super().__init__(scenes, skips, training, coordinate_scale=coordinate_scale, **kwargs)
