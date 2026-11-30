from pathlib import Path

import numpy as np

from .base import InterpolationDataset, Scene


def load_scene(scene_dir, group):
    image_dir = scene_dir / "images_corrected"
    event_dir = scene_dir / "events_aligned"

    timestamps = np.loadtxt(image_dir / "timestamp.txt", ndmin=1)
    if (
        timestamps.ndim != 1
        or timestamps.size < 3
        or not np.isfinite(timestamps).all()
        or np.any(np.diff(timestamps) <= 0)
    ):
        raise ValueError(f"{scene_dir}: invalid image timestamps")

    n = len(timestamps)
    images = [image_dir / f"{i:06d}.png" for i in range(n)]
    events = [event_dir / f"{i:06d}.npz" for i in range(n - 1)]

    for path in (*images, *events):
        if not path.is_file():
            raise FileNotFoundError(path)

    return Scene(
        f"{group}/{scene_dir.name}",
        images,
        events,
        np.arange(n, dtype=np.int64),
    )


class HSERGBDataset(InterpolationDataset):
    def __init__(self, root, skips=(5, 7), coordinate_scale=32.0, **kwargs):
        root = Path(root).expanduser()
        scenes = []

        for group in ("close", "far"):
            test_dir = root / group / "test"
            image_dirs = sorted(test_dir.glob("*/images_corrected"))
            if not image_dirs:
                raise FileNotFoundError(f"No HS-ERGB scenes under {test_dir}")
            scenes.extend(load_scene(path.parent, group) for path in image_dirs)

        super().__init__(
            scenes, skips, training=False,
            coordinate_scale=coordinate_scale, **kwargs,
        )