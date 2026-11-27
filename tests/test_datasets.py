import numpy as np
from PIL import Image
import pytest
import torch
from datasets.bsergb import BSERGBDataset
from datasets.gopro import GOPRODataset
from datasets import resolve_root


def write_images(folder, n=5):
    folder.mkdir(parents=True)
    for i in range(n):
        Image.fromarray(np.full((32,40,3),i*20,np.uint8)).save(folder/f'{i:06d}.png')


def bsergb_scene(root):
    write_images(root/'images')
    (root/'events').mkdir()
    for i in range(4):
        np.savez(root/'events'/f'{i:06d}.npz',x=np.array([32,64]), y=np.array([32,64]),
                 timestamp=np.array([i*100+10,i*100+90]),polarity=np.array([1,0]))


def test_bsergb_alignment_enumeration_and_determinism(tmp_path):
    bsergb_scene(tmp_path/'scene')
    ds = BSERGBDataset(tmp_path,skips=[3],training=False)
    assert len(ds) == 3
    for idx, time in enumerate((0.25,0.5,0.75)):
        item = ds[idx]
        assert item['time'] == time and item['target_index'] == idx+1
        torch.testing.assert_close(item['target'].mean(),torch.tensor((idx+1)*20/255))
        assert item['event_input_0t'].shape == (16,32,40)
        assert item['event_input_0t'][0,1,1] == 1
    train = BSERGBDataset(tmp_path,skips=[1,3],training=True,crop_size=32)
    assert len(train) == 4  # 3 windows for gap=2, 1 for gap=4
    a,b = train[3],train[3]
    for key in ('image_input0','target','event_input_t0'):
        torch.testing.assert_close(a[key],b[key])
    assert a['event_input_0t'].shape == (16,32,32)
    (tmp_path/'1_TEST').mkdir()
    with pytest.raises(ValueError):
        resolve_root(tmp_path/'1_TEST','bsergb','train')


def test_gopro_8x_timeline_mapping(tmp_path):
    root = tmp_path/'scene'
    write_images(root/'imgs',3)
    (root/'events_clean_8x_v2').mkdir()
    timeline = np.arange(17)/1920
    np.savetxt(root/'timestamps_clean_8x_v2.txt',timeline)
    for idx in range(16):
        np.savez(root/'events_clean_8x_v2'/f'{idx:06d}.npz', x=[1],y=[1],t=[timeline[idx]],p=[1])
    ds = GOPRODataset(tmp_path,skips=[1],training=False)
    assert list(ds.scenes[0].boundaries) == [0,8,16]
    item = ds[0]
    assert item['event_input_0t'].sum() == 8
    assert item['event_input_t1'].sum() == 8
    assert item['event_input_t0'].sum() == -8


def test_empty_interval_and_split_separation(tmp_path):
    root = tmp_path/'3_TRAINING'/'scene'
    bsergb_scene(root)
    for p in (root/'events').glob('*.npz'):
        np.savez(p,x=[],y=[],timestamp=[],polarity=[])
    ds = BSERGBDataset(root,skips=[1],training=False)
    assert ds[0]['event_input_0t'].count_nonzero() == 0
    assert resolve_root(tmp_path,'bsergb','train') == (tmp_path/'3_TRAINING').resolve()
    with pytest.raises(FileNotFoundError):
        resolve_root(tmp_path,'bsergb','val')
