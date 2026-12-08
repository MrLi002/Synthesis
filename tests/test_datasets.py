import numpy as np
from PIL import Image
import pytest
import torch
from datasets.bsergb import BSERGBDataset
from datasets.gopro import GOPRODataset
from datasets.hsergb import HSERGBDataset
from datasets import get_dataset, resolve_root
from types import SimpleNamespace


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
    write_images(root/'images',3)
    (root/'events').mkdir()
    timeline = np.arange(17)/1920
    np.savetxt(root/'timestamps_clean_8x_v2.txt',timeline)
    for idx in range(16):
        np.savez(root/'events'/f'{idx:06d}.npz', x=[1],y=[1],t=[timeline[idx]],p=[1])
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


def hsergb_scene(folder, n=6, digits=10):
    images = folder/'images_corrected'
    images.mkdir(parents=True)
    for i in range(n):
        Image.fromarray(np.full((32,40,3),i*20,np.uint8)).save(images/f'{i:0{digits}d}.png')
    np.savetxt(images/'timestamp.txt', np.arange(n)*1000.0)
    (folder/'events_aligned').mkdir()
    for i in range(n-1):
        np.savez(folder/'events_aligned'/f'{i:06d}.npz', x=np.array([5.,9.]), y=np.array([4.,8.]),
                 t=np.array([i*1000+100.,i*1000+900.]), p=np.array([1,0]))


def hsergb_root(tmp_path):
    root = tmp_path/'HSERGB'
    for group, split, names in (('close','training',('a','b')), ('far','training',('c',)),
                                ('close','test',('d',)), ('far','test',('e',))):
        for name in names:
            hsergb_scene(root/group/split/name)
    return root


def test_hsergb_splits_hold_out_validation_scenes(tmp_path):
    root = hsergb_root(tmp_path)
    train = HSERGBDataset(root, split='train', skips=[1], val_scenes=['close/b'], crop_size=16)
    val = HSERGBDataset(root, split='val', skips=[1], val_scenes=['close/b'])
    test = HSERGBDataset(root, split='test', skips=[1])
    assert [s.name for s in train.scenes] == ['close/a', 'far/c']
    assert [s.name for s in val.scenes] == ['close/b']
    assert [s.name for s in test.scenes] == ['close/d', 'far/e']
    assert train.training and not val.training and not test.training
    assert not train.image_paths & val.image_paths and not train.image_paths & test.image_paths
    sample = train[0]
    assert tuple(sample['image_input0'].shape) == (3,16,16)
    assert tuple(sample['event_input_0t'].shape[-2:]) == (16,16)
    item = test[0]
    assert tuple(item['image_input0'].shape) == (3,32,40)
    assert item['event_input_0t'].abs().sum() > 0
    assert len(test) == 2*2   # 每个测试场景 6 帧，skip=1 时不重叠窗口起点为 0、2


def test_hsergb_validation_needs_known_training_scenes(tmp_path):
    root = hsergb_root(tmp_path)
    with pytest.raises(ValueError, match='hsergb_val_scenes'):
        HSERGBDataset(root, split='val', skips=[1])
    with pytest.raises(ValueError, match='Unknown'):
        HSERGBDataset(root, split='train', skips=[1], val_scenes=['close/d'])   # 测试场景不能用作验证
    with pytest.raises(FileNotFoundError):
        HSERGBDataset(root/'close', split='test', skips=[1])
    np.savetxt(root/'close'/'test'/'d'/'images_corrected'/'timestamp.txt', np.arange(7)*1000.0)
    with pytest.raises(ValueError, match='timestamps'):   # 时间戳比图像多
        HSERGBDataset(root, split='test', skips=[1])


def test_hsergb_ignores_images_beyond_timestamps(tmp_path):
    root = hsergb_root(tmp_path)
    images = root/'close'/'test'/'d'/'images_corrected'
    Image.fromarray(np.zeros((32,40,3),np.uint8)).save(images/f'{6:010d}.png')   # 多出一张图像
    test = HSERGBDataset(root, split='test', skips=[1])
    scene = test.scenes[0]
    assert len(scene.images) == 6 and scene.images[-1].name == f'{5:010d}.png'
    assert test.coordinate_scale == 1.0


def test_hsergb_get_dataset_passes_split_and_training_options(tmp_path):
    root = hsergb_root(tmp_path)
    (root/'far'/'training').rename(root/'far'/'train')   # 也接受 train 作为训练目录名
    args = SimpleNamespace(dataset='hsergb', data_root=str(root), skips=[1], coordinate_scale=None,
                           crop_size=16, voxel_bins=4, seed=7, all_train_targets=False, eval_stride=0,
                           hsergb_val_scenes=['far/c'])
    train = get_dataset(args)
    val = get_dataset(args, split='val', root=args.data_root)
    assert train.training and train.crop_size == 16 and train.voxel_bins == 4 and train.seed == 7
    assert train.coordinate_scale == 1.0
    assert [s.name for s in train.scenes] == ['close/a', 'close/b']
    assert [s.name for s in val.scenes] == ['far/c']
