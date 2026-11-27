import numpy as np
import torch
from models.correlation import LocalCorrelation
from models.warp import backward_warp
from models.model import MyModel
from models.losses import flow_loss, image_loss
from util.events import make_voxels, reverse_events, to_voxel_grid
from util.checkpoint import load_weights

torch.set_num_threads(2)


def batch(size=32, bins=16):
    result = {key:torch.rand(1,c,size,size) for key,c in
              [('image_input0',3),('image_input1',3),('event_input_0t',bins),
               ('event_input_t0',bins),('event_input_t1',bins)]}
    result['target'] = torch.rand(1,3,size,size)
    return result


def test_voxel_reverse_boundaries_crop_and_empty():
    events = np.array([[0,0,10,1],[1,1,20,-1],[2,2,30,1]], dtype=np.float64)
    original = events.copy()
    voxel = to_voxel_grid(events, 3, 3, 3)
    assert voxel[0,0,0] == 1 and voxel[1,1,1] == -1 and voxel[2,2,2] == 1
    rev, bounds = reverse_events(events)
    np.testing.assert_array_equal(to_voxel_grid(rev,3,3,3,bounds), -voxel[::-1])
    np.testing.assert_array_equal(events, original)
    cropped = make_voxels(events, np.empty((0,4)),3,1,1,crop=(1,1,1,1))
    assert cropped['event_input_0t'][1,0,0] == -1  # crop retains original temporal bounds
    assert np.count_nonzero(cropped['event_input_t1']) == 0
    single = to_voxel_grid(events[1:2],3,3,3)
    assert np.isfinite(single).all() and single.sum() == -1


def test_local_correlation_values_order_and_gradients():
    x = torch.randn(1,2,3,4, requires_grad=True)
    y = torch.randn_like(x, requires_grad=True)
    out = LocalCorrelation(1)(x,y)
    ref = torch.zeros_like(out)
    for k, (dy,dx) in enumerate(( (dy,dx) for dy in (-1,0,1) for dx in (-1,0,1) )):
        for row in range(3):
            for col in range(4):
                if 0 <= row+dy < 3 and 0 <= col+dx < 4:
                    ref[0,k,row,col] = (x[0,:,row,col]*y[0,:,row+dy,col+dx]).mean()
    torch.testing.assert_close(out,ref)
    gradients = torch.autograd.grad(out.square().sum(), (x,y), retain_graph=True)
    reference = torch.autograd.grad(ref.square().sum(), (x,y))
    for a,b in zip(gradients, reference):
        torch.testing.assert_close(a,b)


def test_warp_zero_and_translation():
    image = torch.arange(20.).reshape(1,1,4,5)
    flow = torch.zeros(1,2,4,5)
    torch.testing.assert_close(backward_warp(image,flow),image)
    flow[:,0] = 1
    moved = backward_warp(image,flow)
    torch.testing.assert_close(moved[...,:-1],image[...,1:])
    assert torch.count_nonzero(moved[...,-1]) == 0


def test_large_all_stages_and_freezing():
    torch.manual_seed(1)
    model = MyModel()
    inputs = batch()
    for stage in ('flow','synthesis','joint'):
        model.zero_grad(set_to_none=True)
        model.set_stage(stage)
        out = model(inputs)
        if stage == 'flow':
            loss = flow_loss(out['flow_out'],inputs['image_input0'],inputs['image_input1'],inputs['target'])[0]
        else:
            assert [tuple(x.shape[-2:]) for x in out['interp_out']] == [(32,32),(16,16),(8,8)]
            loss = image_loss(out['interp_out'],inputs['target'])
        assert torch.isfinite(loss)
        loss.backward()
        assert any(p.grad is not None for p in model.parameters())
        if stage == 'synthesis':
            assert all(p.grad is None and not p.requires_grad for p in model.flownet.parameters())
        if stage == 'flow':
            assert all(p.grad is None for p in model.transformer.parameters())
    model.eval()
    with torch.no_grad():
        odd = {key:tensor[..., :27,:29] for key,tensor in inputs.items() if key != 'target'}
        pred = model.interpolate(odd['image_input0'],odd['image_input1'],odd['event_input_0t'],odd['event_input_t0'],odd['event_input_t1'])
        assert pred.shape == (1,3,27,29)


def test_source_checkpoint_keys_and_nondefault_bins():
    model = MyModel()
    state = {'module.'+key:value for key,value in model.state_dict().items()}
    state['module.conv_list.0.weight'] = torch.ones(1)
    state['module.flownet.corr_refinement.3.conv1.0.weight'] = torch.ones(1)
    assert len(load_weights(model, {'model_state_dict':state})) == 2
    changed = MyModel(voxel_bins=8)
    changed.set_stage('flow')
    out = changed(batch(bins=8))
    assert out['flow_out']['flow_t0_dict'][0].shape == (1,2,32,32)
