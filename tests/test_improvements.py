"""Self-checks for the optional synthesis improvements (blend head, occlusion cues, FlowNet hints)."""
import torch
import pytest
from models.losses import image_loss
from models.model import MyModel, blend_warped_frames
from util.checkpoint import load_weights
from tests.test_core import batch

torch.set_num_threads(2)


def test_zero_init_injection_keeps_original_output():
    # 零初始化注入：加载原模型权重后，输出应与原模型逐位一致
    torch.manual_seed(0)
    base = MyModel().eval()
    hinted = MyModel(occ_cues=True, flow_aux=True).eval()
    load_weights(hinted, base.state_dict(), allow_synthesis_upgrade=True)
    inputs = batch()
    with torch.no_grad():
        expected = base(inputs)['interp_out']
        actual = hinted(inputs)['interp_out']
        odd_inputs = [inputs[key][..., :27, :29] for key in (
            'image_input0', 'image_input1', 'event_input_0t', 'event_input_t0', 'event_input_t1')]
        torch.testing.assert_close(hinted.interpolate(*odd_inputs), base.interpolate(*odd_inputs), rtol=0, atol=0)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_blend_head_starts_from_average_and_loads_original_weights():
    torch.manual_seed(0)
    original = MyModel()
    model = MyModel(synth_head='blend', occ_cues=True, flow_aux=True).eval()
    with pytest.raises(KeyError):
        load_weights(model, original.state_dict())
    dropped = load_weights(model, original.state_dict(), allow_synthesis_upgrade=True)
    assert sum(key.startswith('transformer.last_conv') for key in dropped) == 6
    assert load_weights(model, model.state_dict()) == []
    inputs = batch()
    with torch.no_grad():
        out = model(inputs)
    assert [tuple(x.shape[-2:]) for x in out['interp_out']] == [(32, 32), (16, 16), (8, 8)]
    for m, r in zip(out['synth_details']['mask'], out['synth_details']['residual']):
        torch.testing.assert_close(m, torch.full_like(m, 0.5))
        assert torch.count_nonzero(r) == 0
    w0, v0 = model.bwarp(inputs['image_input0'], out['flow_out']['flow_t0_dict'][0], return_mask=True)
    w1, v1 = model.bwarp(inputs['image_input1'], out['flow_out']['flow_t1_dict'][0], return_mask=True)
    torch.testing.assert_close(out['interp_out'][0], (w0 + w1) / (v0 + v1).clamp_min(1))


def test_blend_synthesis_stage_trains_new_modules_only_outside_flownet():
    torch.manual_seed(0)
    model = MyModel(synth_head='blend', occ_cues=True, flow_aux=True)
    model.set_stage('synthesis')
    inputs = batch()
    loss = image_loss(model(inputs)['interp_out'], inputs['target'])
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None for p in model.heads.parameters())
    assert all(inject.out.weight.grad is not None for inject in model.transformer.aux_inject)
    assert all(p.grad is None for p in model.flownet.parameters())


def test_padding_is_invalid_for_blending():
    model = MyModel(synth_head='blend')
    image = torch.ones(1, 3, 32, 40)
    voxel = torch.zeros(1, 16, 32, 40)
    inputs = model.interpolation_batch(image, image, voxel, voxel, voxel)
    flow = torch.zeros(1, 2, 64, 64)
    flow[:, 0] = 4
    warped, valid = model.bwarp(inputs['image_input0'], flow, return_mask=True,
                                source_validity=inputs['source_validity'])
    assert warped[0, 0, 20, 38] == 0 and valid[0, 0, 20, 38] == 0
    assert warped[0, 0, 20, 34] == 1 and valid[0, 0, 20, 34] == 1


def test_blend_uses_the_available_source_even_when_weight_saturates():
    left = torch.full((1, 3, 1, 4), 0.2)
    right = torch.full_like(left, 0.8)
    left_valid = torch.tensor([[[[True, False, False, True]]]])
    right_valid = torch.tensor([[[[False, True, False, True]]]])
    weight = torch.tensor([[[[0, 1, 1, 0.5]]]], dtype=torch.float16)
    actual = blend_warped_frames(left, right, left_valid, right_valid, weight)
    torch.testing.assert_close(actual[0, 0, 0], torch.tensor([0.2, 0.8, 0.0, 0.5]))


def test_padding_options():
    model = MyModel(synth_head='blend')
    image = torch.rand(1, 3, 32, 40)
    voxel = torch.rand(1, 16, 32, 40)
    default = model.interpolation_batch(image, image, voxel, voxel, voxel)
    assert default['image_input0'][..., 32:, :].abs().sum() == 0 and 'source_validity' in default
    model.set_padding('replicate', padding_validity=False)
    batch = model.interpolation_batch(image, image, voxel, voxel, voxel)
    assert 'source_validity' not in batch
    assert batch['image_input0'].shape[-2:] == (64, 64)
    torch.testing.assert_close(batch['image_input0'][..., 32:, :40], image[..., -1:, :].expand(-1, -1, 32, -1))
    torch.testing.assert_close(batch['image_input0'][..., :32, 40:], image[..., :, -1:].expand(-1, -1, -1, 24))
    assert batch['event_input_0t'][..., 32:, :].abs().sum() == 0
    assert batch['event_input_t1'][..., :, 40:].abs().sum() == 0
    out = model.interpolate(image, image, voxel, voxel, voxel)
    assert out.shape == image.shape and torch.isfinite(out).all()
    with pytest.raises(ValueError):
        model.set_padding('reflect')
