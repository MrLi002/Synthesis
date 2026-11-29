"""Single-model entry point. Only the CBMNet-Large architecture is included.

Optional synthesis improvements (all off by default, giving the original model):
  synth_head='blend'  occlusion-aware blend of the two warped frames + residual
  occ_cues=True       inject validity / warp-disagreement / event-density cues
  flow_aux=True       inject FlowNet intermediates (anchor feature, correlation
                      peak, F-BiOF fusion mask)
"""
import torch
from torch import nn
from torch.nn import functional as F
from .blocks import conv3x3
from .flow import FlowNet
from .synthesis import frame_encoder, event_encoder, Transformer
from .warp import backward_warp

SYNTH_HEADS = ('direct', 'blend')
PAD_MODES = ('zeros', 'replicate')
OCC_CUE_CHANNELS = 5                  # v0, v1, |W0-W1|, 0→t 事件密度, t→1 事件密度
FLOW_AUX_CHANNELS = (36, 36, 68)      # 合成尺度 H、H/2、H/4：anchor 32/32/64 + conf 2 + fuse 2


def zero_conv3x3(in_channels, out_channels):
    conv = conv3x3(in_channels, out_channels)
    nn.init.zeros_(conv.weight)
    nn.init.zeros_(conv.bias)
    return conv


def resize_to(x, ref):
    if x.shape[-2:] == ref.shape[-2:]:
        return x
    return F.interpolate(x, size=ref.shape[-2:], mode='bilinear', align_corners=False)


def blend_warped_frames(warp0, warp1, valid0, valid1, weight0):
    """Mix two valid sources, copy a lone valid source, or use a zero base."""
    valid0, valid1 = valid0.bool(), valid1.bool()
    mixed = weight0 * warp0 + (1 - weight0) * warp1
    return torch.where(valid0 & valid1, mixed, torch.where(valid0, warp0, torch.where(valid1, warp1, 0.0)))


class MyModel(nn.Module):

    def __init__(self, voxel_bins=16, warp_mode='legacy', synth_head='direct', occ_cues=False, flow_aux=False):
        super().__init__()
        if voxel_bins < 2:
            raise ValueError('voxel_bins must be at least 2')
        if warp_mode not in ('legacy', 'consistent'):
            raise ValueError('warp_mode must be legacy or consistent')
        if synth_head not in SYNTH_HEADS:
            raise ValueError('synth_head must be direct or blend')
        self.voxel_bins = voxel_bins
        self.warp_mode = warp_mode
        self.synth_head = synth_head
        self.occ_cues = bool(occ_cues)
        self.flow_aux = bool(flow_aux)
        self.scale = 3
        self.stage = 'joint'
        # 测试时补边到 64 的倍数的方式；只影响 interpolate()/interpolation_batch()，与训练和权重无关
        self.pad_mode = 'zeros'
        self.padding_validity = True
        unit_dim = 44
        hint_channels = None
        if self.occ_cues or self.flow_aux:
            flow_channels = FLOW_AUX_CHANNELS if self.flow_aux else (0, 0, 0)
            hint_channels = [c + (OCC_CUE_CHANNELS if self.occ_cues else 0) for c in flow_channels]
        self.flownet = FlowNet(md=4, num_bins=voxel_bins, warp_mode=warp_mode)
        self.encoder_f = frame_encoder(3, unit_dim // 4)
        self.encoder_e = event_encoder(voxel_bins, unit_dim // 2)
        self.transformer = Transformer(unit_dim * 2, hint_channels=hint_channels,
                                       image_heads=synth_head == 'direct')
        if synth_head == 'blend':
            # 每个尺度输出 4 通道：1 个掩码 logit + 3 个残差；零初始化 → m=0.5、R=0
            self.heads = nn.ModuleList([zero_conv3x3(c, 4) for c in (unit_dim * 2, unit_dim * 4, unit_dim * 8)])

    def bwarp(self, x, flo, *, return_mask=False, source_validity=None):
        return backward_warp(x, flo, align_corners=True, threshold=0.999, return_mask=return_mask, source_validity=source_validity)

    def Flow_pyramid(self, flow):
        flow_pyr = []
        flow_pyr.append(flow)
        for i in range(1, 3):
            flow_pyr.append(F.interpolate(flow, scale_factor=0.5 ** i, mode='bilinear') * 0.5 ** i)
        return flow_pyr

    def Img_pyramid(self, Img):
        img_pyr = []
        img_pyr.append(Img)
        for i in range(1, 3):
            img_pyr.append(F.interpolate(Img, scale_factor=0.5 ** i, mode='bilinear'))
        return img_pyr

    @staticmethod
    def flow_hints(aux, scale, ref):
        """把 FlowNet 中间结果对齐到合成尺度 scale（0:H, 1:H/2, 2:H/4）。

        合成 H、H/2 用 FlowNet 第 2 级（锚点/相关在 H/2，融合掩码在 H）；
        合成 H/4 用第 1 级（锚点/相关在 H/4，融合掩码在 H/2）。
        """
        level = 1 if scale == 2 else 2
        parts = (aux['anchor'][level], aux['conf'][level], aux['fuse'][level])
        return torch.cat([resize_to(p, ref) for p in parts], dim=1)

    def synthesis(self, batch, flow_out):
        # 对初始图片进行编码，获得多尺度图片特征
        f_frame0 = self.encoder_f(batch['image_input0'])
        f_frame1 = self.encoder_f(batch['image_input1'])
        # 对光流进行放缩，获得多尺度光流
        OF_t0_pyramid = self.Flow_pyramid(flow_out['flow_t0_dict'][0])
        OF_t1_pyramid = self.Flow_pyramid(flow_out['flow_t1_dict'][0])
        # 获得多尺度图片
        I0_pyramid = self.Img_pyramid(batch['image_input0'])
        I1_pyramid = self.Img_pyramid(batch['image_input1'])
        # 获得多尺度事件特征
        f_event_0t = self.encoder_e(batch['event_input_0t'])
        f_event_t1 = self.encoder_e(batch['event_input_t1'])

        # 有效掩码，只在测试时、而且补边区域被标为无效时才存在，补边区域为 0，真实图像为 1
        source_validity = batch.get('source_validity') if self.occ_cues or self.synth_head == 'blend' else None
        # # 获得多尺度有效边界
        validity_pyramid = self.Img_pyramid(source_validity) if source_validity is not None else [None] * self.scale
        # 计算事件密度
        if self.occ_cues:
            density0 = batch['event_input_0t'].abs().sum(1, keepdim=True).log1p()
            density1 = batch['event_input_t1'].abs().sum(1, keepdim=True).log1p()
        warped_feature, frame_feature, event_feature, warps, hints = [], [], [], [], []
        for idx in range(self.scale):
            validity = validity_pyramid[idx]
            frame0_warped, valid0 = self.bwarp(torch.cat((f_frame0[idx], I0_pyramid[idx]), dim=1), OF_t0_pyramid[idx], return_mask=True, source_validity=validity)
            frame1_warped, valid1 = self.bwarp(torch.cat((f_frame1[idx], I1_pyramid[idx]), dim=1), OF_t1_pyramid[idx], return_mask=True, source_validity=validity)
            warped_feature.append(torch.cat((frame0_warped, frame1_warped), dim=1))
            frame_feature.append(torch.cat((f_frame0[idx], f_frame1[idx]), dim=1))
            event_feature.append(torch.cat((f_event_0t[idx], f_event_t1[idx]), dim=1))
            w0, w1 = frame0_warped[:, -3:], frame1_warped[:, -3:]   # 最后 3 个通道是变形后的 RGB
            if self.synth_head == 'blend':
                warps.append((w0, w1, valid0, valid1))
            hint = []
            # 拼提示图 h_s
            '''
            hint 是循环里当前尺度的临时列表。内容包括valid0、valid1、disagreement 和池化后的 density0、density1，对齐到当前尺度的 anchor、conf、fuse。
            valid0             左侧采样有效性
            valid1             右侧采样有效性
            disagreement       两侧都有效时的变形 RGB 差异
            density0           0→t 的事件活动强度
            density1           t→1 的事件活动强度
            anchor             目标时刻锚点特征
            conf               左右方向的局部匹配峰值
            fuse               左右方向的事件流融合权重
            '''
            if self.occ_cues:
                # 差异图： 两张变形图在 RGB 上的平均绝对差，再乘 v0·v1，只在两侧都有效的地方保留。两张变形图对不上，通常说明这里有遮挡或者光流出错。
                disagreement = (w0 - w1).abs().mean(1, keepdim=True) * valid0 * valid1
                # occ_cues 共 5 个通道： v0、v1、差异图，以及池化到当前尺度的两段事件密度。
                hint += [valid0, valid1, disagreement, F.adaptive_avg_pool2d(density0, w0.shape[-2:]), F.adaptive_avg_pool2d(density1, w0.shape[-2:])]
            if self.flow_aux:
                hint.append(self.flow_hints(flow_out['aux'], idx, w0))
            hints.append(torch.cat(hint, dim=1) if hint else None)
        hints = hints if (self.occ_cues or self.flow_aux) else None

        if self.synth_head == 'direct':
            # 原始方式：Transformer 直接回归整张图（训练时不再 clamp）
            return self.transformer(event_feature, frame_feature, warped_feature, hints), {}

        features = self.transformer(event_feature, frame_feature, warped_feature, hints, return_features=True)
        outputs, masks, residuals = [], [], []
        for head, feature, (w0, w1, valid0, valid1) in zip(self.heads, features, warps):
            out = head(feature)
            m = torch.sigmoid(out[:, :1].float())
            '''
            按有效性分三种情况混合，得到底图：
            情况	            底图
            两侧都有效	    m·W0 + (1−m)·W1
            只有一侧有效	    直接用有效的那一侧，与 m 无关
            两侧都无效	    0
            '''
            base = blend_warped_frames(w0, w1, valid0, valid1, m)
            # 在底图上加残差 R，用来修正混合补不好的地方，比如亮度变化、遮挡区域、边缘细节。
            residual = out[:, 1:]
            outputs.append(base + residual)
            masks.append(m.detach())
            residuals.append(residual.detach())
        return outputs, {'mask': masks, 'residual': residuals}

    def forward(self, batch):
        required = ('image_input0', 'image_input1', 'event_input_0t', 'event_input_t0', 'event_input_t1')
        img = batch['image_input0']
        h, w = img.shape[-2:]
        if h % 8 or w % 8 or min(h, w) < 16:
            raise ValueError('Network inputs must be at least 16 pixels and divisible by 8; use interpolate() for arbitrary sizes.')
        for key in required:
            channels = 3 if key.startswith('image_') else self.voxel_bins
            if batch[key].ndim != 4 or batch[key].shape != (img.shape[0], channels, h, w):
                raise ValueError('Invalid tensor shape for ' + key)
        return_aux = self.flow_aux and self.stage != 'flow'
        if self.stage == 'synthesis':
            with torch.no_grad():
                flow_out = self.flownet(batch, return_aux=return_aux)
        else:
            flow_out = self.flownet(batch, return_aux=return_aux)
        output = {'flow_out': flow_out}
        if self.stage != 'flow':
            # interp_out 从细到粗 [H, H/2, H/4]，未截断，直接用于损失
            output['interp_out'], output['synth_details'] = self.synthesis(batch, flow_out)
        return output

    def set_stage(self, stage):
        if stage not in ('flow', 'synthesis', 'joint'):
            raise ValueError('Unknown stage: ' + stage)
        self.stage = stage
        for name, parameter in self.named_parameters():
            is_flow = name.startswith('flownet.')
            trainable = stage == 'joint' or (is_flow if stage == 'flow' else not is_flow)
            parameter.requires_grad_(trainable)

    def set_padding(self, pad_mode='zeros', padding_validity=True):
        """pad_mode: 补边区域的图像内容，zeros 补黑（原始做法），replicate 复制最边缘一行/列。
        padding_validity: True 时把补边区域标为无效采样源（source_validity）；False 时当作普通图像内容。
        """
        if pad_mode not in PAD_MODES:
            raise ValueError('pad_mode must be one of ' + ', '.join(PAD_MODES))
        self.pad_mode = pad_mode
        self.padding_validity = bool(padding_validity)

    def interpolation_batch(self, image0, image1, voxel_0t, voxel_t0, voxel_t1):
        """Pad tensors to a multiple of 64 and optionally mark the padding as an invalid source."""
        h, w = image0.shape[-2:]
        padding = (0, -w % 64, 0, -h % 64)
        if not any(padding):
            return dict(image_input0=image0, image_input1=image1,
                        event_input_0t=voxel_0t, event_input_t0=voxel_t0, event_input_t1=voxel_t1)
        image_mode = 'replicate' if self.pad_mode == 'replicate' else 'constant'
        batch = {
            'image_input0': F.pad(image0, padding, mode=image_mode),
            'image_input1': F.pad(image1, padding, mode=image_mode),
            # 补边区域里没有事件，事件体素始终补 0
            'event_input_0t': F.pad(voxel_0t, padding),
            'event_input_t0': F.pad(voxel_t0, padding),
            'event_input_t1': F.pad(voxel_t1, padding),
        }
        if self.padding_validity:
            batch['source_validity'] = F.pad(image0.new_ones((image0.shape[0], 1, h, w)), padding)
        return batch

    def interpolate(self, image0, image1, voxel_0t, voxel_t0, voxel_t1):
        if self.stage == 'flow':
            raise ValueError('interpolate requires stage synthesis or joint')
        h, w = image0.shape[-2:]
        batch = self.interpolation_batch(image0, image1, voxel_0t, voxel_t0, voxel_t1)
        return self(batch)['interp_out'][0][..., :h, :w].clamp(0, 1)
