"""EIF-BiOFNet: anchor synthesis, E-BiOF, F-BiOF and I-BiOF.
Flow magnitude conventions, including flow_scale=20, follow the source model.
"""
import collections
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn import functional as tf
from .blocks import conv1x1, conv3x3, conv_resblock_one, conv3x3_leaky_relu
from .correlation import LocalCorrelation
from .warp import backward_warp

def conv(in_planes, out_planes, kernel_size=3, stride=1, dilation=1, isReLU=True):
    if isReLU:
        return nn.Sequential(nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride, dilation=dilation, padding=(kernel_size - 1) * dilation // 2, bias=True), nn.LeakyReLU(0.1, inplace=True))
    else:
        return nn.Sequential(nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride, dilation=dilation, padding=(kernel_size - 1) * dilation // 2, bias=True))

# class encoder_event_flow(nn.Module):
#
#     def __init__(self, num_chs):
#         super(encoder_event_flow, self).__init__()
#         self.conv1 = conv_resblock_one(num_chs[0], num_chs[1], stride=1)
#         self.conv2 = conv_resblock_one(num_chs[1], num_chs[2], stride=1)
#         self.conv3 = conv_resblock_one(num_chs[2], num_chs[3], stride=2)
#         self.conv4 = conv_resblock_one(num_chs[3], num_chs[4], stride=2)
#
#     def forward(self, im):
#         x = self.conv1(im)
#         c11 = self.conv2(x)
#         c12 = self.conv3(c11)
#         c13 = self.conv4(c12)
#         return (c11, c12, c13)
#
# class encoder_event_for_image_flow(nn.Module):
#
#     def __init__(self, num_chs):
#         super(encoder_event_for_image_flow, self).__init__()
#         self.conv1 = conv_resblock_one(num_chs[0], num_chs[1], stride=1)
#         self.conv2 = conv_resblock_one(num_chs[1], num_chs[2], stride=2)
#         self.conv3 = conv_resblock_one(num_chs[2], num_chs[3], stride=2)
#         self.conv4 = conv_resblock_one(num_chs[3], num_chs[4], stride=2)
#
#     def forward(self, im):
#         x = self.conv1(im)
#         c11 = self.conv2(x)
#         c12 = self.conv3(c11)
#         c13 = self.conv4(c12)
#         return (c11, c12, c13)
#
# class encoder_image_for_image_flow(nn.Module):
#
#     def __init__(self, num_chs):
#         super(encoder_image_for_image_flow, self).__init__()
#         self.conv1 = conv_resblock_one(num_chs[0], num_chs[1], stride=1)
#         self.conv2 = conv_resblock_one(num_chs[1], num_chs[2], stride=2)
#         self.conv3 = conv_resblock_one(num_chs[2], num_chs[3], stride=2)
#         self.conv4 = conv_resblock_one(num_chs[3], num_chs[4], stride=2)
#
#     def forward(self, image):
#         x = self.conv1(image)
#         f1 = self.conv2(x)
#         f2 = self.conv3(f1)
#         f3 = self.conv4(f2)
#         return (f1, f2, f3)

class PyramidEncoder(nn.Module):
    """4 个 conv_resblock_one，返回后 3 层的输出（从细到粗）；strides 决定每层是否下采样。"""

    def __init__(self, num_chs, strides=(1, 2, 2, 2)):
        super().__init__()
        # 属性名保持 conv1..conv4，state_dict 的键和原来完全一样
        self.conv1 = conv_resblock_one(num_chs[0], num_chs[1], stride=strides[0])
        self.conv2 = conv_resblock_one(num_chs[1], num_chs[2], stride=strides[1])
        self.conv3 = conv_resblock_one(num_chs[2], num_chs[3], stride=strides[2])
        self.conv4 = conv_resblock_one(num_chs[3], num_chs[4], stride=strides[3])

    def forward(self, x):
        x = self.conv1(x)
        f1 = self.conv2(x)
        f2 = self.conv3(f1)
        f3 = self.conv4(f2)
        return f1, f2, f3

def upsample2d(inputs, target_as, mode='bilinear'):
    _, _, h, w = target_as.size()
    return tf.interpolate(inputs, [h, w], mode=mode, align_corners=True)

class DenseBlock(nn.Module):

    def __init__(self, ch_in):
        super(DenseBlock, self).__init__()
        self.conv1 = conv(ch_in, 128)
        self.conv2 = conv(ch_in + 128, 128)
        self.conv3 = conv(ch_in + 256, 96)
        self.conv4 = conv(ch_in + 352, 64)
        self.conv5 = conv(ch_in + 416, 32)
        self.conv_last = conv(ch_in + 448, 2, isReLU=False)

    def forward(self, x):
        x1 = torch.cat([self.conv1(x), x], dim=1)
        x2 = torch.cat([self.conv2(x1), x1], dim=1)
        x3 = torch.cat([self.conv3(x2), x2], dim=1)
        x4 = torch.cat([self.conv4(x3), x3], dim=1)
        x5 = torch.cat([self.conv5(x4), x4], dim=1)
        x_out = self.conv_last(x5)
        return (x5, x_out)

class FlowEstimatorDense(nn.Module):

    def __init__(self, ch_in=64, f_channels=(128, 128, 96, 64, 32, 32), ch_out=2):
        super(FlowEstimatorDense, self).__init__()
        N = 0
        ind = 0
        N += ch_in
        self.conv1 = conv(N, f_channels[ind])
        N += f_channels[ind]
        ind += 1
        self.conv2 = conv(N, f_channels[ind])
        N += f_channels[ind]
        ind += 1
        self.conv3 = conv(N, f_channels[ind])
        N += f_channels[ind]
        ind += 1
        self.conv4 = conv(N, f_channels[ind])
        N += f_channels[ind]
        ind += 1
        self.conv5 = conv(N, f_channels[ind])
        N += f_channels[ind]
        self.num_feature_channel = N
        ind += 1
        self.conv_last = conv(N, ch_out, isReLU=False)

    def forward(self, x):
        x1 = torch.cat([self.conv1(x), x], axis=1)
        x2 = torch.cat([self.conv2(x1), x1], axis=1)
        x3 = torch.cat([self.conv3(x2), x2], axis=1)
        x4 = torch.cat([self.conv4(x3), x3], axis=1)
        x5 = torch.cat([self.conv5(x4), x4], axis=1)
        x_out = self.conv_last(x5)
        return (x5, x_out)

class Tfeat_RefineBlock(nn.Module):

    def __init__(self, ch_in_frame, ch_in_event, ch_in_frame_prev, prev_scale=False):
        super(Tfeat_RefineBlock, self).__init__()
        if prev_scale:
            nf = int((ch_in_frame * 2 + ch_in_event + ch_in_frame_prev) / 4)
        else:
            nf = int((ch_in_frame * 2 + ch_in_event) / 4)
        self.conv_refine = nn.Sequential(conv1x1(4 * nf, nf), nn.ReLU(), conv3x3(nf, 2 * nf), nn.ReLU(), conv_resblock_one(2 * nf, ch_in_frame))

    def forward(self, x):
        x1 = self.conv_refine(x)
        return x1

def rescale_flow(flow, width_im, height_im):
    u_scale = float(width_im / flow.size(3))
    v_scale = float(height_im / flow.size(2))
    u, v = flow.chunk(2, dim=1)
    u = u_scale * u
    v = v_scale * v
    return torch.cat([u, v], dim=1)

class FlowNet(nn.Module):
    """Coarse-to-fine motion estimation for a single requested time t.

    The two directions share modules but receive different event observations.
    Event features are at H/4,H/2,H; image/anchor features at H/8,H/4,H/2.
    """

    def __init__(self, md=4, num_bins=16, warp_mode='legacy'):
        super(FlowNet, self).__init__()
        self.warp_mode = warp_mode
        self.flow_scale = 20
        num_chs_frame = [3, 16, 32, 64, 96]
        num_chs_event = [num_bins, 16, 32, 64, 128]
        num_chs_event_image = [num_bins, 16, 16, 32, 64]
        # self.encoder_event = encoder_event_flow(num_chs_event)
        # self.encoder_image_flow = encoder_image_for_image_flow(num_chs_frame)
        # self.encoder_image_flow_event = encoder_event_for_image_flow(num_chs_event_image)
        self.encoder_event = PyramidEncoder(num_chs_event, strides=(1, 1, 2, 2))  # 事件光流：H, H/2, H/4
        self.encoder_image_flow = PyramidEncoder(num_chs_frame)  # 端点图像：H/2, H/4, H/8
        self.encoder_image_flow_event = PyramidEncoder(num_chs_event_image)  # 锚点用事件：H/2, H/4, H/8
        self.leakyRELU = nn.LeakyReLU(0.1)
        self.corr = LocalCorrelation(md)
        nd = (2 * md + 1) ** 2
        self.corr_refinement = nn.ModuleList([DenseBlock(nd + num_chs_frame[-1] + 2), DenseBlock(nd + num_chs_frame[-2] + 2), DenseBlock(nd + num_chs_frame[-3] + 2)])
        self.decoder_event = nn.ModuleList([conv_resblock_one(num_chs_event[-1], num_chs_event[-1]), conv_resblock_one(num_chs_event[-2] + num_chs_event[-1] + 2, num_chs_event[-2]), conv_resblock_one(num_chs_event[-3] + num_chs_event[-2] + 2, num_chs_event[-3])])
        self.predict_flow = nn.ModuleList([conv3x3_leaky_relu(num_chs_event[-1], 2), conv3x3_leaky_relu(num_chs_event[-2], 2), conv3x3_leaky_relu(num_chs_event[-3], 2)])
        self.conv_frame = nn.ModuleList([conv3x3_leaky_relu(num_chs_frame[-2], 32), conv3x3_leaky_relu(num_chs_frame[-3], 32)])
        self.conv_frame_t = nn.ModuleList([conv3x3_leaky_relu(num_chs_frame[-2], 32), conv3x3_leaky_relu(num_chs_frame[-3], 32)])
        self.flow_fusion_block = FlowEstimatorDense(32 * 3 + 4, (32, 32, 32, 16, 8), 1)
        # 合成锚帧
        self.feat_t_refinement = nn.ModuleList([Tfeat_RefineBlock(num_chs_frame[-1], num_chs_event_image[-1] * 2, None, prev_scale=False), Tfeat_RefineBlock(num_chs_frame[-2], num_chs_event_image[-2] * 2, num_chs_frame[-1], prev_scale=True), Tfeat_RefineBlock(num_chs_frame[-3], num_chs_event_image[-3] * 2, num_chs_frame[-2], prev_scale=True)])

    def warp(self, x, flo):
        return backward_warp(x, flo, align_corners=self.warp_mode == 'consistent', threshold=0.9999)

    def normalize_features(self, feature_list, normalize, center, moments_across_channels=True, moments_across_images=True):
        # Keep small normalization epsilons representable under optional AMP.
        feature_list = [feature.float() for feature in feature_list]
        statistics = collections.defaultdict(list)
        axes = [1, 2, 3] if moments_across_channels else [2, 3]
        for feature_image in feature_list:
            mean = torch.mean(feature_image, axis=axes, keepdims=True)
            variance = torch.var(feature_image, axis=axes, keepdims=True)
            statistics['mean'].append(mean)
            statistics['var'].append(variance)
        if moments_across_images:
            statistics['mean'] = [torch.mean(F.stack(statistics['mean'], axis=0), axis=(0,))] * len(feature_list)
            statistics['var'] = [torch.var(F.stack(statistics['var'], axis=0), axis=(0,))] * len(feature_list)
        statistics['std'] = [torch.sqrt(v + 1e-16) for v in statistics['var']]
        if center:
            feature_list = [f - mean for f, mean in zip(feature_list, statistics['mean'])]
        if normalize:
            feature_list = [f / std for f, std in zip(feature_list, statistics['std'])]
        return feature_list

    def forward(self, batch, *, return_aux=False):
        # Reverse the encoder pyramids so refinement proceeds coarse to fine.
        '''
        提取六组多尺度特征，并把每组特征按“从粗到细”的顺序排列

        encoder_image_flow	            两张端点图像 \(I_0,I_1\)	                F0_pyramid、`F1_pyramid`。提供端点外观，用于锚点合成、变形和图像匹配
        encoder_image_flow_event	    0-t 和 t-1 的事件体素	    E_0t_pyramid、`E_t1_pyramid`。提供目标时刻前后的变化信息，用于合成锚点 feat_t
        encoder_event	                t-0 和 t-1 的事件体素	        E_t0_pyramid_flow、`E_t1_pyramid_flow`。提供两个方向的运动线索，供 E-BiOF 回归光流
        '''
        F0_pyramid = self.encoder_image_flow(batch['image_input0'])[::-1]
        F1_pyramid = self.encoder_image_flow(batch['image_input1'])[::-1]
        E_0t_pyramid = self.encoder_image_flow_event(batch['event_input_0t'])[::-1]
        E_t1_pyramid = self.encoder_image_flow_event(batch['event_input_t1'])[::-1]
        E_t0_pyramid_flow = self.encoder_event(batch['event_input_t0'])[::-1]
        E_t1_pyramid_flow = self.encoder_event(batch['event_input_t1'])[::-1]
        flow_t0_out_dict, flow_t1_out_dict, flow_t0_dict, flow_t1_dict = ([], [], [], [])
        # 供合成网络使用的中间结果，按 level 从粗到细存放（level 0/1/2）：
        #   anchor: 锚点特征 feat_t，96@H/8、64@H/4、32@H/2
        #   conf:   I-BiOF 相关峰值（t→0、t→1 各 1 通道），与 anchor 同分辨率
        #   fuse:   F-BiOF 融合掩码（t→0、t→1 各 1 通道），level 0 没有，为 None；level 1/2 在 H/2、H
        aux = {'anchor': [], 'conf': [], 'fuse': []} if return_aux else None
        for level, (E_t0_flow, E_t1_flow, E_0t, E_t1, F0, F1) in enumerate(zip(E_t0_pyramid_flow, E_t1_pyramid_flow, E_0t_pyramid, E_t1_pyramid, F0_pyramid, F1_pyramid)):
            # 先在最粗尺度上完成工作
            if level == 0:
                # E-BiOF initializes motion; the first scale has no fusion prior.
                # 先通过事件解码器处理左右运动特征。
                feat_t0_ev = self.decoder_event[level](E_t0_flow)
                feat_t1_ev = self.decoder_event[level](E_t1_flow)
                # 通过光流预测头，将事件特征转换成两个位移通道，得到最粗尺度估计的 t->0/1 的事件光流
                flow_event_t0 = self.predict_flow[level](feat_t0_ev)
                flow_event_t1 = self.predict_flow[level](feat_t1_ev)
                # 将事件流直接作为融合流的初值
                flow_fusion_t0 = flow_event_t0
                flow_fusion_t1 = flow_event_t1
                # 合成目标时刻的锚点特征
                feat_t_in = torch.cat((F0, F1, E_0t, E_t1), dim=1)
                feat_t = self.feat_t_refinement[level](feat_t_in)
                fuse = None
            else:
                # Synthesize the target-time anchor from the previous-scale anchor.
                # 接收上一尺度锚点，对其进行上采样，并合成当前尺度的锚帧
                upfeat0_t = upsample2d(feat_t, F0)
                feat_t_in = torch.cat((upfeat0_t, F0, F1, E_0t, E_t1), dim=1)
                feat_t = self.feat_t_refinement[level](feat_t_in)
                # 将上一层的最终光流调整到当前尺度
                upflow_t0 = rescale_flow(upsample2d(flow_t0_out_dict[level - 1], E_t0_flow), E_t0_flow.size(3), E_t0_flow.size(2))
                upflow_t1 = rescale_flow(upsample2d(flow_t1_out_dict[level - 1], E_t1_flow), E_t1_flow.size(3), E_t1_flow.size(2))
                # 将上一层的事件特征调整到当前尺度
                feat_t0_ev_up = upsample2d(feat_t0_ev, E_t0_flow)
                feat_t1_ev_up = upsample2d(feat_t1_ev, E_t1_flow)
                # 将上一层的事件光流调整到当前尺度
                flow_t0_ev_up = rescale_flow(upsample2d(flow_event_t0, E_t0_flow), E_t0_flow.size(3), E_t0_flow.size(2))
                flow_t1_ev_up = rescale_flow(upsample2d(flow_event_t1, E_t1_flow), E_t1_flow.size(3), E_t1_flow.size(2))
                # 用当前事件特征、上一层事件解码特征、上一层事件光流预测一个光流残差，将光流残差与上一层的事件光流相加得到当前尺度的事件光流
                feat_t0_ev = self.decoder_event[level](torch.cat((E_t0_flow, feat_t0_ev_up, flow_t0_ev_up), dim=1))
                feat_t1_ev = self.decoder_event[level](torch.cat((E_t1_flow, feat_t1_ev_up, flow_t1_ev_up), dim=1))
                flow_event_t0_ = self.predict_flow[level](feat_t0_ev)
                flow_event_t1_ = self.predict_flow[level](feat_t1_ev)
                flow_event_t0 = flow_t0_ev_up + flow_event_t0_
                flow_event_t1 = flow_t1_ev_up + flow_event_t1_
                # F-BiOF compares the two candidate warps with the anchor.
                # 当前事件光流调整到 F0 尺寸的结果
                down_evflow_t0 = rescale_flow(upsample2d(flow_event_t0, F0), F0.size(3), F0.size(2))
                down_evflow_t1 = rescale_flow(upsample2d(flow_event_t1, F1), F1.size(3), F1.size(2))
                # 将上一层最终光流调整到与当前 F0 同样大
                down_upflow_t0 = rescale_flow(upsample2d(flow_t0_out_dict[level - 1], F0), F0.size(3), F0.size(2))
                down_upflow_t1 = rescale_flow(upsample2d(flow_t1_out_dict[level - 1], F1), F1.size(3), F1.size(2))
                # 将端点特征和锚点特征投影到 32 通道
                F0_re = self.conv_frame[level - 1](F0)
                F1_re = self.conv_frame[level - 1](F1)
                Ft_up = self.conv_frame_t[level - 1](feat_t)
                # 通过当前事件光流和上一层最终光流将当前两帧扭曲到目标时刻
                F0_up_warp_ev = self.warp(F0_re, self.flow_scale * down_evflow_t0)
                F0_up_warp_frame = self.warp(F0_re, self.flow_scale * down_upflow_t0)
                F1_up_warp_ev = self.warp(F1_re, self.flow_scale * down_evflow_t1)
                F1_up_warp_frame = self.warp(F1_re, self.flow_scale * down_upflow_t1)
                # 让融合网络根据锚点生成权重，学习在每个位置给哪套光流更大的权重。
                _, out_fusion_t0 = self.flow_fusion_block(torch.cat((F0_up_warp_ev, F0_up_warp_frame, Ft_up, down_evflow_t0, down_upflow_t0), dim=1))
                _, out_fusion_t1 = self.flow_fusion_block(torch.cat((F1_up_warp_ev, F1_up_warp_frame, Ft_up, down_evflow_t1, down_upflow_t1), dim=1))
                mask_t0 = upsample2d(torch.sigmoid(out_fusion_t0[:, -1, :, :])[:, None, :, :], E_t0_flow)
                mask_t1 = upsample2d(torch.sigmoid(out_fusion_t1[:, -1, :, :])[:, None, :, :], E_t1_flow)
                fuse = torch.cat((mask_t0, mask_t1), dim=1) if return_aux else None
                # In the code's mask convention, larger mask means more event flow.
                # 用权重混合上一层的最终光流和当前层的事件光流
                flow_fusion_t0 = (1 - mask_t0) * upflow_t0 + mask_t0 * flow_event_t0
                flow_fusion_t1 = (1 - mask_t1) * upflow_t1 + mask_t1 * flow_event_t1
            # 图像匹配与光流修正
            upflow_t0_frame, upflow_t1_frame, conf = self._refine_flow_with_images(level, feat_t, F0, F1, flow_fusion_t0, flow_fusion_t1, return_aux=return_aux)
            if aux is not None:
                '''
                anchor：锚点特征 feat_t
                    来源： 锚点模块 feat_t_refinement[level] 的输出。第 0 层用 F0、F1、E0→t、Et→1 合成；之后每层再加上放大后的上一层锚点。
                    含义： FlowNet 对 t 时刻画面特征的估计。在 F-BiOF 里，它用来判断该信任事件光流还是帧光流；在 I-BiOF 里，它是做匹配的模板。
                conf：I-BiOF 的匹配峰值
                    来源： _refine_flow_with_images 中，用当前光流把 F0、F1 变形到 t 时刻，与锚点做局部相关，得到 81 个通道（9×9 的搜索窗口），再在这 81 个通道上取最大值
                    通道： 第 0 个通道对应 t→0，第 1 个通道对应 t→1。
                    含义： 在搜索窗口里，锚点和变形后的端点特征最像的程度。峰值高，说明找到了很确定的对应点，光流比较可靠；峰值低，说明可能有遮挡或纹理不足。
                fuse：F-BiOF 的融合掩码 M
                    来源： F-BiOF 中 flow_fusion_block 输出的最后一个通道，经 sigmoid 后上采样到事件光流的分辨率（比同一层的图像特征高一级）
                    通道： 第 0 个通道对应 t→0，第 1 个通道对应 t→1；取值在 (0, 1) 之间。
                    含义： 融合时事件光流所占的权重，flow_fusion = (1−M)·上一层光流 + M·事件光流。M 接近 1，表示这里更信任事件光流（比如快速运动、模糊）；接近 0，表示更信任图像这一侧传下来的光流。
                '''
                aux['anchor'].append(feat_t)
                aux['conf'].append(conf)
                aux['fuse'].append(fuse)
            flow_t0_out_dict.append(upflow_t0_frame)
            flow_t1_out_dict.append(upflow_t1_frame)

        flow_t0_dict.append(self.flow_scale * upflow_t0_frame)
        flow_t1_dict.append(self.flow_scale * upflow_t1_frame)
        # 内部有 6 张逐级细化的光流。三个尺度从粗到细，每个尺度都输出一张 t->1和t->0 光流。
        flow_t0_dict = flow_t0_dict[::-1]
        flow_t1_dict = flow_t1_dict[::-1]
        flow_output_dict = {}
        flow_output_dict['flow_t0_dict'] = flow_t0_dict
        flow_output_dict['flow_t1_dict'] = flow_t1_dict
        if aux is not None:
            flow_output_dict['aux'] = aux
        return flow_output_dict

    def _refine_flow_with_images(self, level, feat_t, F0, F1, flow_t0, flow_t1, *, return_aux):
        '''
        level	        当前金字塔尺度的索引
        feat_t	        当前尺度合成的目标时刻 \(t\) 的锚点特征
        F0	            左端点时刻 \(0\) 的图像编码特征
        F1	            右端点时刻 \(1\) 的图像编码特征
        flow_t0 	    待修正的 \(t\to0\) 光流
        flow_t1 	    待修正的 \(t\to1\) 光流

        '''
        # 1. 将两条光流调整到当前图像特征的分辨率
        flow_t0_down = rescale_flow(upsample2d(flow_t0, F0), F0.size(3), F0.size(2))
        flow_t1_down = rescale_flow(upsample2d(flow_t1, F1), F1.size(3), F1.size(2))

        # 2. 用当前光流将端点特征变形到目标时刻
        warped_F0 = self.warp(F0, self.flow_scale * flow_t0_down)
        warped_F1 = self.warp(F1, self.flow_scale * flow_t1_down)

        # 3. 分别计算锚点与两份变形特征的局部相关体
        feat_t_norm, warped_F0_norm, warped_F1_norm = self.normalize_features([feat_t, warped_F0, warped_F1], normalize=True, center=True, moments_across_channels=False, moments_across_images=False)
        corr_t0 = self.leakyRELU(self.corr(feat_t_norm, warped_F0_norm))
        corr_t1 = self.leakyRELU(self.corr(feat_t_norm, warped_F1_norm))

        # 4. 根据相关体、原始锚点特征、当前光流预测残差
        refine = self.corr_refinement[level]
        _, delta_t0 = refine(torch.cat((corr_t0, feat_t, flow_t0_down), dim=1))
        _, delta_t1 = refine(torch.cat((corr_t1, feat_t, flow_t1_down), dim=1))
        refined_t0 = flow_t0_down + delta_t0
        refined_t1 = flow_t1_down + delta_t1

        # 5. 将修正后的光流恢复到当前事件分支的分辨率
        refined_t0 = rescale_flow(upsample2d(refined_t0, flow_t0), flow_t0.size(3), flow_t0.size(2))
        refined_t1 = rescale_flow(upsample2d(refined_t1, flow_t1), flow_t1.size(3), flow_t1.size(2))

        # The search peak describes a candidate match before residual refinement.
        peak = None
        if return_aux:
            peak = torch.cat((corr_t0.max(1, keepdim=True).values, corr_t1.max(1, keepdim=True).values), dim=1)
        return refined_t0, refined_t1, peak
