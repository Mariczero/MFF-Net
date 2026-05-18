import math
import torch
import torch.nn as nn
import torch.nn.functional as F
#
# def get_freq_indices(method):
#     """获取频率索引"""
#     assert method in ['top1','top2','top4','top8','top16','top32',
#                       'bot1','bot2','bot4','bot8','bot16','bot32',
#                       'low1','low2','low4','low8','low16','low32']
#     num_freq = int(method[3:])
#     if 'top' in method:
#         indices_x = [0, 0, 6, 0, 0, 1, 1, 4, 5, 1, 3, 0, 0, 0, 3, 2, 4, 6, 3, 5, 5, 2, 6, 5, 5, 3, 3, 4, 2, 2, 6, 1]
#         indices_y = [0, 1, 0, 5, 2, 0, 2, 0, 0, 6, 0, 4, 6, 3, 5, 2, 6, 3, 3, 3, 5, 1, 1, 2, 4, 2, 1, 1, 3, 0, 5, 3]
#     elif 'low' in method:
#         indices_x = [0, 0, 1, 1, 0, 2, 2, 1, 2, 0, 3, 4, 0, 1, 3, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 1, 2, 3, 4]
#         indices_y = [0, 1, 0, 1, 2, 0, 1, 2, 2, 3, 0, 0, 4, 3, 1, 5, 4, 3, 2, 1, 0, 6, 5, 4, 3, 2, 1, 0, 6, 5, 4, 3]
#     else:
#         raise NotImplementedError
#     return indices_x[:num_freq], indices_y[:num_freq]
#
# class MultiFrequencyChannelAttention(nn.Module):
#     def __init__(self, in_channels, dct_h, dct_w, frequency_branches=16, frequency_selection='top', reduction=16):
#         super(MultiFrequencyChannelAttention, self).__init__()
#         self.num_freq = frequency_branches
#         self.dct_h, self.dct_w = dct_h, dct_w
#
#         mapper_x, mapper_y = get_freq_indices(frequency_selection + str(frequency_branches))
#         self.num_split = len(mapper_x)
#         self.mapper_x = [x * (dct_h // 7) for x in mapper_x]
#         self.mapper_y = [y * (dct_w // 7) for y in mapper_y]
#
#         # 初始化DCT权重
#         for i in range(frequency_branches):
#             self.register_buffer(f'dct_weight_{i}', self.get_dct_filter(dct_h, dct_w, self.mapper_x[i], self.mapper_y[i], in_channels))
#
#         self.fc = nn.Sequential(
#             nn.Conv2d(in_channels, in_channels // reduction, 1),
#             nn.ReLU(inplace=False),
#             nn.Conv2d(in_channels // reduction, in_channels, 1)
#         )
#         self.avg_pool = nn.AdaptiveAvgPool2d(1)
#         self.max_pool = nn.AdaptiveMaxPool2d(1)
#
#     def get_dct_filter(self, tile_size_x, tile_size_y, mapper_x, mapper_y, in_channels):
#         dct_filter = torch.zeros(in_channels, tile_size_x, tile_size_y)
#         for t_x in range(tile_size_x):
#             for t_y in range(tile_size_y):
#                 dct_filter[:, t_x, t_y] = self.build_filter(t_x, mapper_x, tile_size_x) * self.build_filter(t_y, mapper_y, tile_size_y)
#         return dct_filter
#
#     def build_filter(self, pos, freq, size):
#         result = math.cos(math.pi * freq * (pos + 0.5) / size) / math.sqrt(size)
#         return result * math.sqrt(2) if freq != 0 else result
#
#     def forward(self, x):
#         batch_size, C, H, W = x.shape
#         if H != self.dct_h or W != self.dct_w:
#             x = F.adaptive_avg_pool2d(x, (self.dct_h, self.dct_w))
#
#         avg_out, max_out = 0, 0
#         for i in range(self.num_freq):
#             dct_weight = getattr(self, f'dct_weight_{i}')
#             x_pooled = x * dct_weight
#             avg_out += self.avg_pool(x_pooled)
#             max_out += self.max_pool(x_pooled)
#         avg_out = self.fc(avg_out / self.num_freq).view(batch_size, C, 1, 1)
#         max_out = self.fc(max_out / self.num_freq).view(batch_size, C, 1, 1)
#         return x * torch.sigmoid(avg_out + max_out)
#
#
# class MultiScaleSpatialAttention(nn.Module):
#     def __init__(self, in_channels):
#         super(MultiScaleSpatialAttention, self).__init__()
#         self.conv1 = nn.Conv2d(in_channels, in_channels // 2, 1)
#         self.conv3 = nn.Conv2d(in_channels // 2, in_channels // 2, 3, padding=1)
#         self.conv5 = nn.Conv2d(in_channels // 2, in_channels // 2, 5, padding=2)
#         self.conv7 = nn.Conv2d(in_channels // 2, in_channels // 2, 7, padding=3)
#         self.conv_out = nn.Conv2d(in_channels * 2, in_channels, 1)
#
#     def forward(self, x):
#         x1 = self.conv1(x)
#         x3 = self.conv3(x1)
#         x5 = self.conv5(x1)
#         x7 = self.conv7(x1)
#         multi_scale_features = torch.cat([x3, x5, x7], dim=1)
#         out = self.conv_out(torch.cat([x, multi_scale_features], dim=1))
#         return out
#
# class UpsampleBlock(nn.Module):
#     def __init__(self, in_channels, out_channels, skip_channels, scale_branches=2, frequency_branches=16):
#         super(UpsampleBlock, self).__init__()
#         self.conv1 = nn.Sequential(
#             nn.Conv2d(in_channels + skip_channels, out_channels, kernel_size=3, padding=1),
#             nn.BatchNorm2d(out_channels),
#             nn.ReLU(inplace=False)
#         )
#         self.mfca = MultiFrequencyChannelAttention(out_channels, dct_h=56, dct_w=56, frequency_branches=frequency_branches)
#         self.mssa = MultiScaleSpatialAttention(out_channels)
#
#         self.conv2 = nn.Sequential(
#             nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
#             nn.BatchNorm2d(out_channels),
#             nn.ReLU(inplace=False)
#         )
#
#     def forward(self, x, skip_connection):
#         x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
#         x = torch.cat([x, skip_connection], dim=1)
#         x = self.conv1(x)
#         x = self.mfca(x)
#         x = self.mssa(x)
#         x = self.conv2(x)
#         return x
#
#
# import math
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# torch.autograd.set_detect_anomaly(True)
# def get_freq_indices(method):
#     assert method in ['top1','top2','top4','top8','top16','top32',
#                       'bot1','bot2','bot4','bot8','bot16','bot32',
#                       'low1','low2','low4','low8','low16','low32']
#     num_freq = int(method[3:])
#     if 'top' in method:
#         all_top_indices_x = [0,0,6,0,0,1,1,4,5,1,3,0,0,0,3,2,4,6,3,5,5,2,6,5,5,3,3,4,2,2,6,1]
#         all_top_indices_y = [0,1,0,5,2,0,2,0,0,6,0,4,6,3,5,2,6,3,3,3,5,1,1,2,4,2,1,1,3,0,5,3]
#         mapper_x = all_top_indices_x[:num_freq]
#         mapper_y = all_top_indices_y[:num_freq]
#     elif 'low' in method:
#         all_low_indices_x = [0,0,1,1,0,2,2,1,2,0,3,4,0,1,3,0,1,2,3,4,5,0,1,2,3,4,5,6,1,2,3,4]
#         all_low_indices_y = [0,1,0,1,2,0,1,2,2,3,0,0,4,3,1,5,4,3,2,1,0,6,5,4,3,2,1,0,6,5,4,3]
#         mapper_x = all_low_indices_x[:num_freq]
#         mapper_y = all_low_indices_y[:num_freq]
#     elif 'bot' in method:
#         all_bot_indices_x = [6,1,3,3,2,4,1,2,4,4,5,1,4,6,2,5,6,1,6,2,2,4,3,3,5,5,6,2,5,5,3,6]
#         all_bot_indices_y = [6,4,4,6,6,3,1,4,4,5,6,5,2,2,5,1,4,3,5,0,3,1,1,2,4,2,1,1,5,3,3,3]
#         mapper_x = all_bot_indices_x[:num_freq]
#         mapper_y = all_bot_indices_y[:num_freq]
#     else:
#         raise NotImplementedError
#     return mapper_x, mapper_y



# class MultiFrequencyChannelAttention(nn.Module):
#     def __init__(self,
#                  in_channels,
#                  dct_h, dct_w,
#                  frequency_branches=16,
#                  frequency_selection='top',
#                  reduction=16):
#         super(MultiFrequencyChannelAttention, self).__init__()
#
#         assert frequency_branches in [1, 2, 4, 8, 16, 32]
#         frequency_selection = frequency_selection + str(frequency_branches)
#
#         self.num_freq = frequency_branches
#         self.dct_h = dct_h
#         self.dct_w = dct_w
#
#         mapper_x, mapper_y = get_freq_indices(frequency_selection)
#         self.num_split = len(mapper_x)
#         mapper_x = [temp_x * (dct_h // 7) for temp_x in mapper_x]
#         mapper_y = [temp_y * (dct_w // 7) for temp_y in mapper_y]
#
#         assert len(mapper_x) == len(mapper_y)
#
#         # 固定的 DCT 初始化
#         for freq_idx in range(frequency_branches):
#             self.register_buffer('dct_weight_{}'.format(freq_idx),
#                                  self.get_dct_filter(dct_h, dct_w,
#                                                      mapper_x[freq_idx],
#                                                      mapper_y[freq_idx],
#                                                      in_channels))
#
#         self.fc = nn.Sequential(
#             nn.Conv2d(in_channels, in_channels // reduction, kernel_size=1, stride=1, padding=0, bias=False),
#             nn.ReLU(inplace=False),
#             nn.Conv2d(in_channels // reduction, in_channels, kernel_size=1, stride=1, padding=0, bias=False))
#
#         self.average_channel_pooling = nn.AdaptiveAvgPool2d(1)
#         self.max_channel_pooling = nn.AdaptiveMaxPool2d(1)
#
#     def forward(self, x):
#         batch_size, C, H, W = x.shape
#
#         x_pooled = x
#
#         if H != self.dct_h or W != self.dct_w:
#             x_pooled = torch.nn.functional.adaptive_avg_pool2d(x, (self.dct_h, self.dct_w))
#
#         multi_spectral_feature_avg, multi_spectral_feature_max, multi_spectral_feature_min = 0, 0, 0
#         for name, params in self.state_dict().items():
#             if 'dct_weight' in name:
#                 x_pooled_spectral = x_pooled * params
#                 multi_spectral_feature_avg += self.average_channel_pooling(x_pooled_spectral)
#                 multi_spectral_feature_max += self.max_channel_pooling(x_pooled_spectral)
#                 multi_spectral_feature_min += -self.max_channel_pooling(-x_pooled_spectral)
#         multi_spectral_feature_avg = multi_spectral_feature_avg / self.num_freq
#         multi_spectral_feature_max = multi_spectral_feature_max / self.num_freq
#         multi_spectral_feature_min = multi_spectral_feature_min / self.num_freq
#
#         multi_spectral_avg_map = self.fc(multi_spectral_feature_avg).view(batch_size, C, 1, 1)
#         multi_spectral_max_map = self.fc(multi_spectral_feature_max).view(batch_size, C, 1, 1)
#         multi_spectral_min_map = self.fc(multi_spectral_feature_min).view(batch_size, C, 1, 1)
#
#         multi_spectral_attention_map = torch.sigmoid(multi_spectral_avg_map + multi_spectral_max_map + multi_spectral_min_map)
#
#         return x * multi_spectral_attention_map.expand_as(x)
#
#     def get_dct_filter(self, tile_size_x, tile_size_y, mapper_x, mapper_y, in_channels):
#         dct_filter = torch.zeros(in_channels, tile_size_x, tile_size_y)
#
#         for t_x in range(tile_size_x):
#             for t_y in range(tile_size_y):
#                 dct_filter[:, t_x, t_y] = self.build_filter(t_x, mapper_x, tile_size_x) * self.build_filter(t_y, mapper_y, tile_size_y)
#
#         return dct_filter
#
#     def build_filter(self, pos, freq, POS):
#         result = math.cos(math.pi * freq * (pos + 0.5) / POS) / math.sqrt(POS)
#         if freq == 0:
#             return result
#         else:
#             return result * math.sqrt(2)
#DCT
# class MultiFrequencyChannelAttention(nn.Module):
#     def __init__(self,
#                  in_channels,
#                  frequency_branches=16,
#                  frequency_selection='top',
#                  reduction=16):
#         super(MultiFrequencyChannelAttention, self).__init__()
#         self.frequency_branches = frequency_branches
#         self.frequency_selection = frequency_selection + str(frequency_branches)
#         self.reduction = reduction
#         self.in_channels = in_channels
#
#         self.fc = nn.Sequential(
#             nn.Conv2d(in_channels, in_channels // reduction, kernel_size=1, stride=1, padding=0, bias=False),
#             nn.ReLU(inplace=False),
#             nn.Conv2d(in_channels // reduction, in_channels, kernel_size=1, stride=1, padding=0, bias=False))
#
#         self.average_channel_pooling = nn.AdaptiveAvgPool2d(1)
#         self.max_channel_pooling = nn.AdaptiveMaxPool2d(1)
#
#     def forward(self, x, dct_h, dct_w):
#         batch_size, C, H, W = x.shape
#
#         if H != dct_h or W != dct_w:
#             x_pooled = F.adaptive_avg_pool2d(x, (dct_h, dct_w))
#         else:
#             x_pooled = x
#
#         mapper_x, mapper_y = get_freq_indices(self.frequency_selection)
#         mapper_x = [temp_x * (dct_h // 7) for temp_x in mapper_x]
#         mapper_y = [temp_y * (dct_w // 7) for temp_y in mapper_y]
#
#         # 生成 DCT 滤波器
#         dct_filters = []
#         for freq_idx in range(self.frequency_branches):
#             dct_filter = self.get_dct_filter(dct_h, dct_w,
#                                              mapper_x[freq_idx],
#                                              mapper_y[freq_idx],
#                                              self.in_channels)
#             dct_filters.append(dct_filter.to(x.device))
#
#         # 计算多频特征
#         multi_spectral_feature_avg = 0
#         multi_spectral_feature_max = 0
#         multi_spectral_feature_min = 0
#         for dct_filter in dct_filters:
#             x_pooled_spectral = x_pooled * dct_filter
#             multi_spectral_feature_avg = multi_spectral_feature_avg+self.average_channel_pooling(x_pooled_spectral)
#             multi_spectral_feature_max =multi_spectral_feature_max+ self.max_channel_pooling(x_pooled_spectral)
#             negative_pooled = -self.max_channel_pooling(-x_pooled_spectral)
#             multi_spectral_feature_min = multi_spectral_feature_min + negative_pooled
#
#         multi_spectral_feature_avg /= self.frequency_branches
#         multi_spectral_feature_max /= self.frequency_branches
#         multi_spectral_feature_min /= self.frequency_branches
#
#         multi_spectral_avg_map = self.fc(multi_spectral_feature_avg).view(batch_size, C, 1, 1)
#         multi_spectral_max_map = self.fc(multi_spectral_feature_max).view(batch_size, C, 1, 1)
#         multi_spectral_min_map = self.fc(multi_spectral_feature_min).view(batch_size, C, 1, 1)
#
#         multi_spectral_attention_map = torch.sigmoid(
#             multi_spectral_avg_map + multi_spectral_max_map + multi_spectral_min_map)
#
#         return x * multi_spectral_attention_map.expand_as(x)
#
#     def get_dct_filter(self, tile_size_x, tile_size_y, mapper_x, mapper_y, in_channels):
#         dct_filter = torch.zeros(in_channels, tile_size_x, tile_size_y)
#
#         for t_x in range(tile_size_x):
#             for t_y in range(tile_size_y):
#                 dct_filter[:, t_x, t_y] = self.build_filter(t_x, mapper_x, tile_size_x) * self.build_filter(t_y, mapper_y, tile_size_y)
#
#         return dct_filter
#
#     def build_filter(self, pos, freq, POS):
#         result = math.cos(math.pi * freq * (pos + 0.5) / POS) / math.sqrt(POS)
#         if freq == 0:
#             return result
#         else:
#             return result * math.sqrt(2)
#
# class MFMSAttentionBlock(nn.Module):
#     def __init__(self,
#                  in_channels,
#                  scale_branches=2,
#                  frequency_branches=16,
#                  frequency_selection='top',
#                  block_repetition=1,
#                  min_channel=64,
#                  min_resolution=8,
#                  groups=32):
#         super(MFMSAttentionBlock, self).__init__()
#
#         self.scale_branches = scale_branches
#         self.frequency_branches = frequency_branches
#         self.block_repetition = block_repetition
#         self.min_channel = min_channel
#         self.min_resolution = min_resolution
#
#         self.multi_scale_branches = nn.ModuleList([])
#         for scale_idx in range(scale_branches):
#             inter_channel = in_channels // 2 ** scale_idx
#             if inter_channel < self.min_channel:
#                 inter_channel = self.min_channel
#
#             self.multi_scale_branches.append(nn.Sequential(
#                 nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1 + scale_idx, dilation=1 + scale_idx, groups=groups, bias=False),
#                 nn.BatchNorm2d(in_channels), nn.ReLU(inplace=False),
#                 nn.Conv2d(in_channels, inter_channel, kernel_size=1, stride=1, padding=0, bias=False),
#                 nn.BatchNorm2d(inter_channel), nn.ReLU(inplace=False)
#             ))
#
#         # 移除固定的 c2wh 字典
#         # self.c2wh = dict([(32, 112), (64, 56), (128, 28), (256, 14), (512, 7)])
#
#         self.multi_frequency_branches = nn.ModuleList([])
#         self.multi_frequency_branches_conv1 = nn.ModuleList([])
#         self.multi_frequency_branches_conv2 = nn.ModuleList([])
#         self.alpha_list = nn.ParameterList([nn.Parameter(torch.ones(1)) for _ in range(scale_branches)])
#         self.beta_list = nn.ParameterList([nn.Parameter(torch.ones(1)) for _ in range(scale_branches)])
#
#         for scale_idx in range(scale_branches):
#             inter_channel = in_channels // 2 ** scale_idx
#             if inter_channel < self.min_channel:
#                 inter_channel = self.min_channel
#
#             if frequency_branches > 0:
#                 self.multi_frequency_branches.append(
#                     MultiFrequencyChannelAttention(inter_channel, frequency_branches=frequency_branches, frequency_selection=frequency_selection))
#             self.multi_frequency_branches_conv1.append(
#                 nn.Sequential(
#                     nn.Conv2d(inter_channel, 1, kernel_size=1, stride=1, padding=0, bias=False),
#                     nn.Sigmoid()))
#             self.multi_frequency_branches_conv2.append(
#                 nn.Sequential(
#                     nn.Conv2d(inter_channel, in_channels, kernel_size=3, stride=1, padding=1, bias=False),
#                     nn.BatchNorm2d(in_channels), nn.ReLU(inplace=False)))
#
#     def forward(self, x):
#         batch_size, C, H, W = x.size()  # 获取特征图尺寸
#
#         feature_aggregation = 0
#         for scale_idx in range(self.scale_branches):
#             # 处理多尺度特征
#             if int(H // 2 ** scale_idx) >= self.min_resolution:
#                 feature = F.avg_pool2d(x, kernel_size=2 ** scale_idx, stride=2 ** scale_idx, padding=0)
#             else:
#                 feature = x
#
#             feature = self.multi_scale_branches[scale_idx](feature)
#
#             if self.frequency_branches > 0:
#                 # 在这里传入特征图的尺寸
#                 dct_h, dct_w = feature.size(2), feature.size(3)
#                 feature = self.multi_frequency_branches[scale_idx](feature, dct_h=dct_h, dct_w=dct_w)
#
#             spatial_attention_map = self.multi_frequency_branches_conv1[scale_idx](feature)
#             feature = self.multi_frequency_branches_conv2[scale_idx](
#                 feature * (1 - spatial_attention_map) * self.alpha_list[scale_idx] +
#                 feature * spatial_attention_map * self.beta_list[scale_idx])
#
#             if (x.shape[2] != feature.shape[2]) or (x.shape[3] != feature.shape[3]):
#                 feature = F.interpolate(feature, size=(H, W), mode='bilinear', align_corners=False)
#             feature_aggregation = feature_aggregation + feature
#         feature_aggregation = feature_aggregation / self.scale_branches
#         feature_aggregation = x+feature_aggregation
#
#         return feature_aggregation
#
# class UpsampleBlock(nn.Module):
#     def __init__(self,
#                  in_channels,
#                  out_channels,
#                  skip_connection_channels,
#                  scale_branches=2,
#                  frequency_branches=16,
#                  frequency_selection='top',
#                  block_repetition=1,
#                  min_channel=64,
#                  min_resolution=8):
#         super(UpsampleBlock, self).__init__()
#
#         in_channels = in_channels + skip_connection_channels
#         self.conv1 = nn.Sequential(
#             nn.Conv2d(in_channels, out_channels, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
#             nn.BatchNorm2d(out_channels), nn.ReLU(inplace=False))
#
#         self.attention_layer = MFMSAttentionBlock(out_channels, scale_branches, frequency_branches, frequency_selection, block_repetition, min_channel, min_resolution)
#
#         self.conv2 = nn.Sequential(
#             nn.Conv2d(out_channels, out_channels, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
#             nn.BatchNorm2d(out_channels), nn.ReLU(inplace=False))
#
#     def forward(self, x, skip_connection=None):
#         x = F.interpolate(x, size=None, scale_factor=2, mode='bilinear', align_corners=False)
#         if skip_connection is not None:
#             x = torch.cat([x, skip_connection], dim=1)
#         else:
#             x = torch.cat([x], dim=1)  # 或者直接使用 x，不进行拼接
#         x = self.conv1(x)
#         x = self.attention_layer(x)
#         x = self.conv2(x)
#         return x
#
#
# class MFMSDecoder(nn.Module):
#     def __init__(self,
#                  in_channels_list,
#                  decoder_channels_list,
#                  num_classes,
#                  scale_branches=2,
#                  frequency_branches=16,
#                  frequency_selection='top',
#                  block_repetition=1,
#                  min_channel=64,
#                  min_resolution=8):
#         super(MFMSDecoder, self).__init__()
#
#         self.decoder_stages = nn.ModuleList()
#         for idx in range(len(in_channels_list)):
#             in_channels = in_channels_list[idx]
#             out_channels = decoder_channels_list[idx]
#             self.decoder_stages.append(
#                 UpsampleBlock(
#                     in_channels,
#                     out_channels,
#                     skip_connection_channels=0,  # 不需要跳跃连接
#                     scale_branches=scale_branches,
#                     frequency_branches=frequency_branches,
#                     frequency_selection=frequency_selection,
#                     block_repetition=block_repetition,
#                     min_channel=min_channel,
#                     min_resolution=min_resolution
#                 )
#             )
#
#         self.final_conv = nn.Conv2d(decoder_channels_list[-1], num_classes, kernel_size=1)
#
#     def forward(self, features):
#         x = features[0]
#         for idx in range(len(self.decoder_stages)):
#             x = self.decoder_stages[idx](x)
#             if idx + 1 < len(features):
#                 x = x + features[idx + 1]  # 融合来自编码器的特征
#
#         x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=True)
#         x = self.final_conv(x)
#         return x


import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import torch.fft as fft

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# class DCTTransform(nn.Module):
#     def __init__(self, levels=3, frequency_branches=3):
#         super(DCTTransform, self).__init__()
#         self.levels = levels
#         self.frequency_branches = frequency_branches
#
#     def forward(self, x):
#         coeffs = []
#         current = x
#         for _ in range(self.levels):
#             # 获取当前输入的组数
#             groups = current.shape[1]
#
#             # 对每个组进行2D离散余弦变换（DCT）
#             x_dct = self.dct_2d(current)
#
#             # 将变换结果分为多个频率分支
#             frequency_branches = self.generate_frequency_branches(x_dct)
#
#             # 将生成的多个频率分量添加到细节分量中
#             coeffs.extend(frequency_branches)
#
#             # 当前输出作为下一层输入
#             current = x_dct  # 进行下一层分解
#
#         # 确保细节分量的数量与期望的frequency_branches匹配
#         if len(coeffs) != self.frequency_branches * self.levels:
#             raise ValueError(f"frequency_branches={self.frequency_branches} 与细节分量数量={len(coeffs)} 不匹配")
#
#         return coeffs  # 返回所有细节分量
#
#     def dct_2d(self, x):
#         """
#         对每个样本进行2D DCT变换。
#         """
#         # 确保输入张量在CUDA上
#         device = x.device
#
#         # 分别对每个样本的每一行和每一列应用DCT
#         dct_x = self.dct_1d(x, dim=-1).to(device)  # 对行进行DCT
#         dct_x = self.dct_1d(dct_x, dim=-2).to(device)  # 对列进行DCT
#         return dct_x
#
#     def dct_1d(self, x, dim=-1):
#         """
#         对一个维度应用DCT变换。
#         """
#         # 获取DCT变换的大小
#         N = x.shape[dim]
#         device = x.device  # 获取设备
#
#         # 生成DCT变换矩阵，并确保它在正确的设备上
#         cos_matrix = torch.cos(math.pi / N * torch.arange(N).view(-1, 1) * (2 * torch.arange(N) + 1)).to(device)
#
#         # 对输入数据应用DCT公式
#         return torch.matmul(x, cos_matrix)
#
#     def generate_frequency_branches(self, dct_x):
#         """
#         根据DCT的结果生成多个频率分支，模拟不同的频率带。
#         """
#         frequency_branches = []
#
#         # 可以根据需要的频率带范围，进行简单的低频/高频划分（例如：分为低频、中频、高频）
#         # 这里假设返回三个频率分支
#         low_freq = dct_x.clone()  # 低频分量
#         mid_freq = dct_x.clone()  # 中频分量
#         high_freq = dct_x.clone()  # 高频分量
#
#         # 这里可以应用不同的过滤器来分别提取低频、中频和高频
#         # 目前假设简单地划分这些分量，您可以根据需要进行调整
#         frequency_branches = [low_freq, mid_freq, high_freq]
#
#         return frequency_branches

#
# class LaplaceTransform(nn.Module):
#     def __init__(self, levels=3, frequency_branches=3):
#         super(LaplaceTransform, self).__init__()
#         self.levels = levels
#         self.frequency_branches = frequency_branches
#
#         # 定义拉普拉斯算子
#         self.laplace_kernel = torch.tensor([[0.0, 1.0, 0.0],
#                                             [1.0, -4.0, 1.0],
#                                             [0.0, 1.0, 0.0]], dtype=torch.float32).unsqueeze(0).unsqueeze(0)
#         self.laplace_kernel = self.laplace_kernel / 4.0  # 归一化系数
#
#     def forward(self, x):
#         coeffs = []
#         current = x
#         for _ in range(self.levels):
#             # 获取当前输入的组数
#             groups = current.shape[1]
#
#             # 为每个组重复拉普拉斯算子
#             laplace_kernel = self.laplace_kernel.repeat(groups, 1, 1, 1)
#
#             # 将laplace_kernel移到与输入相同的设备
#             laplace_kernel = laplace_kernel.to(current.device)
#
#             # 应用拉普拉斯算子进行卷积操作
#             x_laplace = F.conv2d(current, laplace_kernel, padding=1, groups=groups)
#
#             # 在每一层生成多个频率分支
#             # 如果frequency_branches > 1，可以扩展为多个频率带（例如通过重复、降采样或增加不同的卷积层）
#             frequency_branches = [x_laplace] * self.frequency_branches  # 在此假设每层的频率分支与拉普拉斯结果相同
#
#             coeffs.extend(frequency_branches)
#
#             # 当前输出作为下一层输入
#             current = x_laplace  # 进行下一层分解
#
#         # 确保细节分量的数量与期望匹配
#         if len(coeffs) != self.frequency_branches * self.levels:
#             raise ValueError(f"frequency_branches={self.frequency_branches} 与细节分量数量={len(coeffs)} 不匹配")
#
#         return coeffs  # 返回所有细节分量
class HaarWaveletTransform(nn.Module):
    def __init__(self, levels=3):
        super(HaarWaveletTransform, self).__init__()
        self.levels = levels
        # 定义Haar小波滤波器
        self.register_buffer('low_filter', torch.tensor([1, 1], dtype=torch.float32) / math.sqrt(2))
        self.register_buffer('high_filter', torch.tensor([1, -1], dtype=torch.float32) / math.sqrt(2))

    def forward(self, x):
        coeffs = []
        current = x
        for _ in range(self.levels):
            # 获取当前输入的组数
            groups = current.shape[1]

            # 检查输入张量的大小，动态调整卷积核和 stride
            stride_h = 2 if current.shape[2] >= 2 else 1
            stride_w = 2 if current.shape[3] >= 2 else 1

            # 动态调整滤波器大小（横向和纵向分别调整）
            low_filter = self.low_filter.view(1, 1, 1, -1).repeat(groups, 1, 1, 1)  # [groups, 1, 1, 2]
            high_filter = self.high_filter.view(1, 1, 1, -1).repeat(groups, 1, 1, 1)  # [groups, 1, 1, 2]

            if current.shape[3] < 2:  # 如果宽度过小，裁剪滤波器
                low_filter = low_filter[:, :, :, :current.shape[3]]
                high_filter = high_filter[:, :, :, :current.shape[3]]

            # 水平方向卷积
            x_low = F.conv2d(current, low_filter, stride=(1, stride_w), padding=0, groups=groups)
            x_high = F.conv2d(current, high_filter, stride=(1, stride_w), padding=0, groups=groups)

            # 动态调整垂直方向的滤波器
            low_filter_v = self.low_filter.view(1, 1, -1, 1).repeat(groups, 1, 1, 1)  # [groups, 1, 2, 1]
            high_filter_v = self.high_filter.view(1, 1, -1, 1).repeat(groups, 1, 1, 1)  # [groups, 1, 2, 1]

            if current.shape[2] < 2:  # 如果高度过小，裁剪滤波器
                low_filter_v = low_filter_v[:, :, :current.shape[2], :]
                high_filter_v = high_filter_v[:, :, :current.shape[2], :]

            # 垂直方向卷积
            cA = F.conv2d(x_low, low_filter_v, stride=(stride_h, 1), padding=0, groups=groups)
            cH = F.conv2d(x_low, high_filter_v, stride=(stride_h, 1), padding=0, groups=groups)
            cV = F.conv2d(x_high, low_filter_v, stride=(stride_h, 1), padding=0, groups=groups)
            cD = F.conv2d(x_high, high_filter_v, stride=(stride_h, 1), padding=0, groups=groups)

            # 如果输入尺寸不足，停止分解
            if cA.shape[2] < 1 or cA.shape[3] < 1:
                break

            coeffs.extend([cH, cV, cD])
            current = cA  # 进行下一层分解

        return coeffs  # 返回所有细节分量

# class HaarWaveletTransform(nn.Module):
#     def __init__(self, levels=3):
#         super(HaarWaveletTransform, self).__init__()
#         self.levels = levels
#         # 定义Haar小波滤波器
#         self.register_buffer('low_filter', torch.tensor([1, 1], dtype=torch.float32) / math.sqrt(2))
#         self.register_buffer('high_filter', torch.tensor([1, -1], dtype=torch.float32) / math.sqrt(2))
#
#     def forward(self, x):
#         coeffs = []
#         current = x
#         for _ in range(self.levels):
#             # 获取当前输入的组数
#             groups = current.shape[1]
#
#             # 为每个组复制低通滤波器和高通滤波器
#             low_filter = self.low_filter.view(1, 1, 1, -1).repeat(groups, 1, 1, 1)  # 形状：[groups, 1, 1, 2]
#             high_filter = self.high_filter.view(1, 1, 1, -1).repeat(groups, 1, 1, 1)  # 形状：[groups, 1, 1, 2]
#
#             # 水平方向卷积
#             x_low = F.conv2d(current, low_filter, stride=2, padding=0, groups=groups)
#             x_high = F.conv2d(current, high_filter, stride=2, padding=0, groups=groups)
#
#             # 为垂直方向卷积复制滤波器
#             low_filter_v = self.low_filter.view(1, 1, -1, 1).repeat(groups, 1, 1, 1)  # 形状：[groups, 1, 2, 1]
#             high_filter_v = self.high_filter.view(1, 1, -1, 1).repeat(groups, 1, 1, 1)  # 形状：[groups, 1, 2, 1]
#
#             # 垂直方向卷积
#             cA = F.conv2d(x_low, low_filter_v, stride=2, padding=0, groups=groups)
#             cH = F.conv2d(x_low, high_filter_v, stride=2, padding=0, groups=groups)
#             cV = F.conv2d(x_high, low_filter_v, stride=2, padding=0, groups=groups)
#             cD = F.conv2d(x_high, high_filter_v, stride=2, padding=0, groups=groups)
#
#             coeffs.extend([cH, cV, cD])
#             current = cA  # 进行下一层分解
#
#         return coeffs  # 返回所有细节分量

# class FourierTransform(nn.Module):
#     def __init__(self, levels=3):
#         super(FourierTransform, self).__init__()
#         self.levels = levels
#
#     def forward(self, x):
#         coeffs = []
#         current = x
#
#         for _ in range(self.levels):
#             # 获取当前输入的形状
#             b, c, h, w = current.shape
#
#             # 进行快速傅里叶变换
#             freq = fft.fft2(current, norm='ortho')
#
#             # 低频分量（中心部分）
#             low_freq = torch.zeros_like(freq)
#             center_h, center_w = h // 2, w // 2
#             low_freq[:, :, :center_h, :center_w] = freq[:, :, :center_h, :center_w]
#
#             # 高频分量（去除低频部分）
#             high_freq = freq - low_freq
#
#             # 傅里叶逆变换恢复空间域的分量
#             low_freq_spatial = fft.ifft2(low_freq, norm='ortho').real
#             high_freq_spatial = fft.ifft2(high_freq, norm='ortho').real
#
#             # 分解的高频分量 (水平、垂直、对角)
#             cH = high_freq_spatial[:, :, :h//2, :w//2]  # 模拟水平细节
#             cV = high_freq_spatial[:, :, :h//2, w//2:]  # 模拟垂直细节
#             cD = high_freq_spatial[:, :, h//2:, w//2:]  # 模拟对角细节
#
#             coeffs.extend([cH, cV, cD])
#
#             # 更新当前信号为低频分量，继续分解
#             current = low_freq_spatial[:, :, :h//2, :w//2]
#
#         return coeffs  # 返回所有细节分量

class MultiFrequencyChannelAttention(nn.Module):
    def __init__(self,
                 in_channels,
                 frequency_branches=9,  # 3 branches * 3 levels
                 reduction=16,
                 wavelet='haar',
                 levels=3):
        super(MultiFrequencyChannelAttention, self).__init__()
        self.frequency_branches = frequency_branches
        self.reduction = reduction
        self.in_channels = in_channels
        self.wavelet = wavelet
        self.levels = levels

        self.fc = nn.Sequential(
            nn.Conv2d(in_channels * frequency_branches, in_channels // reduction, kernel_size=1, stride=1, padding=0, bias=False),
            nn.ReLU(inplace=False),
            nn.Conv2d(in_channels // reduction, in_channels, kernel_size=1, stride=1, padding=0, bias=False)
        )

        self.average_channel_pooling = nn.AdaptiveAvgPool2d(1)
        self.max_channel_pooling = nn.AdaptiveMaxPool2d(1)
        # self.wavelet_transform = HaarWaveletTransform(levels=self.levels)

        self.wavelet_transform = HaarWaveletTransform(levels=self.levels)
    def forward(self, x):
        batch_size, C, H, W = x.shape

        # 进行小波分解
        detail_coeffs = self.wavelet_transform(x)  # [cH1, cV1, cD1, cH2, cV2, cD2, cH3, cV3, cD3]

        # 确保 frequency_branches 与生成的细节分量数量一致
        if self.frequency_branches != len(detail_coeffs):
            raise ValueError(f"frequency_branches={self.frequency_branches} 与细节分量数量={len(detail_coeffs)} 不匹配")

        # 找到最大的空间尺寸
        target_H, target_W = detail_coeffs[0].shape[2], detail_coeffs[0].shape[3]

        # 对所有细节分量进行上采样到目标尺寸
        upsampled_coeffs = []
        for coeff in detail_coeffs:
            if coeff.shape[2] != target_H or coeff.shape[3] != target_W:
                coeff = F.interpolate(coeff, size=(target_H, target_W), mode='bilinear', align_corners=False)
            upsampled_coeffs.append(coeff)

        # 将细节分量沿通道维度拼接
        detail_coeffs = torch.cat(upsampled_coeffs, dim=1)  # 形状：[B, C * 9, H, W]


        multi_spectral_feature_avg = self.average_channel_pooling(detail_coeffs)
        multi_spectral_feature_max = self.max_channel_pooling(detail_coeffs)
        multi_spectral_feature_min = -self.max_channel_pooling(-detail_coeffs)

        # 按频率分支数量归一化
        multi_spectral_feature_avg /= self.frequency_branches
        multi_spectral_feature_max /= self.frequency_branches
        multi_spectral_feature_min /= self.frequency_branches

        # 通过全连接层
        multi_spectral_avg_map = self.fc(multi_spectral_feature_avg).view(batch_size, C, 1, 1)
        multi_spectral_max_map = self.fc(multi_spectral_feature_max).view(batch_size, C, 1, 1)
        multi_spectral_min_map = self.fc(multi_spectral_feature_min).view(batch_size, C, 1, 1)

        # 组合注意力图
        multi_spectral_attention_map = torch.sigmoid(
            multi_spectral_avg_map + multi_spectral_max_map + multi_spectral_min_map
        )

        return x * multi_spectral_attention_map.expand_as(x)


class MFMSAttentionBlock(nn.Module):
    def __init__(self,
                 in_channels,
                 scale_branches=2,
                 frequency_branches=3,  # 3分支 * 3层
                 block_repetition=1,
                 min_channel=64,
                 min_resolution=8,
                 groups=32,
                 wavelet='haar',
                 levels=1):
        super(MFMSAttentionBlock, self).__init__()

        self.scale_branches = scale_branches
        self.frequency_branches = frequency_branches
        self.block_repetition = block_repetition
        self.min_channel = min_channel
        self.min_resolution = min_resolution
        self.levels = levels

        self.multi_scale_branches = nn.ModuleList([])
        for scale_idx in range(scale_branches):
            inter_channel = in_channels // 2 ** scale_idx
            if inter_channel < self.min_channel:
                inter_channel = self.min_channel

            self.multi_scale_branches.append(nn.Sequential(
                nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1 + scale_idx, dilation=1 + scale_idx, groups=groups, bias=False),
                nn.BatchNorm2d(in_channels),
                nn.ReLU(inplace=False),
                nn.Conv2d(in_channels, inter_channel, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(inter_channel),
                nn.ReLU(inplace=False)
            ))

        self.multi_frequency_branches = nn.ModuleList([])
        self.multi_frequency_branches_conv1 = nn.ModuleList([])
        self.multi_frequency_branches_conv2 = nn.ModuleList([])
        self.alpha_list = nn.ParameterList([nn.Parameter(torch.ones(1)) for _ in range(scale_branches)])
        self.beta_list = nn.ParameterList([nn.Parameter(torch.ones(1)) for _ in range(scale_branches)])

        for scale_idx in range(scale_branches):
            inter_channel = in_channels // 2 ** scale_idx
            if inter_channel < self.min_channel:
                inter_channel = self.min_channel

            if frequency_branches > 0:
                self.multi_frequency_branches.append(
                    MultiFrequencyChannelAttention(
                        inter_channel,
                        frequency_branches=frequency_branches,
                        reduction=16,
                        wavelet=wavelet,
                        levels=levels
                    )
                )
            self.multi_frequency_branches_conv1.append(
                nn.Sequential(
                    nn.Conv2d(inter_channel, 1, kernel_size=1, stride=1, padding=0, bias=False),
                    nn.Sigmoid()
                )
            )
            self.multi_frequency_branches_conv2.append(
                nn.Sequential(
                    nn.Conv2d(inter_channel, in_channels, kernel_size=3, stride=1, padding=1, bias=False),
                    nn.BatchNorm2d(in_channels),
                    nn.ReLU(inplace=False)
                )
            )

    def forward(self, x):
        batch_size, C, H, W = x.size()  # 获取特征图尺寸

        feature_aggregation = 0
        for scale_idx in range(self.scale_branches):
            # 处理多尺度特征
            if int(H // 2 ** scale_idx) >= self.min_resolution:
                feature = F.avg_pool2d(x, kernel_size=2 ** scale_idx, stride=2 ** scale_idx, padding=0)
            else:
                feature = x

            feature = self.multi_scale_branches[scale_idx](feature)

            if self.frequency_branches > 0:
                # Apply wavelet-based attention
                feature = self.multi_frequency_branches[scale_idx](feature)

            spatial_attention_map = self.multi_frequency_branches_conv1[scale_idx](feature)
            feature = self.multi_frequency_branches_conv2[scale_idx](
                feature * (1 - spatial_attention_map) * self.alpha_list[scale_idx] +
                feature * spatial_attention_map * self.beta_list[scale_idx]
            )

            if (x.shape[2] != feature.shape[2]) or (x.shape[3] != feature.shape[3]):
                feature = F.interpolate(feature, size=(H, W), mode='bilinear', align_corners=False)
            feature_aggregation = feature_aggregation + feature
        feature_aggregation = feature_aggregation / self.scale_branches
        feature_aggregation = x + feature_aggregation

        return feature_aggregation

class UpsampleBlock(nn.Module):
    def __init__(self,
                 in_channels,
                 out_channels,
                 skip_connection_channels,
                 scale_branches=2,
                 frequency_branches=3,  # 3分支 * 3层
                 block_repetition=1,
                 min_channel=64,
                 min_resolution=8,
                 wavelet='haar',
                 levels=1):
        super(UpsampleBlock, self).__init__()

        in_channels = in_channels + skip_connection_channels
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=False)
        )

        self.attention_layer = MFMSAttentionBlock(
            out_channels,
            scale_branches=scale_branches,
            frequency_branches=frequency_branches,
            block_repetition=block_repetition,
            min_channel=min_channel,
            min_resolution=min_resolution,
            wavelet=wavelet,
            levels=levels
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=False)
        )

    def forward(self, x, skip_connection=None):
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        if skip_connection is not None:
            x = torch.cat([x, skip_connection], dim=1)
        x = self.conv1(x)
        x = self.attention_layer(x)
        x = self.conv2(x)
        return x

class MFMSDecoder(nn.Module):
    def __init__(self,
                 in_channels_list,
                 decoder_channels_list,
                 num_classes,
                 scale_branches=2,
                 frequency_branches=3,  # 3分支 * 3层
                 block_repetition=1,
                 min_channel=64,
                 min_resolution=8,
                 wavelet='haar',
                 levels=1):
        super(MFMSDecoder, self).__init__()

        self.decoder_stages = nn.ModuleList()
        for idx in range(len(in_channels_list)):
            in_channels = in_channels_list[idx]
            out_channels = decoder_channels_list[idx]
            self.decoder_stages.append(
                UpsampleBlock(
                    in_channels,
                    out_channels,
                    skip_connection_channels=0,  # 如果需要跳跃连接，请调整此参数
                    scale_branches=scale_branches,
                    frequency_branches=frequency_branches,
                    block_repetition=block_repetition,
                    min_channel=min_channel,
                    min_resolution=min_resolution,
                    wavelet=wavelet,
                    levels=levels
                )
            )

        self.final_conv = nn.Conv2d(decoder_channels_list[-1], num_classes, kernel_size=1)

    def forward(self, features):
        x = features[0]
        for idx in range(len(self.decoder_stages)):
            x = self.decoder_stages[idx](x)
            if idx + 1 < len(features):
                x = x + features[idx + 1]  # 融合来自编码器的特征

        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=True)
        x = self.final_conv(x)
        return x

