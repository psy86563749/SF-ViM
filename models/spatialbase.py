import math
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import torchvision.models as models


class KeyQueryMap(torch.nn.Module):
    def __init__(self, channels, m):
        super(KeyQueryMap, self).__init__()
        self.l = torch.nn.Conv2d(channels, channels // m, 1)
        self.l_bn1x1 = nn.BatchNorm2d(channels // m)
        self.l_relu1x1 = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.l_relu1x1(self.l_bn1x1(self.l(x)))


class TriConv(torch.nn.Module):
    def __init__(self, channels, m):
        super(TriConv, self).__init__()
        self.l = torch.nn.Conv2d(channels, channels // m, 1)
        self.l_bn1x1 = nn.BatchNorm2d(channels // m)
        self.l_relu1x1 = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.l_relu1x1(self.l_bn1x1(self.l(x)))


class AppearanceComposability(torch.nn.Module):
    def __init__(self, k, padding, stride):
        super(AppearanceComposability, self).__init__()
        self.k = k
        self.unfold = torch.nn.Unfold(k, 1, padding, stride)

    def forward(self, x):
        key_map, query_map = x
        k = self.k
        key_map_unfold = self.unfold(key_map)
        query_map_unfold = self.unfold(query_map)
        key_map_unfold = key_map_unfold.view(
            key_map.shape[0], key_map.shape[1],
            -1,
            key_map_unfold.shape[-2] // key_map.shape[1])
        query_map_unfold = query_map_unfold.view(
            query_map.shape[0], query_map.shape[1],
            -1,
            query_map_unfold.shape[-2] // query_map.shape[1])
        return key_map_unfold * query_map_unfold[:, :, :, k ** 2 // 2:k ** 2 // 2 + 1]

"""
class DepenL(torch.nn.Module):
    def __init__(self, k, padding, stride):
        super(DepenL, self).__init__()
        self.k = k
        self.unfold = torch.nn.Unfold(k, 1, padding, stride)

    def forward(self, x):
        key_map, query_map = x
        k = self.k
        key_map_unfold = self.unfold(key_map)
        query_map_unfold = self.unfold(query_map)
        key_map_unfold = key_map_unfold.view(
            key_map.shape[0], key_map.shape[1],
            -1,
            key_map_unfold.shape[-2] // key_map.shape[1])
        query_map_unfold = query_map_unfold.view(
            query_map.shape[0], query_map.shape[1],
            -1,
            query_map_unfold.shape[-2] // query_map.shape[1])
        return key_map_unfold * query_map_unfold[:, :, :, k ** 2 // 2:k ** 2 // 2 + 1], key_map_unfold[:, :, :,
                                                                                     k ** 2 // 2:k ** 2 // 2 + 1] * query_map_unfold
"""


class DepenL(torch.nn.Module):
    def __init__(self, k, padding, stride):
        super(DepenL, self).__init__()
        self.k = k
        self.unfold = torch.nn.Unfold(k, 1, padding, stride)

    def forward(self, x):
        key_map, query_map = x
        k = self.k
        key_map_unfold = self.unfold(key_map)  # [B, C/m * k*k, L]
        query_map_unfold = self.unfold(query_map)

        # 重塑为 [B, C/m, L, k*k]
        key_map_unfold = key_map_unfold.view(
            key_map.shape[0], key_map.shape[1],
            -1,
            key_map_unfold.shape[-2] // key_map.shape[1]
        )
        query_map_unfold = query_map_unfold.view(
            query_map.shape[0], query_map.shape[1],
            -1,
            query_map_unfold.shape[-2] // query_map.shape[1]
        )

        mid = k ** 2 // 2  # 中心位置索引

        # 修正1：确保dlA和dlB维度一致
        dlA = key_map_unfold * query_map_unfold[:, :, :, mid:mid + 1]  # [B, C/m, L, 1]
        dlB = key_map_unfold[:, :, :, mid:mid + 1] * query_map_unfold  # [B, C/m, L, k*k]
        dlB = dlB.sum(dim=-1, keepdim=True)  # 合并k*k维度 -> [B, C/m, L, 1]

        return dlA, dlB  # 两个张量均为 [B, C/m, L, 1]

def combine_prior(appearance_kernel, geometry_kernel):
    return torch.nn.functional.softmax(appearance_kernel + geometry_kernel, dim=-1)


def two_way(A, B):
    return torch.nn.functional.softmax(A + B, dim=-1)

class DirPrior(torch.nn.Module):
    def __init__(self, k, channels, multiplier=0.5, dir_id='1'):
        super(DirPrior, self).__init__()
        self.channels = channels
        self.k = k
        self.dir_id = dir_id
        self.position = Dir_Gen(self.dir_id, self.k)
        self.l1 = torch.nn.Conv2d(1, int(multiplier * channels), 1)
        self.l2 = torch.nn.Conv2d(int(multiplier * channels), channels, 1)

    def forward(self, x):
        x = self.l2(torch.nn.functional.relu(self.l1(self.position.to(
            device=self.l1.weight.device, dtype=self.l1.weight.dtype))))
        return x.view(1, self.channels, 1, self.k ** 2)


def Dir_Gen(dir_id, k):
    if dir_id == '1':
        U_ones = torch.ones([1, k], dtype=torch.int)
        U_ones = U_ones.unsqueeze(-1)
        U_range = torch.arange(k, dtype=torch.int).unsqueeze(0)
        U_range = U_range.unsqueeze(1)
        U_channel = torch.matmul(U_ones, U_range)
        U_channel = U_channel.unsqueeze(0)
        U_channel = U_channel.float() / torch.max(U_channel)
        U_channel = U_channel * 2 - 1

        return U_channel

    elif dir_id == '2':
        D_ones = torch.ones([1, k], dtype=torch.int)
        D_ones = D_ones.unsqueeze(-1)
        D_range = torch.arange(k - 1, -1, -1, dtype=torch.int).unsqueeze(0)
        D_range = D_range.unsqueeze(1)
        D_channel = torch.matmul(D_ones, D_range)
        D_channel = D_channel.unsqueeze(0)
        D_channel = D_channel.float() / torch.max(D_channel)
        D_channel = D_channel * 2 - 1

        return D_channel

    elif dir_id == '3':
        L_ones = torch.ones([1, k], dtype=torch.int)
        L_ones = L_ones.unsqueeze(1)
        L_range = torch.arange(k, dtype=torch.int).unsqueeze(0)
        L_range = L_range.unsqueeze(-1)
        L_channel = torch.matmul(L_range, L_ones)
        L_channel = L_channel.unsqueeze(0)
        L_channel = L_channel.float() / torch.max(L_channel)
        L_channel = L_channel * 2 - 1

        return L_channel

    elif dir_id == '4':
        R_ones = torch.ones([1, k], dtype=torch.int)
        R_ones = R_ones.unsqueeze(1)
        R_range = torch.arange(k - 1, -1, -1, dtype=torch.int).unsqueeze(0)
        R_range = R_range.unsqueeze(-1)
        R_channel = torch.matmul(R_range, R_ones)
        R_channel = R_channel.unsqueeze(0)
        R_channel = R_channel.float() / torch.max(R_channel)
        R_channel = R_channel * 2 - 1

        return R_channel

    elif dir_id == '5':
        LU_ones_1 = torch.ones([k, k], dtype=torch.int)
        LU_ones_1 = torch.triu(LU_ones_1)
        LU_ones_2 = torch.ones([k, k], dtype=torch.int)
        LU_change = torch.arange(k - 1, -1, -1, dtype=torch.int)
        LU_ones_2[k - 1, :] = LU_change
        LU_channel = torch.matmul(LU_ones_1, LU_ones_2)
        LU_channel = LU_channel.unsqueeze(0)
        LU_channel = LU_channel.unsqueeze(0)
        LU_channel = LU_channel.float() / torch.max(LU_channel)
        LU_channel = LU_channel * 2 - 1

        return LU_channel

    elif dir_id == '6':
        RD_ones_1 = torch.ones([k, k], dtype=torch.int)
        RD_ones_1 = torch.triu(RD_ones_1)
        RD_ones_1 = torch.t(RD_ones_1)
        RD_ones_2 = torch.ones([k, k], dtype=torch.int)
        RD_change = torch.arange(k, dtype=torch.int)
        RD_ones_2[0, :] = RD_change
        RD_channel = torch.matmul(RD_ones_1, RD_ones_2)
        RD_channel = RD_channel.unsqueeze(0)
        RD_channel = RD_channel.unsqueeze(0)
        RD_channel = RD_channel.float() / torch.max(RD_channel)
        RD_channel = RD_channel * 2 - 1

        return RD_channel

    elif dir_id == '7':
        RU_ones_1 = torch.ones([k, k], dtype=torch.int)
        RU_ones_1 = torch.triu(RU_ones_1)
        RU_ones_2 = torch.ones([k, k], dtype=torch.int)
        RU_change = torch.arange(k, dtype=torch.int)
        RU_ones_2[k - 1, :] = RU_change
        RU_channel = torch.matmul(RU_ones_1, RU_ones_2)
        RU_channel = RU_channel.unsqueeze(0)
        RU_channel = RU_channel.unsqueeze(0)
        RU_channel = RU_channel.float() / torch.max(RU_channel)
        RU_channel = RU_channel * 2 - 1

        return RU_channel

    elif dir_id == '8':
        LD_ones_1 = torch.ones([k, k], dtype=torch.int)
        LD_ones_1 = torch.triu(LD_ones_1)
        LD_ones_1 = torch.t(LD_ones_1)
        LD_ones_2 = torch.ones([k, k], dtype=torch.int)
        LD_change = torch.arange(k - 1, -1, -1, dtype=torch.int)
        LD_ones_2[0, :] = LD_change
        LD_channel = torch.matmul(LD_ones_1, LD_ones_2)
        LD_channel = LD_channel.unsqueeze(0)
        LD_channel = LD_channel.unsqueeze(0)
        LD_channel = LD_channel.float() / torch.max(LD_channel)
        LD_channel = LD_channel * 2 - 1

        return LD_channel


class DirectionConvLayer(torch.nn.Module):
    def __init__(self, channels, o_channels, k=3, stride=1, m=1, padding=1, dir_id='1'):
        super(DirectionConvLayer, self).__init__()
        self.channels = channels
        self.k = k
        self.stride = stride
        self.m = m or 8
        self.padding = padding
        self.dir_id = dir_id
        self.kmap = KeyQueryMap(channels, self.m)
        self.qmap = KeyQueryMap(channels, self.m)
        self.ac = AppearanceComposability(k, padding, stride)
        self.gp = DirPrior(k, channels // m, dir_id=self.dir_id)
        self.unfold = torch.nn.Unfold(k, 1, padding, stride)
        self.final1x1 = torch.nn.Conv2d(channels, o_channels, 1)
        self.final_bn1x1 = nn.BatchNorm2d(o_channels)
        self.final_relu1x1 = nn.ReLU(inplace=True)

    def forward(self, x):
        gpk = self.gp(0)
        km = self.kmap(x)
        qm = self.qmap(x)
        ak = self.ac((km, qm))
        ck = combine_prior(ak, gpk)[:, None, :, :, :]
        x_unfold = self.unfold(x)
        x_unfold = x_unfold.view(x.shape[0], self.m, x.shape[1] // self.m,
                                 -1, x_unfold.shape[-2] // x.shape[1])
        pre_output = (ck * x_unfold).view(x.shape[0], x.shape[1], -1, x_unfold.shape[-2] // x_unfold.shape[1])
        h_out = (x.shape[2] + 2 * self.padding - 1 * (self.k - 1) - 1) // \
                self.stride + 1
        w_out = (x.shape[3] + 2 * self.padding - 1 * (self.k - 1) - 1) // \
                self.stride + 1
        pre_output = torch.sum(pre_output, axis=-2).view(x.shape[0], x.shape[1], h_out, w_out)
        return self.final_relu1x1(self.final_bn1x1(self.final1x1(pre_output)))


class Dependence_Learning(torch.nn.Module):
    def __init__(self, channels, o_channels, k=3, stride=1, m=8, padding=1):
        super(Dependence_Learning, self).__init__()
        self.channels = channels
        self.k = k
        self.stride = stride
        self.m = m
        self.padding = padding
        self.Tri1 = TriConv(channels, self.m)
        self.Tri2 = TriConv(channels, self.m)
        self.DL = DepenL(k, padding, stride)
        self.unfold = torch.nn.Unfold(k, 1, padding, stride)
        self.final1x1 = torch.nn.Conv2d(channels, o_channels, 1)
        self.bn1x1 = nn.BatchNorm2d(o_channels)
        self.relu1x1 = nn.ReLU(inplace=True)

    def forward(self, x):
        batch_size, _, h_in, w_in = x.shape
        tri1 = self.Tri1(x)
        tri2 = self.Tri2(x)
        dlA, dlB = self.DL((tri1, tri2))
        dl_weight = two_way(dlA, dlB)
        x_unfold = self.unfold(x)

        L=x_unfold.shape[-1]

        #x_unfold = x_unfold.view(x.shape[0], self.m, x.shape[1] // self.m,
                                 #-1, x_unfold.shape[-2] // x.shape[1])
        x_unfold = x_unfold.view(batch_size, self.m, self.channels // self.m, self.k ** 2, L)
        x_unfold = x_unfold.permute(0, 1, 2, 4, 3)

        weighted = dl_weight.unsqueeze(1) * x_unfold
        weighted = weighted.sum(dim=-1)
        weighted = weighted.permute(0, 2, 1, 3).contiguous()  # [B, C/m, m, L]
        weighted = weighted.view(batch_size, self.channels, L)

        #pre_output = (dl_weight * x_unfold).view(x.shape[0], x.shape[1], -1, x_unfold.shape[-2] // x_unfold.shape[1])
        #h_out = (x.shape[2] + 2 * self.padding - 1 * (self.k - 1) - 1) // \
                #self.stride + 1
        #w_out = (x.shape[3] + 2 * self.padding - 1 * (self.k - 1) - 1) // \
                #self.stride + 1
        h_out = (h_in + 2 * self.padding - self.k) // self.stride + 1
        w_out = (w_in + 2 * self.padding - self.k) // self.stride + 1
        output = weighted.view(batch_size, self.channels, h_out, w_out)
        return self.relu1x1(self.bn1x1(self.final1x1(output)))


class SRModule(torch.nn.Module):
    def __init__(self, channels, mid=32):
        super(SRModule, self).__init__()
        self.tri_conv = torch.nn.Conv2d(channels, mid, 1)
        self.tri_bn = nn.BatchNorm2d(mid)
        self.tri_relu = nn.ReLU(inplace=True)

        self.DirL1 = DirectionConvLayer(mid, mid, dir_id='1')
        self.DirL2 = DirectionConvLayer(mid, mid, dir_id='2')
        self.DirL3 = DirectionConvLayer(mid, mid, dir_id='3')
        self.DirL4 = DirectionConvLayer(mid, mid, dir_id='4')
        self.DirL5 = DirectionConvLayer(mid, mid, dir_id='5')
        self.DirL6 = DirectionConvLayer(mid, mid, dir_id='6')
        self.DirL7 = DirectionConvLayer(mid, mid, dir_id='7')
        self.DirL8 = DirectionConvLayer(mid, mid, dir_id='8')

        self.final1x1 = torch.nn.Conv2d(mid * 8, mid, 1)
        self.bn1x1 = nn.BatchNorm2d(mid)
        self.relu1x1 = nn.ReLU(inplace=True)

        self.DL = Dependence_Learning(mid, channels,m=8)

        self.dir_dropout = nn.Dropout2d(0.1)
        self.dl_dropout = nn.Dropout2d(0.15)

    def forward(self, x):
        identity = x
        x = self.tri_relu(self.tri_bn(self.tri_conv(x)))

        dir1 = self.dir_dropout(self.DirL1(x))
        dir2 = self.dir_dropout(self.DirL2(x))
        dir3 = self.dir_dropout(self.DirL3(x))
        dir4 = self.dir_dropout(self.DirL4(x))
        dir5 = self.dir_dropout(self.DirL5(x))
        dir6 = self.dir_dropout(self.DirL6(x))
        dir7 = self.dir_dropout(self.DirL7(x))
        dir8 = self.dir_dropout(self.DirL8(x))

        out = torch.cat((dir1, dir2, dir3, dir4, dir5, dir6, dir7, dir8), 1)
        out = self.relu1x1(self.bn1x1(self.final1x1(out)))
        out = self.DL(out)
        out = self.dl_dropout(out)

        # 添加残差连接（需要处理通道数不匹配的情况）
        if out.shape[1] != identity.shape[1]:
            # 添加channel_adapter属性
            if not hasattr(self, 'channel_adapter'):
                self.channel_adapter = nn.Conv2d(identity.shape[1], out.shape[1], 1).to(out.device)
            identity = self.channel_adapter(identity)

        # 添加残差连接，使用小系数避免突然变化
        out = out + identity * 0.1

        return out
