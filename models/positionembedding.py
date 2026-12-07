import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def positionalencoding2d(d_model, height, width):
    """
    :param d_model: dimension of the model
    :param height: height of the positions
    :param width: width of the positions
    :return: d_model*height*width position matrix
    """
    d_model_orig = d_model
    if d_model % 4 != 0:
        d_model = d_model + 2  # Round up to the nearest multiple of 4
    else:
        d_model = d_model_orig

    pe = torch.zeros(d_model, height, width)
    # Each dimension use half of d_model
    d_model = int(d_model / 2)
    div_term = torch.exp(torch.arange(0., d_model, 2) *
                         -(math.log(10000.0) / d_model))
    pos_w = torch.arange(0., width).unsqueeze(1)
    pos_h = torch.arange(0., height).unsqueeze(1)
    pe[0:d_model:2, :, :] = torch.sin(pos_w * div_term).transpose(0, 1).unsqueeze(1).repeat(1, height, 1)
    pe[1:d_model:2, :, :] = torch.cos(pos_w * div_term).transpose(0, 1).unsqueeze(1).repeat(1, height, 1)
    pe[d_model::2, :, :] = torch.sin(pos_h * div_term).transpose(0, 1).unsqueeze(2).repeat(1, 1, width)
    pe[d_model + 1::2, :, :] = torch.cos(pos_h * div_term).transpose(0, 1).unsqueeze(2).repeat(1, 1, width)

    return pe[:d_model_orig, :, :]


class PositionalEncoding2D(nn.Module):
    """2D位置编码模块"""

    def __init__(self, channels, max_h=64, max_w=64):
        super(PositionalEncoding2D, self).__init__()
        self.channels = channels

        # 预计算位置编码
        pe = positionalencoding2d(channels, max_h, max_w)
        self.register_buffer('pe', pe)

        # 可学习的缩放因子，控制位置编码的强度
        self.alpha = nn.Parameter(torch.ones(1) * 0.1)

    def forward(self, x):
        """
        Args:
            x: [B, C, H, W] 特征图
        Returns:
            x_with_pe: 添加位置编码后的特征 [B, C, H, W]
        """
        batch_size, _, h, w = x.size()

        # 获取适当大小的位置编码
        if h <= self.pe.size(1) and w <= self.pe.size(2):
            pos_enc = self.pe[:, :h, :w]
        else:
            # 如果特征图大于预计算的位置编码，进行插值
            pos_enc = F.interpolate(
                self.pe.unsqueeze(0),
                size=(h, w),
                mode='bilinear',
                align_corners=False
            )[0]

        # 将位置编码添加到特征上
        x_with_pe = x + self.alpha * pos_enc.to(x.device)
        return x_with_pe
