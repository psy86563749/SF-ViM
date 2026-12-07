# fsda_branch.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicConv(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size, stride, bias=True, norm=False, relu=True, transpose=False):
        super(BasicConv, self).__init__()
        if bias and norm:
            bias = False

        padding = kernel_size // 2
        layers = list()
        if transpose:
            padding = kernel_size // 2 - 1
            layers.append(
                nn.ConvTranspose2d(in_channel, out_channel, kernel_size, padding=padding, stride=stride, bias=bias))
        else:
            layers.append(
                nn.Conv2d(in_channel, out_channel, kernel_size, padding=padding, stride=stride, bias=bias))
        if norm:
            layers.append(nn.BatchNorm2d(out_channel))
        if relu:
            layers.append(nn.GELU())
        self.main = nn.Sequential(*layers)

    def forward(self, x):
        return self.main(x)


class ResBlock_Conv(nn.Module):
    def __init__(self, in_channel, out_channel):
        super(ResBlock_Conv, self).__init__()
        self.conv1 = BasicConv(in_channel, out_channel, kernel_size=3, stride=1, relu=True)
        self.conv2 = BasicConv(out_channel, out_channel, kernel_size=3, stride=1, relu=False)
        self.trans_layer = BasicConv(out_channel, out_channel, kernel_size=3, stride=1, relu=False)

    def forward(self, x):
        out = self.conv1(x)
        out = self.trans_layer(out)
        out = self.conv2(out)
        return out + x


class SpaBlock(nn.Module):
    def __init__(self, nc):
        super(SpaBlock, self).__init__()
        self.block = ResBlock_Conv(in_channel=nc, out_channel=nc)

    def forward(self, x):
        yy = self.block(x)
        return yy


class SELayer(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class Frequency_Spectrum_Dynamic_Aggregation(nn.Module):
    """Frequency-spectrum aggregation with selectable phase representation.

    ``direct`` reproduces the original implementation exactly. ``circular``
    encodes the principal phase on the unit circle before predicting the phase
    residual, so phases that differ by 2*pi have the same network input.
    """

    def __init__(self, nc, phase_mode='direct'):
        super(Frequency_Spectrum_Dynamic_Aggregation, self).__init__()
        if phase_mode not in {'direct', 'circular'}:
            raise ValueError(
                f"Unsupported phase_mode: {phase_mode}. "
                "Expected 'direct' or 'circular'."
            )
        self.phase_mode = phase_mode
        self.processmag = nn.Sequential(
            nn.Conv2d(nc, nc, 1, 1, 0),
            nn.LeakyReLU(0.1, inplace=True),
            SELayer(channel=nc),
            nn.Conv2d(nc, nc, 1, 1, 0))
        self.processpha = nn.Sequential(
            nn.Conv2d(nc, nc, 1, 1, 0),
            nn.LeakyReLU(0.1, inplace=True),
            SELayer(channel=nc),
            nn.Conv2d(nc, nc, 1, 1, 0))
        if self.phase_mode == 'circular':
            self.phase_projection = nn.Conv2d(2 * nc, nc, 1, 1, 0)

    def forward(self, x):
        ori_mag = torch.abs(x)
        ori_pha = torch.angle(x)
        mag = self.processmag(ori_mag)
        mag = ori_mag + mag
        if self.phase_mode == 'circular':
            circular_phase = torch.cat(
                [torch.cos(ori_pha), torch.sin(ori_pha)], dim=1
            )
            phase_input = self.phase_projection(circular_phase)
        else:
            phase_input = ori_pha
        pha = ori_pha + self.processpha(phase_input)
        real = mag * torch.cos(pha)
        imag = mag * torch.sin(pha)
        x_out = torch.complex(real, imag)

        return x_out


class BidomainNonlinearMapping(nn.Module):
    def __init__(self, in_nc, phase_mode='direct'):
        super(BidomainNonlinearMapping, self).__init__()
        self.spatial_process = SpaBlock(in_nc)
        self.frequency_process = Frequency_Spectrum_Dynamic_Aggregation(
            in_nc, phase_mode=phase_mode
        )
        self.cat = nn.Conv2d(2 * in_nc, in_nc, 1, 1, 0)

    def forward(self, x):
        _, _, H, W = x.shape
        x_freq = torch.fft.rfft2(x, norm='backward')
        x = self.spatial_process(x)
        x_freq = self.frequency_process(x_freq)
        x_freq_spatial = torch.fft.irfft2(x_freq, s=(H, W), norm='backward')

        xcat = torch.cat([x, x_freq_spatial], 1)
        x_out = self.cat(xcat)

        return x_out


class FSDAFrequencyBranch(nn.Module):
    def __init__(self, in_channels, out_channels=256, phase_mode='direct'):
        super(FSDAFrequencyBranch, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.phase_mode = phase_mode

        # 输入特征预处理
        self.preprocess = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        # 多层BidomainNonlinearMapping处理
        self.freq_layer1 = BidomainNonlinearMapping(out_channels, phase_mode=phase_mode)
        self.freq_layer2 = BidomainNonlinearMapping(out_channels, phase_mode=phase_mode)
        self.freq_layer3 = BidomainNonlinearMapping(out_channels, phase_mode=phase_mode)

        # 最终输出处理
        self.output_layer = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        # 残差连接适配器
        self.residual_adapter = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        identity = x

        # 预处理
        x = self.preprocess(x)

        # 多层双域处理
        x = self.freq_layer1(x)
        x = self.freq_layer2(x)
        x = self.freq_layer3(x)

        # 最终处理
        x = self.output_layer(x)

        # 添加残差连接
        if identity.shape[1] != x.shape[1] or identity.shape[2:] != x.shape[2:]:
            identity = F.interpolate(identity, size=x.shape[2:], mode='bilinear', align_corners=False)
            identity = self.residual_adapter(identity)

        x = x + identity * 0.1

        return x
