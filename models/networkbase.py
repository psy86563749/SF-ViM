import torch
import math
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from functools import partial
from typing import Optional
from torch import Tensor
from .spatialbase import SRModule
from .newfrequency import FSDAFrequencyBranch
from .positionembedding import PositionalEncoding2D
from typing import Dict, Optional, Tuple


try:
    from mamba_ssm.modules.mamba_simple import Mamba
    from mamba_ssm.ops.triton.layer_norm import RMSNorm, layer_norm_fn, rms_norm_fn

    print("Successfully imported mamba_ssm")  # 添加成功导入的信息
except ImportError as e:
    print(f"Warning: mamba_ssm not found. Mamba models will not be available. Error: {e}")
    Mamba, RMSNorm, layer_norm_fn, rms_norm_fn = None, None, None, None
import timm
from timm.models.layers import DropPath, to_2tuple, trunc_normal_, lecun_normal_


class DummyOpts:
    """用于替代argparse的简单配置类"""

    def __init__(self, mode='x_small_v3'):
        self.mode = mode


class ConvBlock(nn.Module):
    """基础卷积块 - 匹配预训练权重的命名"""

    def __init__(self, opts, in_channels, out_channels, kernel_size=3, stride=1,
                 groups=1, bias=False, padding=None, dilation=1):
        super().__init__()
        if padding is None:
            padding = (kernel_size - 1) // 2 * dilation

        # 创建block子模块
        self.block = nn.Module()
        self.block.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride,
                                    padding, dilation=dilation, groups=groups, bias=bias)
        self.block.norm = nn.BatchNorm2d(out_channels)
        self.block.act = nn.SiLU(inplace=True)

    def forward(self, x):
        x = self.block.conv(x)
        x = self.block.norm(x)
        x = self.block.act(x)
        return x


class InvertedResidualBlock(nn.Module):
    """倒残差块的内部block结构 - 匹配预训练权重"""

    def __init__(self, in_channels, out_channels, stride, expand_ratio=6, dilation=1):
        super().__init__()
        hidden_dim = int(round(in_channels * expand_ratio))

        if expand_ratio != 1:
            # exp_1x1 也需要有block子结构
            self.exp_1x1 = nn.Module()
            self.exp_1x1.block = nn.Module()
            self.exp_1x1.block.conv = nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False)
            self.exp_1x1.block.norm = nn.BatchNorm2d(hidden_dim)
            self.exp_1x1.block.act = nn.SiLU(inplace=True)
        else:
            self.exp_1x1 = None

        # conv_3x3 也需要有block子结构
        self.conv_3x3 = nn.Module()
        self.conv_3x3.block = nn.Module()
        self.conv_3x3.block.conv = nn.Conv2d(
            hidden_dim if expand_ratio != 1 else in_channels,
            hidden_dim if expand_ratio != 1 else in_channels,
            3, stride, 1,
            groups=hidden_dim if expand_ratio != 1 else in_channels,
            bias=False
        )
        self.conv_3x3.block.norm = nn.BatchNorm2d(hidden_dim if expand_ratio != 1 else in_channels)
        self.conv_3x3.block.act = nn.SiLU(inplace=True)

        # red_1x1 不需要激活函数
        self.red_1x1 = nn.Module()
        self.red_1x1.block = nn.Module()
        self.red_1x1.block.conv = nn.Conv2d(
            hidden_dim if expand_ratio != 1 else in_channels,
            out_channels, 1, 1, 0, bias=False
        )
        self.red_1x1.block.norm = nn.BatchNorm2d(out_channels)


class InvertedResidual(nn.Module):
    """MobileNetV2的倒残差块 - 完全匹配预训练权重"""

    def __init__(self, opts, in_channels, out_channels, stride, expand_ratio=6, dilation=1):
        super().__init__()
        self.stride = stride
        self.expand_ratio = expand_ratio
        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        # 创建block子模块
        self.block = InvertedResidualBlock(in_channels, out_channels, stride, expand_ratio, dilation)

    def forward(self, x):
        if self.expand_ratio == 1:
            out = self.block.conv_3x3.block.conv(x)
            out = self.block.conv_3x3.block.norm(out)
            out = self.block.conv_3x3.block.act(out)
            out = self.block.red_1x1.block.conv(out)
            out = self.block.red_1x1.block.norm(out)
        else:
            out = self.block.exp_1x1.block.conv(x)
            out = self.block.exp_1x1.block.norm(out)
            out = self.block.exp_1x1.block.act(out)
            out = self.block.conv_3x3.block.conv(out)
            out = self.block.conv_3x3.block.norm(out)
            out = self.block.conv_3x3.block.act(out)
            out = self.block.red_1x1.block.conv(out)
            out = self.block.red_1x1.block.norm(out)

        if self.use_res_connect:
            out = x + out
        return out


class MultiHeadAttention(nn.Module):
    """多头注意力机制"""

    def __init__(self, embed_dim, num_heads, attn_dropout=0.0, bias=True):
        super().__init__()
        assert embed_dim % num_heads == 0

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scaling = self.head_dim ** -0.5

        self.qkv_proj = nn.Linear(embed_dim, 3 * embed_dim, bias=bias)
        self.attn_dropout = nn.Dropout(attn_dropout)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)

    def forward(self, x):
        batch_size, seq_len, embed_dim = x.shape

        # 计算Q, K, V
        qkv = self.qkv_proj(x)
        qkv = qkv.reshape(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # 注意力
        q = q * self.scaling
        attn = torch.matmul(q, k.transpose(-2, -1))
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_dropout(attn)

        # 输出
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).reshape(batch_size, seq_len, embed_dim)
        out = self.out_proj(out)

        return out


class TransformerEncoder(nn.Module):
    """Transformer编码器层"""

    def __init__(self, opts, embed_dim, ffn_latent_dim, num_heads=8,
                 attn_dropout=0.0, dropout=0.1, ffn_dropout=0.0):
        super().__init__()

        # 注意力块
        self.pre_norm_mha = nn.Sequential()
        self.pre_norm_mha.add_module('0', nn.LayerNorm(embed_dim))
        self.pre_norm_mha.add_module('1', MultiHeadAttention(embed_dim, num_heads, attn_dropout))
        self.pre_norm_mha.add_module('2', nn.Dropout(dropout))

        # FFN块
        self.pre_norm_ffn = nn.Sequential()
        self.pre_norm_ffn.add_module('0', nn.LayerNorm(embed_dim))
        self.pre_norm_ffn.add_module('1', nn.Linear(embed_dim, ffn_latent_dim))
        self.pre_norm_ffn.add_module('2', nn.GELU())
        self.pre_norm_ffn.add_module('3', nn.Dropout(ffn_dropout))
        self.pre_norm_ffn.add_module('4', nn.Linear(ffn_latent_dim, embed_dim))
        self.pre_norm_ffn.add_module('5', nn.Dropout(dropout))

    def forward(self, x):
        # 残差连接
        residual = x
        x = self.pre_norm_mha[0](x)  # LayerNorm
        x = self.pre_norm_mha[1](x)  # MultiHeadAttention
        x = self.pre_norm_mha[2](x)  # Dropout
        x = x + residual

        # FFN
        residual = x
        x = self.pre_norm_ffn[0](x)  # LayerNorm
        x = self.pre_norm_ffn[1](x)  # Linear
        x = self.pre_norm_ffn[2](x)  # GELU
        x = self.pre_norm_ffn[3](x)  # Dropout
        x = self.pre_norm_ffn[4](x)  # Linear
        x = self.pre_norm_ffn[5](x)  # Dropout
        x = x + residual

        return x


class MobileViTBlockV3(nn.Module):
    """MobileViT块 - 匹配预训练权重"""

    def __init__(self, opts, in_channels: int, transformer_dim: int, ffn_dim: int,
                 n_transformer_blocks: int = 2,
                 head_dim: int = 32, attn_dropout: float = 0.0,
                 dropout: float = 0.0, ffn_dropout: float = 0.0,
                 patch_h: int = 2, patch_w: int = 2,
                 conv_ksize: int = 3):
        super().__init__()

        self.patch_h = patch_h
        self.patch_w = patch_w
        self.transformer_dim = transformer_dim

        # 本地表示 - 需要匹配block.conv和block.norm的结构
        self.local_rep = nn.Sequential()
        # 第0个：3x3卷积
        conv_3x3 = nn.Module()
        conv_3x3.block = nn.Module()
        conv_3x3.block.conv = nn.Conv2d(in_channels, in_channels, conv_ksize, 1,
                                        padding=(conv_ksize - 1) // 2, bias=False)
        conv_3x3.block.norm = nn.BatchNorm2d(in_channels)
        conv_3x3.block.act = nn.SiLU(inplace=True)
        self.local_rep.add_module('0', conv_3x3)

        # 第1个：1x1卷积
        conv_1x1 = nn.Module()
        conv_1x1.block = nn.Module()
        conv_1x1.block.conv = nn.Conv2d(in_channels, transformer_dim, 1, 1, 0, bias=False)
        conv_1x1.block.norm = nn.BatchNorm2d(transformer_dim)
        conv_1x1.block.act = nn.SiLU(inplace=True)
        self.local_rep.add_module('1', conv_1x1)

        # 全局表示 (Transformer)
        num_heads = transformer_dim // head_dim
        global_rep_list = []
        for i in range(n_transformer_blocks):
            global_rep_list.append(
                TransformerEncoder(opts, transformer_dim, ffn_dim,
                                   num_heads, attn_dropout, dropout, ffn_dropout)
            )
        self.global_rep = nn.ModuleList(global_rep_list)

        # 融合层
        self.fusion = nn.Sequential()
        fusion_conv = nn.Module()
        fusion_conv.block = nn.Module()
        fusion_conv.block.conv = nn.Conv2d(transformer_dim + in_channels, in_channels,
                                           conv_ksize, 1, padding=(conv_ksize - 1) // 2, bias=False)
        fusion_conv.block.norm = nn.BatchNorm2d(in_channels)
        fusion_conv.block.act = nn.SiLU(inplace=True)
        self.fusion.add_module('0', fusion_conv)

    def forward(self, x):
        B, C, H, W = x.shape
        shortcut = x

        # 本地表示
        for layer in self.local_rep:
            x = layer.block.conv(x)
            x = layer.block.norm(x)
            x = layer.block.act(x)

        # Patch处理
        patch_h, patch_w = self.patch_h, self.patch_w
        # The final MobileViT stage can be 7x7 for a 224x224 image. Pad only
        # the patch representation, then crop it back before residual fusion.
        pad_h = (-H) % patch_h
        pad_w = (-W) % patch_w
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        padded_h, padded_w = H + pad_h, W + pad_w
        num_patch_h = padded_h // patch_h
        num_patch_w = padded_w // patch_w
        num_patches = num_patch_h * num_patch_w

        # 重塑为patches
        x = x.reshape(B, self.transformer_dim, num_patch_h, patch_h, num_patch_w, patch_w)
        x = x.permute(0, 2, 4, 3, 5, 1)
        x = x.reshape(B * num_patches, patch_h * patch_w, self.transformer_dim)

        # Transformer处理
        for transformer in self.global_rep:
            x = transformer(x)

        # 恢复形状
        x = x.reshape(B, num_patch_h, num_patch_w, patch_h, patch_w, self.transformer_dim)
        x = x.permute(0, 5, 1, 3, 2, 4)
        x = x.reshape(B, self.transformer_dim, padded_h, padded_w)
        if pad_h or pad_w:
            x = x[:, :, :H, :W]

        # 融合
        concat_x = torch.cat([shortcut, x], dim=1)
        x = self.fusion[0].block.conv(concat_x)
        x = self.fusion[0].block.norm(x)
        x = self.fusion[0].block.act(x)

        return x


class MobileViTv3FeatureExtractor(nn.Module):
    """MobileViTv3特征提取器 - 根据预训练权重的实际维度配置"""

    def __init__(self, in_channels=3, mode='x_small_v3'):
        super().__init__()
        self.opts = DummyOpts(mode=mode)

        if mode == 'x_small_v3':
            # ===== 根据预训练权重错误信息调整的配置 =====
            # 第一层卷积 - 3x256x256 -> 16x128x128
            self.conv_1 = ConvBlock(self.opts, in_channels, 16, kernel_size=3, stride=2)

            # Layer 1: 16 -> 32 (单个MV2块)
            self.layer_1 = nn.Sequential()
            self.layer_1.add_module('0', InvertedResidual(self.opts, 16, 32, stride=1, expand_ratio=4))

            # Layer 2: 32 -> 48 (3个MV2块)
            self.layer_2 = nn.Sequential()
            self.layer_2.add_module('0', InvertedResidual(self.opts, 32, 48, stride=2, expand_ratio=4))
            self.layer_2.add_module('1', InvertedResidual(self.opts, 48, 48, stride=1, expand_ratio=4))
            self.layer_2.add_module('2', InvertedResidual(self.opts, 48, 48, stride=1, expand_ratio=4))

            # Layer 3: 48 -> 96 (根据预训练权重，输出是96而不是64)
            self.layer_3 = nn.Sequential()
            self.layer_3.add_module('0', InvertedResidual(self.opts, 48, 96, stride=2, expand_ratio=4))
            self.layer_3.add_module('1', MobileViTBlockV3(self.opts, 96, 96, 192,
                                                          n_transformer_blocks=2, head_dim=32))

            # Layer 4: 96 -> 160 (根据预训练权重，输出是160而不是80)
            self.layer_4 = nn.Sequential()
            self.layer_4.add_module('0', InvertedResidual(self.opts, 96, 160, stride=2, expand_ratio=4))
            self.layer_4.add_module('1', MobileViTBlockV3(self.opts, 160, 120, 240,
                                                          n_transformer_blocks=4, head_dim=30))

            # Layer 5: 160 -> 160 (保持160，因为layer_5.0.block.red_1x1输出是160)
            self.layer_5 = nn.Sequential()
            self.layer_5.add_module('0', InvertedResidual(self.opts, 160, 160, stride=2, expand_ratio=4))
            self.layer_5.add_module('1', MobileViTBlockV3(self.opts, 160, 144, 288,
                                                          n_transformer_blocks=3, head_dim=36))

            # 最后的1x1卷积: 160 -> 640
            self.conv_1x1_exp = ConvBlock(self.opts, 160, 640, kernel_size=1)
            self.out_channels = 640

    def forward(self, x):
        x = self.conv_1(x)
        x = self.layer_1(x)
        x = self.layer_2(x)
        x = self.layer_3(x)
        x = self.layer_4(x)
        x = self.layer_5(x)
        x = self.conv_1x1_exp(x)
        return x

    def load_pretrained(self, pretrained_path):
        """加载预训练权重"""
        print(f"\n加载预训练权重: {pretrained_path}")
        try:
            checkpoint = torch.load(pretrained_path, map_location='cpu')

            if 'state_dict' in checkpoint:
                checkpoint_model = checkpoint['state_dict']
            elif 'model_state' in checkpoint:
                checkpoint_model = checkpoint['model_state']
            else:
                checkpoint_model = checkpoint

            # 打印键名以调试
            print(f"预训练权重键名示例（前10个）: {list(checkpoint_model.keys())[:10]}")
            print(f"当前模型键名示例（前10个）: {list(self.state_dict().keys())[:10]}")

            # 打印一些关键层的维度信息
            print("\n关键层的维度对比:")
            key_layers = [
                'layer_3.0.block.red_1x1.block.conv.weight',
                'layer_4.0.block.exp_1x1.block.conv.weight',
                'layer_5.0.block.exp_1x1.block.conv.weight',
                'conv_1x1_exp.block.conv.weight'
            ]

            for key in key_layers:
                if key in checkpoint_model:
                    ckpt_shape = checkpoint_model[key].shape
                    if key in self.state_dict():
                        model_shape = self.state_dict()[key].shape
                        match = "✓" if ckpt_shape == model_shape else "✗"
                        print(f"{match} {key}: 预训练{ckpt_shape} vs 模型{model_shape}")

            # 过滤掉分类器相关的权重
            filtered_checkpoint = {}
            for key, value in checkpoint_model.items():
                if 'classifier' not in key and 'fc' not in key:
                    filtered_checkpoint[key] = value

            # 直接加载
            missing_keys, unexpected_keys = self.load_state_dict(filtered_checkpoint, strict=False)

            total_params = len(self.state_dict())
            loaded_params = total_params - len(missing_keys)

            print(f"\n=== 权重加载结果 ===")
            print(f"总参数: {total_params}, 成功加载: {loaded_params} ({loaded_params / total_params * 100:.1f}%)")
            print(f"缺失: {len(missing_keys)}, 意外: {len(unexpected_keys)}")

            if loaded_params / total_params >= 0.95:
                print("✓ 预训练权重加载成功！")
            elif loaded_params / total_params >= 0.8:
                print("✓ 大部分权重加载成功")
            else:
                print("⚠️ 警告: 加载率较低")
                if missing_keys:
                    print(f"缺失的键（前10个）: {missing_keys[:10]}")
                if unexpected_keys:
                    print(f"意外的键（前10个）: {unexpected_keys[:10]}")

            return loaded_params, missing_keys, unexpected_keys

        except Exception as e:
            print(f"加载失败: {e}")
            import traceback
            traceback.print_exc()
            return 0, [], []



def segm_init_weights(m):
    if isinstance(m, nn.Linear):
        trunc_normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.Conv2d):
        lecun_normal_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, (nn.LayerNorm, nn.GroupNorm, nn.BatchNorm2d)):
        nn.init.zeros_(m.bias)
        nn.init.ones_(m.weight)


def _init_weights(
        module,
        n_layer,
        initializer_range=0.02,
        rescale_prenorm_residual=True,
        n_residuals_per_layer=1,
):
    if isinstance(module, nn.Linear):
        if module.bias is not None:
            if not getattr(module.bias, "_no_reinit", False):
                nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, std=initializer_range)

    if rescale_prenorm_residual:
        for name, p in module.named_parameters():
            if name in ["out_proj.weight", "fc2.weight"]:
                nn.init.kaiming_uniform_(p, a=math.sqrt(5))
                with torch.no_grad():
                    p /= math.sqrt(n_residuals_per_layer * n_layer)


class PatchEmbed(nn.Module):
    """ 2D Image to Patch Embedding """

    def __init__(self, img_size=224, patch_size=16, stride=16, in_chans=3, embed_dim=768, norm_layer=None,
                 flatten=True):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = ((img_size[0] - patch_size[0]) // stride + 1, (img_size[1] - patch_size[1]) // stride + 1)
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.flatten = flatten

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=stride)
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x):
        B, C, H, W = x.shape
        x = self.proj(x)
        if self.flatten:
            x = x.flatten(2).transpose(1, 2)  # BCHW -> BNC
        x = self.norm(x)
        return x


class MambaBlock(nn.Module):
    def __init__(
            self, dim, mixer_cls, norm_cls=nn.LayerNorm, fused_add_norm=False, residual_in_fp32=False, drop_path=0.,
    ):
        super().__init__()
        self.residual_in_fp32 = residual_in_fp32
        self.fused_add_norm = fused_add_norm
        self.mixer = mixer_cls(dim)
        self.norm = norm_cls(dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        if self.fused_add_norm:
            assert RMSNorm is not None, "RMSNorm import fails"
            assert isinstance(
                self.norm, (nn.LayerNorm, RMSNorm)
            ), "Only LayerNorm and RMSNorm are supported for fused_add_norm"

    def forward(
            self, hidden_states: Tensor, residual: Optional[Tensor] = None, inference_params=None
    ):
        if not self.fused_add_norm:
            if residual is None:
                residual = hidden_states
            else:
                residual = residual + self.drop_path(hidden_states)

            hidden_states = self.norm(residual.to(dtype=self.norm.weight.dtype))
            if self.residual_in_fp32:
                residual = residual.to(torch.float32)
        else:
            fused_add_norm_fn = rms_norm_fn if isinstance(self.norm, RMSNorm) else layer_norm_fn
            if residual is None:
                hidden_states, residual = fused_add_norm_fn(
                    hidden_states,
                    self.norm.weight,
                    self.norm.bias,
                    residual=residual,
                    prenorm=True,
                    residual_in_fp32=self.residual_in_fp32,
                    eps=self.norm.eps,
                )
            else:
                hidden_states, residual = fused_add_norm_fn(
                    self.drop_path(hidden_states),
                    self.norm.weight,
                    self.norm.bias,
                    residual=residual,
                    prenorm=True,
                    residual_in_fp32=self.residual_in_fp32,
                    eps=self.norm.eps,
                )
        hidden_states = self.mixer(hidden_states, inference_params=inference_params)
        return hidden_states, residual


def create_mamba_block(
        d_model,
        d_state=16,
        ssm_cfg=None,
        norm_epsilon=1e-5,
        drop_path=0.,
        rms_norm=True,
        residual_in_fp32=False,
        fused_add_norm=True,
        layer_idx=None,
        device=None,
        dtype=None,
        bimamba_type="v2",
        if_divide_out=True,
        init_layer_scale=None,
):
    if ssm_cfg is None:
        ssm_cfg = {}
    factory_kwargs = {"device": device, "dtype": dtype}

    if Mamba is None:
        raise ImportError("mamba_ssm is required for Mamba models. Please install it.")

    mixer_cls = partial(Mamba, d_state=d_state, layer_idx=layer_idx,
                        bimamba_type=bimamba_type, if_divide_out=if_divide_out,
                        init_layer_scale=init_layer_scale, **ssm_cfg, **factory_kwargs)
    norm_cls = partial(
        nn.LayerNorm if not rms_norm else RMSNorm, eps=norm_epsilon, **factory_kwargs
    )
    block = MambaBlock(
        d_model,
        mixer_cls,
        norm_cls=norm_cls,
        drop_path=drop_path,
        fused_add_norm=fused_add_norm,
        residual_in_fp32=residual_in_fp32,
    )
    block.layer_idx = layer_idx
    return block


class VisionMambaFeatureExtractor(nn.Module):
    """Vision Mamba特征提取器 - 用于提取多层特征"""

    def __init__(self,
                 img_size=224,
                 patch_size=16,
                 stride=16,
                 depth=24,
                 embed_dim=192,
                 d_state=16,
                 in_chans=3,
                 num_classes=0,
                 extract_layers=[3, 6, 9, 12, 15, 18, 21, 24],  # 在这些层提取特征
                 ssm_cfg=None,
                 drop_rate=0.,
                 drop_path_rate=0.1,
                 norm_epsilon=1e-5,
                 rms_norm=True,
                 initializer_cfg=None,
                 fused_add_norm=True,
                 residual_in_fp32=True,
                 device=None,
                 dtype=None,
                 bimamba_type="v2",
                 if_divide_out=True,
                 init_layer_scale=None,
                 **kwargs):
        factory_kwargs = {"device": device, "dtype": dtype}
        kwargs.update(factory_kwargs)
        super().__init__()

        self.residual_in_fp32 = residual_in_fp32
        self.fused_add_norm = fused_add_norm
        self.extract_layers = extract_layers
        self.embed_dim = embed_dim
        self.depth = depth

        # Patch embedding
        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, stride=stride,
            in_chans=in_chans, embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches

        # 位置编码
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)

        # Drop path
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]

        # Mamba layers
        self.layers = nn.ModuleList([
            create_mamba_block(
                embed_dim,
                d_state=d_state,
                ssm_cfg=ssm_cfg,
                norm_epsilon=norm_epsilon,
                rms_norm=rms_norm,
                residual_in_fp32=residual_in_fp32,
                fused_add_norm=fused_add_norm,
                layer_idx=i,
                drop_path=dpr[i],
                bimamba_type=bimamba_type,
                if_divide_out=if_divide_out,
                init_layer_scale=init_layer_scale,
                **factory_kwargs,
            )
            for i in range(depth)
        ])

        # Layer norms for feature extraction
        self.feature_norms = nn.ModuleList([
            (nn.LayerNorm if not rms_norm else RMSNorm)(embed_dim, eps=norm_epsilon, **factory_kwargs)
            for _ in extract_layers
        ])

        # 初始化权重
        self.patch_embed.apply(segm_init_weights)
        trunc_normal_(self.pos_embed, std=.02)

        self.apply(
            partial(
                _init_weights,
                n_layer=depth,
                **(initializer_cfg if initializer_cfg is not None else {}),
            )
        )

    def load_pretrained(self, pretrained_path):
        """加载预训练权重 - 添加键名映射功能和位置编码处理"""
        print(f"Loading ViM pretrained weights from {pretrained_path}")

        if pretrained_path.startswith('https'):
            checkpoint = torch.hub.load_state_dict_from_url(
                pretrained_path, map_location='cpu', check_hash=True)
        else:
            checkpoint = torch.load(pretrained_path, map_location='cpu')

        # 获取模型权重
        if 'model' in checkpoint:
            checkpoint_model = checkpoint['model']
        elif 'state_dict' in checkpoint:
            checkpoint_model = checkpoint['state_dict']
        else:
            checkpoint_model = checkpoint

        has_vim_prefix = any(k.startswith('vim.') for k in checkpoint_model.keys())
        print(f"权重键名{'包含' if has_vim_prefix else '不包含'} 'vim.' 前缀")

        # 定义键名映射关系
        key_mapping = {
            # vim_s_midclstok_80p5acc模型的特殊键名映射
            'vim.norm_f.weight': 'feature_norms.0.weight',  # 第一个特征norm
            'vim.norm_f.bias': 'feature_norms.0.bias',
            'norm_f.weight': 'feature_norms.0.weight',  # 也处理没有vim前缀的情况
            'norm_f.bias': 'feature_norms.0.bias',
        }

        # 尝试为所有的feature_norms创建映射
        for i in range(12):  # 假设有12个提取层
            old_key_templates = [f'norm_f{i + 1}.weight', f'norm_f{i + 1}.bias',
                                 f'vim.norm_f{i + 1}.weight', f'vim.norm_f{i + 1}.bias']
            for old_key_template in old_key_templates:
                if old_key_template in checkpoint_model:
                    idx = old_key_template.find('norm_f')
                    num = old_key_template[idx + 5:].split('.')[0]
                    if num == '':
                        num = '0'
                    suffix = old_key_template.split('.')[-1]
                    new_key = f'feature_norms.{num}.{suffix}'
                    key_mapping[old_key_template] = new_key

        # 应用键名映射
        mapped_checkpoint = {}
        for k, v in checkpoint_model.items():
            if k in key_mapping:
                mapped_k = key_mapping[k]
                print(f"映射键: {k} -> {mapped_k}")
                mapped_checkpoint[mapped_k] = v
            else:
                mapped_checkpoint[k] = v

        # 获取当前模型状态字典
        state_dict = self.state_dict()

        # 移除分类头相关的权重
        keys_to_remove = ['head.weight', 'head.bias', 'head_dist.weight', 'head_dist.bias',
                          'head.0.weight', 'head.0.bias', 'head.1.weight', 'head.1.bias',
                          'classifier.weight', 'classifier.bias']

        for k in keys_to_remove:
            if k in mapped_checkpoint:
                print(f"Removing key {k} from pretrained checkpoint")
                del mapped_checkpoint[k]

        # 处理位置编码 - 关键修改部分
        if 'pos_embed' in mapped_checkpoint:
            pos_embed_checkpoint = mapped_checkpoint['pos_embed']
            pos_embed_current = state_dict['pos_embed']

            # 检查维度差异
            if pos_embed_checkpoint.shape != pos_embed_current.shape:
                print(
                    f"位置编码形状不匹配: 预训练模型 {pos_embed_checkpoint.shape} vs 当前模型 {pos_embed_current.shape}")

                # 如果是类token导致的差异 (通常是预训练模型第二维大1)
                if pos_embed_checkpoint.shape[1] == pos_embed_current.shape[1] + 1:
                    print("检测到类token差异，移除类token位置编码")
                    # 假设类token在第一个位置，移除它
                    pos_embed_checkpoint = pos_embed_checkpoint[:, 1:, :]
                    mapped_checkpoint['pos_embed'] = pos_embed_checkpoint
                    print(f"调整后的位置编码形状: {pos_embed_checkpoint.shape}")

                # 处理其他形状差异 - 使用插值
                elif pos_embed_current.shape[1] != pos_embed_checkpoint.shape[1]:
                    print("使用插值调整位置编码尺寸")
                    num_patches_current = int(self.patch_embed.num_patches)
                    num_patches_checkpoint = pos_embed_checkpoint.shape[1]

                    # 计算网格尺寸
                    h_checkpoint = w_checkpoint = int(num_patches_checkpoint ** 0.5)
                    h_current = w_current = int(num_patches_current ** 0.5)

                    # 重塑为2D网格进行插值
                    pos_embed_2d = pos_embed_checkpoint.reshape(
                        1, h_checkpoint, w_checkpoint, -1).permute(0, 3, 1, 2)
                    pos_embed_2d = F.interpolate(
                        pos_embed_2d, size=(h_current, w_current), mode='bicubic', align_corners=False)
                    pos_embed_interpolated = pos_embed_2d.permute(0, 2, 3, 1).reshape(
                        1, num_patches_current, -1)

                    mapped_checkpoint['pos_embed'] = pos_embed_interpolated
                    print(f"插值后的位置编码形状: {pos_embed_interpolated.shape}")

        # 处理特殊情况：如果是vim_s_midclstok_80p5acc模型
        # 创建动态映射以适应不同的层结构
        current_keys = list(state_dict.keys())
        for key in list(mapped_checkpoint.keys()):
            # 如果键存在于预训练模型但不在当前模型中
            if key not in current_keys:
                # 尝试查找匹配的键
                possible_matches = [k for k in current_keys if key.split('.')[-1] in k]
                if possible_matches and len(possible_matches) == 1:
                    print(f"自动映射: {key} -> {possible_matches[0]}")
                    mapped_checkpoint[possible_matches[0]] = mapped_checkpoint[key]
                    del mapped_checkpoint[key]

        # 加载权重（允许部分匹配）
        missing_keys, unexpected_keys = self.load_state_dict(mapped_checkpoint, strict=False)

        if missing_keys:
            print(f"缺失的键 ({len(missing_keys)}): {missing_keys[:10]}..." if len(missing_keys) > 10 else missing_keys)
        if unexpected_keys:
            print(f"意外的键 ({len(unexpected_keys)}): {unexpected_keys[:10]}..." if len(
                unexpected_keys) > 10 else unexpected_keys)

        print(f"成功加载ViM预训练权重")

    def interpolate_pos_embed(self, pos_embed, H, W):
        """插值位置编码以适应不同的输入尺寸"""
        num_patches = H * W
        if pos_embed.shape[1] == num_patches:
            return pos_embed

        # 重塑并插值
        patch_pos_embed = pos_embed.view(1, int(pos_embed.shape[1] ** 0.5), int(pos_embed.shape[1] ** 0.5), -1)
        patch_pos_embed = patch_pos_embed.permute(0, 3, 1, 2)
        patch_pos_embed = F.interpolate(patch_pos_embed, size=(H, W), mode='bicubic', align_corners=False)
        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).view(1, H * W, -1)

        return patch_pos_embed

    def forward(self, x):
        B, C, H, W = x.shape
        # Patch embedding
        x = self.patch_embed(x)  # [B, num_patches, embed_dim]
        # 获取patch网格尺寸
        patch_H, patch_W = self.patch_embed.grid_size

        # 位置编码
        pos_embed = self.interpolate_pos_embed(self.pos_embed, patch_H, patch_W)
        x = x + pos_embed
        x = self.pos_drop(x)

        # 存储多层特征
        features = []
        residual = None
        hidden_states = x

        # 通过Mamba layers
        for i, layer in enumerate(self.layers):
            hidden_states, residual = layer(hidden_states, residual)
            # 如果是要提取特征的层
            if (i + 1) in self.extract_layers:
                # 归一化
                if not self.fused_add_norm:
                    if residual is None:
                        norm_hidden_states = hidden_states
                    else:
                        norm_hidden_states = residual + hidden_states

                    feat_idx = self.extract_layers.index(i + 1)
                    norm_hidden_states = self.feature_norms[feat_idx](
                        norm_hidden_states.to(dtype=self.feature_norms[feat_idx].weight.dtype))
                else:
                    fused_add_norm_fn = rms_norm_fn if isinstance(self.feature_norms[0], RMSNorm) else layer_norm_fn
                    feat_idx = self.extract_layers.index(i + 1)
                    norm_hidden_states = fused_add_norm_fn(
                        hidden_states,
                        self.feature_norms[feat_idx].weight,
                        self.feature_norms[feat_idx].bias,
                        eps=self.feature_norms[feat_idx].eps,
                        residual=residual,
                        prenorm=False,
                        residual_in_fp32=self.residual_in_fp32,
                    )

                # 重塑为4D特征图 [B, C, H, W]
                feature_map = norm_hidden_states.transpose(1, 2).view(B, self.embed_dim, patch_H, patch_W)
                features.append(feature_map)

        return features


# SimAM模块
class SimAM(nn.Module):
    def __init__(self, e_lambda=1e-4):
        super(SimAM, self).__init__()
        self.activation = nn.Sigmoid()
        self.e_lambda = e_lambda

    def forward(self, x):
        b, c, h, w = x.size()
        n = w * h - 1
        x_minus_mu_square = (x - x.mean(dim=[2, 3], keepdim=True)).pow(2)
        y = x_minus_mu_square / (4 * (x_minus_mu_square.sum(dim=[2, 3], keepdim=True) / n + self.e_lambda)) + 0.5
        return x * self.activation(y)


# BFAM模块 - 来自B2CNet
class BFAM(nn.Module):
    def __init__(self, inp, out, dilation_rates=[1, 2, 3, 4]):  # 修改处：添加dilation_rates参数
        super(BFAM, self).__init__()
        self.pre_siam = SimAM()
        self.lat_siam = SimAM()

        out_1 = int(inp / 2)

        # 根据dilation_rates动态创建卷积层
        self.convs = nn.ModuleList()
        for rate in dilation_rates:
            self.convs.append(
                nn.Conv2d(inp, out_1, padding=rate, kernel_size=3,
                          groups=out_1, dilation=rate)
            )

        self.fuse = nn.Sequential(
            nn.Conv2d(out_1 * len(dilation_rates), out_1, kernel_size=1, padding=0),
            nn.BatchNorm2d(out_1),
            nn.ReLU(inplace=True)
        )

        self.fuse_siam = SimAM()

        self.out = nn.Sequential(
            nn.Conv2d(out_1, out, kernel_size=3, padding=1),
            nn.BatchNorm2d(out),
            nn.ReLU(inplace=True)
        )

    def forward(self, inp1, inp2, last_feature=None):
        x = torch.cat([inp1, inp2], dim=1)
        conv_outputs = []
        for conv in self.convs:
            conv_outputs.append(conv(x))
        cat = torch.cat(conv_outputs, dim=1)  # 修改处：使用动态生成的卷积输出
        fuse = self.fuse(cat)

        # 后续代码保持不变...
        inp1_siam = self.pre_siam(inp1)
        inp2_siam = self.lat_siam(inp2)

        inp1_mul = torch.mul(inp1_siam, fuse)
        inp2_mul = torch.mul(inp2_siam, fuse)
        fuse = self.fuse_siam(fuse)

        if last_feature is None:
            out = self.out(fuse + inp1 + inp2 + inp2_mul + inp1_mul)
        else:
            out = self.out(fuse + inp2_mul + inp1_mul + last_feature + inp1 + inp2)

        out = self.fuse_siam(out)
        return out


class CrossAttention(nn.Module):
    def __init__(self, in_channels, mode='both'):
        super(CrossAttention, self).__init__()
        self.in_channels = in_channels
        self.mode = mode

        self.query_conv_s2f = nn.Conv2d(in_channels, in_channels // 8, kernel_size=1)
        self.key_conv_s2f = nn.Conv2d(in_channels, in_channels // 8, kernel_size=1)
        self.value_conv_s2f = nn.Conv2d(in_channels, in_channels, kernel_size=1)

        self.query_conv_f2s = nn.Conv2d(in_channels, in_channels // 8, kernel_size=1)
        self.key_conv_f2s = nn.Conv2d(in_channels, in_channels // 8, kernel_size=1)
        self.value_conv_f2s = nn.Conv2d(in_channels, in_channels, kernel_size=1)

        #self.gamma_s = nn.Parameter(torch.zeros(1) * 0.7)
        #self.gamma_f = nn.Parameter(torch.zeros(1) *
        self.gamma_f = nn.Parameter(torch.tensor(0.7))
        self.gamma_s = nn.Parameter(torch.tensor(0.7))

        self.fusion = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )

        self.channel_bias = nn.Parameter(torch.ones(1, in_channels, 1, 1) * 0.05)

        # 用于可视化的中间结果
        self.last_attention_s2f = None
        self.last_attention_f2s = None
        self.last_out_s2f = None
        self.last_out_f2s = None

    def forward(self, spatial_features, frequency_features):
        batch_size, C, height, width = spatial_features.size()

        if self.mode in ['both', 's2f']:
            proj_query_s = self.query_conv_s2f(spatial_features).view(batch_size, -1, width * height).permute(0, 2, 1)
            proj_key_f = self.key_conv_s2f(frequency_features).view(batch_size, -1, width * height)
            proj_value_f = self.value_conv_s2f(frequency_features).view(batch_size, -1, width * height)

            attention_s2f = torch.bmm(proj_query_s, proj_key_f)
            attention_s2f = F.softmax(attention_s2f, dim=-1)

            self.last_attention_s2f = attention_s2f.detach()

            out_f = torch.bmm(proj_value_f, attention_s2f.permute(0, 2, 1))
            out_f = out_f.view(batch_size, C, height, width)
            out_f = self.gamma_f * out_f + frequency_features
            self.last_out_s2f = out_f.detach()
        else:
            out_f = frequency_features

        if self.mode in ['both', 'f2s']:
            proj_query_f = self.query_conv_f2s(frequency_features).view(batch_size, -1, width * height).permute(0, 2, 1)
            proj_key_s = self.key_conv_f2s(spatial_features).view(batch_size, -1, width * height)
            proj_value_s = self.value_conv_f2s(spatial_features).view(batch_size, -1, width * height)

            attention_f2s = torch.bmm(proj_query_f, proj_key_s)
            attention_f2s = F.softmax(attention_f2s, dim=-1)

            self.last_attention_f2s = attention_f2s.detach()

            out_s = torch.bmm(proj_value_s, attention_f2s.permute(0, 2, 1))
            out_s = out_s.view(batch_size, C, height, width)
            out_s = self.gamma_s * out_s + spatial_features
            self.last_out_f2s = out_s.detach()
        else:
            out_s = spatial_features

        out_combined = torch.cat([out_s, out_f], dim=1)
        out = self.fusion(out_combined)
        out = out + self.channel_bias

        return out

    def gamma_penalty(self):
        return 0.5 * (self.gamma_f ** 2 + self.gamma_s ** 2)


class ResidualTransferModule(nn.Module):

    def __init__(self, channels):
        super().__init__()
        self.transfer = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        identity = x  # 原始特征图F
        out = self.transfer(x)  # Conv1x1 + BN + ReLU
        return out - identity  # O = TransferModule(F) - F


class VimMultiDepthAggregator(nn.Module):
    """ViM特征聚合器 - 支持vim_small预训练模型"""

    def __init__(self, vim_extractor, target_channels=256):
        super(VimMultiDepthAggregator, self).__init__()
        self.vim_extractor = vim_extractor
        self.target_channels = target_channels
        self.embed_dim = vim_extractor.embed_dim
        self.extract_layers = vim_extractor.extract_layers
        self.num_layers = len(self.extract_layers)

        print(f"ViM聚合器：聚合 {self.num_layers} 层特征")

        # 为每一层创建特征适配器
        self.feature_adapters = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(self.embed_dim, target_channels, kernel_size=1),
                nn.BatchNorm2d(target_channels),
                nn.ReLU(inplace=True)
            ) for _ in range(self.num_layers)
        ])

        # 使用简单的注意力机制进行特征融合
        self.attention = nn.Sequential(
            nn.Conv2d(target_channels, target_channels // 4, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(target_channels // 4, self.num_layers, kernel_size=1),
            nn.Softmax(dim=1)  # 为每一层生成注意力权重
        )

        # 最终整合器
        self.fusion = nn.Sequential(
            nn.Conv2d(target_channels, target_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(target_channels),
            nn.ReLU(inplace=True)
        )

        # 调试标志 - 用于打印特征形状
        self.debug = False

    def forward(self, x):
        # 1. 确定输入类型并获取多层特征
        if isinstance(x, list):
            # 如果输入已经是特征列表，直接使用
            multi_layer_features = x
        else:
            # 如果输入是图像，则使用vim_extractor提取特征
            multi_layer_features = self.vim_extractor(x)

        if self.debug:
            print(f"提取的特征层数: {len(multi_layer_features)}")
            for i, feat in enumerate(multi_layer_features):
                print(f"层 {self.extract_layers[i]} 特征形状: {feat.shape}")

        # 确保提取的层数正确
        if len(multi_layer_features) != self.num_layers:
            raise ValueError(f"期望 {self.num_layers} 层特征，但获得了 {len(multi_layer_features)} 层")

        # 2. 确定目标尺寸（使用第一层特征图尺寸作为基准）
        target_size = multi_layer_features[0].shape[2:]

        # 3. 处理每层特征
        adapted_features = []
        for i, feat in enumerate(multi_layer_features):
            # 通道适配
            feat = self.feature_adapters[i](feat)

            # 调整空间尺寸
            if feat.shape[2:] != target_size:
                feat = F.interpolate(feat, size=target_size, mode='bilinear', align_corners=False)

            if self.debug:
                print(f"适配后第 {i} 层特征形状: {feat.shape}")

            adapted_features.append(feat)

        # 4. 计算注意力权重进行加权聚合
        # 首先计算参考特征 (所有特征的平均)
        reference = sum(adapted_features) / len(adapted_features)
        attention_weights = self.attention(reference)

        if self.debug:
            print(f"注意力权重形状: {attention_weights.shape}")

        # 加权聚合所有特征
        aggregated = torch.zeros_like(adapted_features[0])
        for i, feat in enumerate(adapted_features):
            weight = attention_weights[:, i:i+1]
            aggregated += feat * weight

        # 5. 最终处理
        output = self.fusion(aggregated)

        if self.debug:
            print(f"最终聚合特征形状: {output.shape}")
            # 首次运行后关闭调试信息
            self.debug = False

        return output



class DualBranchFusionNet(nn.Module):
    def __init__(self, num_classes, backbone='vim_small', pretrained=True, use_bfam=True, in_chans=3,
                 vim_pretrained=None, mobilevit_pretrained=None, freeze_vim_layers=0, mode='full',
                 cross_attn_mode='both', phase_mode='direct', deit3_pretrained=None):
        """
        Args:
            mode (str): 模式选择
                - 'full': 完整的双分支网络 (默认)
                - 'vim_only': 只使用ViM backbone的输出
                - 'spatial_only': 只使用空间域分支
                - 'frequency_only': 只使用频率域分支
        """
        super(DualBranchFusionNet, self).__init__()
        self.backbone_name = backbone
        self.freeze_vim_layers = freeze_vim_layers
        self.mode = mode
        mid_channels = 256
        self.cross_attn_mode = cross_attn_mode
        self.phase_mode = phase_mode
        self.mid_channels = mid_channels
        self.num_classes = num_classes
        print(f"===交叉注意力模式:{cross_attn_mode}==")

        print(f"=== 消融实验模式: {mode} ===")
        self.use_bfam = use_bfam if not backbone.startswith('mobilevit_') else False
        # 加载预训练的骨干网络
        if backbone == 'resnet50':
            base_model = models.resnet50(pretrained=pretrained)
            backbone_out_channels = 2048
            # 定义ResNet的各层
            self.conv1 = base_model.conv1
            self.bn1 = base_model.bn1
            self.relu = base_model.relu
            self.maxpool = base_model.maxpool
            self.layer1 = base_model.layer1  # 输出通道: 256
            self.layer2 = base_model.layer2  # 输出通道: 512
            self.layer3 = base_model.layer3  # 输出通道: 1024
            self.layer4 = base_model.layer4  # 输出通道: 2048
            feature_dims = [256, 512, 1024, 2048]
        elif backbone == 'deit3_small':
            from .deit3_backbone import DeiT3LastLayer
            self.deit3 = DeiT3LastLayer(pretrained=pretrained and deit3_pretrained is None,
                                       checkpoint=deit3_pretrained)
            backbone_out_channels = self.deit3.out_channels
            self.use_bfam = False
        elif backbone == 'resnet18':
            base_model = models.resnet18(pretrained=pretrained)
            backbone_out_channels = 512
            # 定义ResNet的各层
            self.conv1 = base_model.conv1
            self.bn1 = base_model.bn1
            self.relu = base_model.relu
            self.maxpool = base_model.maxpool
            self.layer1 = base_model.layer1  # 输出通道: 64
            self.layer2 = base_model.layer2  # 输出通道: 128
            self.layer3 = base_model.layer3  # 输出通道: 256
            self.layer4 = base_model.layer4  # 输出通道: 512
            feature_dims = [64, 128, 256, 512]
        elif backbone == 'vim_tiny':  # 添加vim_tiny配置
            self.vim = VisionMambaFeatureExtractor(
                in_chans=in_chans,
                embed_dim=192,  # ViM-Tiny的embed_dim是192
                depth=24,  # 保持深度为24
                extract_layers=[1, 2, 3, 4, 6, 9, 12, 15, 18, 21, 23, 24],  # 与其他ViM模型保持一致
                d_state=16,
                drop_path_rate=0.1,
                rms_norm=True
            )

            # 初始化ViM聚合器
            self.vim_aggregator = VimMultiDepthAggregator(self.vim, target_channels=mid_channels)

            # 加载预训练权重
            if vim_pretrained is not None:
                self.vim.load_pretrained(vim_pretrained)
                if freeze_vim_layers > 0:
                    print(f"冻结ViM前{freeze_vim_layers}层...")
                    for i, layer in enumerate(self.vim.layers):
                        if i < freeze_vim_layers:
                            for param in layer.parameters():
                                param.requires_grad = False
                    # 也冻结patch embedding和position embedding
                    for param in self.vim.patch_embed.parameters():
                        param.requires_grad = False
                    self.vim.pos_embed.requires_grad = False

            backbone_out_channels = mid_channels  # 聚合后的通道数

        elif backbone == 'vim_base':  # 添加vim_base配置
            self.vim = VisionMambaFeatureExtractor(
                in_chans=in_chans,
                embed_dim=768,  # ViM-Base的embed_dim是768
                depth=24,  # ViM-Base的深度是24
                extract_layers=[1, 2, 3, 4, 6, 9, 12, 15, 18, 21, 23, 24],
                d_state=16,
                drop_path_rate=0.1,
                rms_norm=True
            )

            # 初始化ViM聚合器
            self.vim_aggregator = VimMultiDepthAggregator(self.vim, target_channels=mid_channels)

            # 加载预训练权重
            if vim_pretrained is not None:
                self.vim.load_pretrained(vim_pretrained)
                if freeze_vim_layers > 0:
                    print(f"冻结ViM前{freeze_vim_layers}层...")
                    for i, layer in enumerate(self.vim.layers):
                        if i < freeze_vim_layers:
                            for param in layer.parameters():
                                param.requires_grad = False
                    # 也冻结patch embedding和position embedding
                    for param in self.vim.patch_embed.parameters():
                        param.requires_grad = False
                    self.vim.pos_embed.requires_grad = False

            backbone_out_channels = mid_channels  # 聚合后的通道数

        elif backbone == 'vim_small':
            self.vim = VisionMambaFeatureExtractor(
                in_chans=in_chans,  # 关键修改：传递输入通道数
                embed_dim=384,  # 根据文档2设置embed_dim
                depth=24,
                extract_layers=[1,2,3,4,6,9,12,15,18,21,23,24],  # 8层选择性提取
                d_state=16,
                drop_path_rate=0.1,
                rms_norm=True
            )

            # 初始化ViM聚合器
            self.vim_aggregator = VimMultiDepthAggregator(self.vim, target_channels=mid_channels)

            # 加载预训练权重
            if vim_pretrained is not None:
                self.vim.load_pretrained(vim_pretrained)
                if freeze_vim_layers > 0:
                    print(f"冻结ViM前{freeze_vim_layers}层...")
                    for i, layer in enumerate(self.vim.layers):
                        if i < freeze_vim_layers:
                            for param in layer.parameters():
                                param.requires_grad = False
                    # 也冻结patch embedding和position embedding
                    for param in self.vim.patch_embed.parameters():
                        param.requires_grad = False
                    self.vim.pos_embed.requires_grad = False

            backbone_out_channels = mid_channels  # 聚合后的通道数
        elif backbone == 'mobilenetv2':
            # 加载MobileNetV2预训练模型
            base_model = models.mobilenet_v2(pretrained=pretrained)
            backbone_out_channels = 1280  # MobileNetV2最后一层通道数

            # 提取MobileNetV2的特征层
            self.features = base_model.features


            self.layer1 = nn.Sequential(*list(self.features.children())[0:4])  # 输出: 24
            self.layer2 = nn.Sequential(*list(self.features.children())[4:7])  # 输出: 32
            self.layer3 = nn.Sequential(*list(self.features.children())[7:14])  # 输出: 96
            self.layer4 = nn.Sequential(*list(self.features.children())[14:])  # 输出: 1280

            feature_dims = [24, 32, 96, 1280]

            self.conv1 = None
            self.bn1 = None
            self.relu = None
            self.maxpool = None
        elif backbone == 'mobilevit_xs':  # 新增 MobileViTv3-XS 骨干网络
            self.mobilevit = MobileViTv3FeatureExtractor(in_channels=in_chans, mode='x_small_v3')
            if mobilevit_pretrained is not None:
                matched, missing, unexpected = self.mobilevit.load_pretrained(mobilevit_pretrained)
                if matched < len(self.mobilevit.state_dict()) * 0.3:  # 如果匹配率低于30%
                    print(f"警告: 预训练权重匹配率较低 ({matched}/{len(self.mobilevit.state_dict())})")
                    print("建议检查预训练权重文件或使用随机初始化")
            backbone_out_channels = self.mobilevit.out_channels  # MobileViTv3FeatureExtractor 会计算并存储输出通道数

            # 对于 MobileViTv3，不使用 ResNet/MobileNetV2 的这些层
            self.conv1 = None
            self.bn1 = None
            self.relu = None
            self.maxpool = None
            self.layer1 = None
            self.layer2 = None
            self.layer3 = None
            self.layer4 = None
        else:
            raise ValueError(f"不支持的骨干网络: {backbone}")



        # 残差转换模块
        self.residual_transfer_high = ResidualTransferModule(backbone_out_channels)  # 用于骨干输出
        self.residual_transfer_low = ResidualTransferModule(mid_channels)

        # 特征降维层
        self.reduce_dim = nn.Conv2d(backbone_out_channels, mid_channels, kernel_size=1)

        self.use_bfam = use_bfam and backbone != 'deit3_small'
        mid_channels = 256

        # 如果使用BFAM聚合特征（仅适用于ResNet）
        if self.use_bfam and not backbone.startswith('vim') and not backbone.startswith('mobilevit_'):
            if backbone == 'resnet50':
                feature_dims = [256, 512, 1024, 2048]
            elif backbone == 'resnet18':
                feature_dims = [64, 128, 256, 512]
            elif backbone == 'mobilenetv2':
                feature_dims = [24, 32, 96, 1280]
            # 特征适配器 - 将不同层特征通道数统一为mid_channels
            self.feature_adapters = nn.ModuleList()
            for dim in feature_dims:
                self.feature_adapters.append(
                    nn.Sequential(
                        nn.Conv2d(dim, mid_channels, kernel_size=1),
                        nn.BatchNorm2d(mid_channels),
                        nn.ReLU(inplace=True)
                    )
                )
            # BFAM模块 - 用于特征聚合
            self.bfam_1_2 = BFAM(mid_channels * 2, mid_channels, dilation_rates=[1, 2])  # 小膨胀率
            self.bfam_3_4 = BFAM(mid_channels * 2, mid_channels, dilation_rates=[3, 4])  # 大膨胀率
            self.final_bfam = BFAM(mid_channels * 2, mid_channels)  # 最终聚合

            # 最终BFAM输出的处理层
            self.bfam_output_conv = nn.Sequential(
                nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(mid_channels),
                nn.ReLU(inplace=True)
            )

        # 添加位置编码模块
        self.pos_encoder = PositionalEncoding2D(mid_channels, max_h=64, max_w=64)

        # 根据模式决定是否创建分支模块
        if self.mode in ['full', 'full_no_crossattn', 'spatial_only', 'dual_spatial']:
            self.spatial_branch = SRModule(channels=mid_channels)
            print("✓ 空间域分支已创建")

        if self.mode in ['full', 'full_no_crossattn', 'frequency_only','dual_frequency']:
            self.frequency_branch = FSDAFrequencyBranch(
                in_channels=mid_channels,
                out_channels=mid_channels,
                phase_mode=phase_mode
            )
            print("✓ 频率域分支已创建")

        if self.mode == 'dual_spatial':
            self.spatial_branch2 = SRModule(channels=mid_channels)
            print("✓ 第二个空间域分支已创建")

        # 为dual_frequency模式创建第二个频率分支
        if self.mode == 'dual_frequency':
            self.frequency_branch2 = FSDAFrequencyBranch(
                in_channels=mid_channels,
                out_channels=mid_channels,
                phase_mode=phase_mode
            )
            print("✓ 第二个频率域分支已创建")

        if self.mode in ['full','dual_spatial','dual_frequency']:
            # 双向交叉注意力融合模块（仅在full模式下使用）
            self.cross_attention = CrossAttention(mid_channels,mode=self.cross_attn_mode)
            print("✓ 交叉注意力融合模块已创建")



        # 全局池化
        self.global_pool = nn.AdaptiveAvgPool2d(1)

        # 分类器
        self.classifier = nn.Sequential(
            nn.Linear(mid_channels, mid_channels // 2),
            nn.ELU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(mid_channels // 2, num_classes)
        )

        # 特征可视化使用的辅助分类器（根据模式调整）
        if self.mode in ['full','full_no_crossattn' ,'spatial_only','dual_spatial']:
            self.spatial_classifier = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(mid_channels, num_classes)
            )

        if self.mode in ['full', 'full_no_crossattn' ,'frequency_only','dual_frequency']:
            self.frequency_classifier = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(mid_channels, num_classes)
            )

    def forward(self, x):
        if self.backbone_name.startswith('vim'):
            # ViM处理流程
            if x.shape[1] == 1:  # 灰度图转RGB
                x = x.repeat(1, 3, 1, 1)
            elif x.shape[1] == 4:  # RGBA转RGB
                x = x[:, :3, :, :]
            if isinstance(x, list):
                print("Warning: Input to ViM is a list, using first element")
                x = x[0]

            with torch.no_grad() if self.freeze_vim_layers > 0 else torch.enable_grad():
                vim_feats = self.vim(x)

            # 通过聚合器聚合特征
            x = self.vim_aggregator(vim_feats)

            # 应用位置编码和残差转换
            x = self.pos_encoder(x)
            bfam_feature = self.residual_transfer_low(x)
            bfam_feature = bfam_feature + x * 0.1
        elif self.backbone_name == 'deit3_small':
            # Last transformer layer, CLS removed; no multi-layer aggregation.
            features = self.deit3(x)
            x = self.residual_transfer_high(features)
            x = self.reduce_dim(x)
            x = self.pos_encoder(x)
            bfam_feature = x
        elif self.backbone_name == 'mobilevit_xs':
            # MobileViTv3 处理流程
            if x.shape[1] == 1:  # 灰度图转RGB
                x = x.repeat(1, 3, 1, 1)
            elif x.shape[1] == 4:  # RGBA转RGB
                x = x[:, :3, :, :]

            # 提取 MobileViTv3 特征
            features = self.mobilevit(x)

            # 应用残差转换和降维
            x = self.residual_transfer_high(features)
            x = self.reduce_dim(x)
            x = self.pos_encoder(x)
            bfam_feature = x  # MobileViTv3 的最终特征
        else:
            # ResNet的原有处理流程（保持不变）
            if self.backbone_name == 'resnet50':
                x = self.conv1(x)
                x = self.bn1(x)
                x = self.relu(x)
                x = self.maxpool(x)
                f1 = self.layer1(x)
                f2 = self.layer2(f1)
                f3 = self.layer3(f2)
                f4 = self.layer4(f3)
            elif self.backbone_name == 'resnet18':
                x = self.conv1(x)
                x = self.bn1(x)
                x = self.relu(x)
                x = self.maxpool(x)
                f1 = self.layer1(x)
                f2 = self.layer2(f1)
                f3 = self.layer3(f2)
                f4 = self.layer4(f3)
            elif self.backbone_name == 'mobilenetv2':

                f1 = self.layer1(x)
                f2 = self.layer2(f1)
                f3 = self.layer3(f2)
                f4 = self.layer4(f3)

            if self.use_bfam:
                # BFAM聚合（保持不变）
                adapted = [adapter(f) for adapter, f in zip(self.feature_adapters, [f1, f2, f3, f4])]
                a1, a2, a3, a4 = adapted
                a2 = F.interpolate(a2, a1.shape[2:], mode='bilinear')
                fused_1_2 = self.bfam_1_2(a1, a2)
                a3 = F.interpolate(a3, a4.shape[2:], mode='bilinear')
                fused_3_4 = self.bfam_3_4(a3, a4)
                fused_3_4 = F.interpolate(fused_3_4, fused_1_2.shape[2:], mode='bilinear')
                final_fused = self.final_bfam(fused_1_2, fused_3_4)
                x = self.residual_transfer_low(final_fused)
                x = self.pos_encoder(x)
                bfam_feature = x
            else:
                x = self.residual_transfer_high(f4)
                x = self.reduce_dim(x)
                x = self.pos_encoder(x)
                bfam_feature = x

        # 根据模式进行不同的处理
        if self.mode == 'vim_only':
            # 模式1: 只使用ViM backbone的输出
            final_features = bfam_feature

        elif self.mode == 'spatial_only':
            # 模式2: 只使用空间域分支
            spatial_features = self.spatial_branch(x)


            # 确保空间特征与backbone特征尺寸一致
            if spatial_features.shape[2:] != bfam_feature.shape[2:]:
                spatial_features = F.interpolate(
                    spatial_features,
                    size=bfam_feature.shape[2:],
                    mode='bilinear',
                    align_corners=False
                )
            final_features = spatial_features + bfam_feature

        elif self.mode == 'frequency_only':
            # 模式3: 只使用频率域分支
            frequency_features = self.frequency_branch(x)

            # 确保频率特征与backbone特征尺寸一致
            if frequency_features.shape[2:] != bfam_feature.shape[2:]:
                frequency_features = F.interpolate(
                    frequency_features,
                    size=bfam_feature.shape[2:],
                    mode='bilinear',
                    align_corners=False
                )
            final_features = frequency_features + bfam_feature

        elif self.mode == 'full':
            # 模式4: 完整的双分支网络
            # 空间域分支处理
            spatial_features = self.spatial_branch(x)

            # 频率域分支处理
            frequency_features = self.frequency_branch(x)

            # 确保两个分支输出尺寸一致
            if spatial_features.shape[2:] != frequency_features.shape[2:]:
                spatial_features = F.interpolate(
                    spatial_features,
                    size=frequency_features.shape[2:],
                    mode='bilinear',
                    align_corners=False
                )
            self.last_spatial = spatial_features.detach()
            self.last_frequency = frequency_features.detach()
            # 使用双向交叉注意力机制融合特征
            fused_features = self.cross_attention(spatial_features, frequency_features)

            if fused_features.shape[2:] != bfam_feature.shape[2:]:
                fused_features = F.interpolate(
                    fused_features,
                    size=bfam_feature.shape[2:],
                    mode='bilinear',
                    align_corners=False
                )

            final_features = fused_features + bfam_feature
        elif self.mode == 'full_no_crossattn':
            spatial_features = self.spatial_branch(x)
            frequency_features = self.frequency_branch(x)

            # 确保两个分支输出尺寸一致
            if spatial_features.shape[2:] != frequency_features.shape[2:]:
                spatial_features = F.interpolate(
                    spatial_features,
                    size=frequency_features.shape[2:],
                    mode='bilinear',
                    align_corners=False
                )

            # 不使用交叉注意力，而是简单相加
            fused_features = spatial_features + frequency_features

            if fused_features.shape[2:] != bfam_feature.shape[2:]:
                fused_features = F.interpolate(
                    fused_features,
                    size=bfam_feature.shape[2:],
                    mode='bilinear',
                    align_corners=False
                )

            final_features = fused_features + bfam_feature
        elif self.mode == 'dual_spatial':
            # 模式: 两个空间分支 + 双向交叉注意力
            spatial_features1 = self.spatial_branch(x)
            spatial_features2 = self.spatial_branch2(x)

            # 确保两个分支输出尺寸一致
            if spatial_features1.shape[2:] != spatial_features2.shape[2:]:
                spatial_features2 = F.interpolate(
                    spatial_features2,
                    size=spatial_features1.shape[2:],
                    mode='bilinear',
                    align_corners=False
                )

            self.last_spatial = spatial_features1.detach()
            self.last_frequency = spatial_features2.detach()  # 用spatial2替代frequency用于可视化

            # 使用双向交叉注意力机制融合两个空间分支
            fused_features = self.cross_attention(spatial_features1, spatial_features2)

            if fused_features.shape[2:] != bfam_feature.shape[2:]:
                fused_features = F.interpolate(
                    fused_features,
                    size=bfam_feature.shape[2:],
                    mode='bilinear',
                    align_corners=False
                )

            final_features = fused_features + bfam_feature

        elif self.mode == 'dual_frequency':
            # 模式: 两个频率分支 + 双向交叉注意力
            frequency_features1 = self.frequency_branch(x)
            frequency_features2 = self.frequency_branch2(x)

            # 确保两个分支输出尺寸一致
            if frequency_features1.shape[2:] != frequency_features2.shape[2:]:
                frequency_features2 = F.interpolate(
                    frequency_features2,
                    size=frequency_features1.shape[2:],
                    mode='bilinear',
                    align_corners=False
                )

            self.last_spatial = frequency_features1.detach()  # 用frequency1替代spatial用于可视化
            self.last_frequency = frequency_features2.detach()

            # 使用双向交叉注意力机制融合两个频率分支
            fused_features = self.cross_attention(frequency_features1, frequency_features2)

            if fused_features.shape[2:] != bfam_feature.shape[2:]:
                fused_features = F.interpolate(
                    fused_features,
                    size=bfam_feature.shape[2:],
                    mode='bilinear',
                    align_corners=False
                )

            final_features = fused_features + bfam_feature
        else:
            raise ValueError(f"不支持的模式: {self.mode}")

        # 全局池化
        pooled_features = self.global_pool(final_features).view(x.size(0), -1)

        # 分类
        output = self.classifier(pooled_features)

        if self.training:
            # 根据模式返回相应的辅助输出
            if self.mode == 'vim_only':
                # vim_only模式只有主输出，创建虚拟辅助输出
                return [output, output, output]  # 主输出重复三次以保持一致性
            elif self.mode == 'spatial_only':
                # 空间模式有两个输出
                spatial_out = self.spatial_classifier(spatial_features)
                return [output, spatial_out, output]  # 使用主输出作为第三个输出占位
            elif self.mode == 'frequency_only':
                # 频率模式有两个输出
                frequency_out = self.frequency_classifier(frequency_features)
                return [output, output, frequency_out]  # 使用主输出作为第二个输出占位
            elif self.mode == 'dual_spatial':
                # 两个空间分支的辅助输出
                spatial_out1 = self.spatial_classifier(spatial_features1)
                # 需要为spatial_features2创建分类器
                if not hasattr(self, 'spatial_classifier2'):
                    self.spatial_classifier2 = nn.Sequential(
                        nn.AdaptiveAvgPool2d(1),
                        nn.Flatten(),
                        nn.Linear(self.mid_channels, self.num_classes)
                    ).to(spatial_features2.device)
                spatial_out2 = self.spatial_classifier2(spatial_features2)
                return [output, spatial_out1, spatial_out2]
            elif self.mode == 'dual_frequency':
                # 两个频率分支的辅助输出
                frequency_out1 = self.frequency_classifier(frequency_features1)
                if not hasattr(self, 'frequency_classifier2'):
                    self.frequency_classifier2 = nn.Sequential(
                        nn.AdaptiveAvgPool2d(1),
                        nn.Flatten(),
                        nn.Linear(self.mid_channels, self.num_classes)
                    ).to(frequency_features2.device)
                frequency_out2 = self.frequency_classifier2(frequency_features2)
                return [output, frequency_out1, frequency_out2]
            else:  # 'full'
                # 完整模式有三个输出
                spatial_out = self.spatial_classifier(spatial_features)
                frequency_out = self.frequency_classifier(frequency_features)
                return [output, spatial_out, frequency_out]
        else:
            return output
