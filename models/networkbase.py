import torch
import math
import torch.nn as nn
import torch.nn.functional as F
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
        if (backbone, mode, cross_attn_mode, phase_mode) != ('vim_small', 'full', 'both', 'direct'):
            raise ValueError('This release supports the complete SF-ViM model only.')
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

        # 加载预训练的骨干网络
        self.vim = VisionMambaFeatureExtractor(
            in_chans=in_chans,  # 关键修改：传递输入通道数
            embed_dim=384,  # 根据文档2设置embed_dim
            depth=24,
            extract_layers=[1,2,3,4,6,9,12,15,18,21,23,24],  # 8层选择性提取
            d_state=16,
            drop_path_rate=0.1,
            rms_norm=True
        )
        self.vim_aggregator = VimMultiDepthAggregator(self.vim, target_channels=mid_channels)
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



        # 残差转换模块
        self.residual_transfer_high = ResidualTransferModule(backbone_out_channels)  # 用于骨干输出
        self.residual_transfer_low = ResidualTransferModule(mid_channels)

        # 特征降维层
        self.reduce_dim = nn.Conv2d(backbone_out_channels, mid_channels, kernel_size=1)

        mid_channels = 256


        # 添加位置编码模块
        self.pos_encoder = PositionalEncoding2D(mid_channels, max_h=64, max_w=64)

        self.spatial_branch = SRModule(channels=mid_channels)
        print("✓ 空间域分支已创建")

        self.frequency_branch = FSDAFrequencyBranch(
            in_channels=mid_channels,
            out_channels=mid_channels,
            phase_mode=phase_mode
        )
        print("✓ 频率域分支已创建")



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

        self.spatial_classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(mid_channels, num_classes)
        )

        self.frequency_classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(mid_channels, num_classes)
        )

    def forward(self, x):
        if x.shape[1] == 1:  # 灰度图转RGB
            x = x.repeat(1, 3, 1, 1)
        elif x.shape[1] == 4:  # RGBA转RGB
            x = x[:, :3, :, :]
        if isinstance(x, list):
            print("Warning: Input to ViM is a list, using first element")
            x = x[0]
        with torch.no_grad() if self.freeze_vim_layers > 0 else torch.enable_grad():
            vim_feats = self.vim(x)
        x = self.vim_aggregator(vim_feats)
        x = self.pos_encoder(x)
        bfam_feature = self.residual_transfer_low(x)
        bfam_feature = bfam_feature + x * 0.1

        spatial_features = self.spatial_branch(x)
        frequency_features = self.frequency_branch(x)
        if spatial_features.shape[2:] != frequency_features.shape[2:]:
            spatial_features = F.interpolate(
                spatial_features,
                size=frequency_features.shape[2:],
                mode='bilinear',
                align_corners=False
            )
        self.last_spatial = spatial_features.detach()
        self.last_frequency = frequency_features.detach()
        fused_features = self.cross_attention(spatial_features, frequency_features)
        if fused_features.shape[2:] != bfam_feature.shape[2:]:
            fused_features = F.interpolate(
                fused_features,
                size=bfam_feature.shape[2:],
                mode='bilinear',
                align_corners=False
            )
        final_features = fused_features + bfam_feature

        # 全局池化
        pooled_features = self.global_pool(final_features).view(x.size(0), -1)

        # 分类
        output = self.classifier(pooled_features)

        if self.training:
            spatial_out = self.spatial_classifier(spatial_features)
            frequency_out = self.frequency_classifier(frequency_features)
            return [output, spatial_out, frequency_out]
        return output
