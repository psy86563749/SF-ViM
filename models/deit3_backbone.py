"""Last-layer DeiT III patch features, without classification head or CLS token."""
import torch
from torch import nn
import timm


class DeiT3LastLayer(nn.Module):
    def __init__(self, pretrained=False, checkpoint=None):
        super().__init__()
        self.model = timm.create_model('deit3_small_patch16_224', pretrained=pretrained, num_classes=0)
        self.out_channels = self.model.num_features
        if checkpoint is not None:
            state = torch.load(checkpoint, map_location='cpu', weights_only=True)
            state = state.get('model', state.get('state_dict', state))
            state = {k.removeprefix('module.'): v for k, v in state.items()}
            state = {k: v for k, v in state.items() if not k.startswith('head.')}
            self.model.load_state_dict(state, strict=True)

    def forward(self, x):
        height, width = x.shape[-2] // 16, x.shape[-1] // 16
        tokens = self.model.forward_features(x)
        tokens = tokens[:, self.model.num_prefix_tokens:]
        if tokens.shape[1] != height * width:
            raise ValueError('Unexpected DeiT III patch-token count')
        return tokens.transpose(1, 2).reshape(x.shape[0], self.out_channels, height, width)
