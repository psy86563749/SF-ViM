"""Forward operation estimates; parameters are counted separately.

One multiply-add is two FLOPs. Mamba scan uses the conventional 9*B*L*D*N
estimate plus skip/gating. FFT, activations, normalization, softmax, indexing,
and general elementwise operations are excluded. This is not a complete FLOP
count and must be reported with these exclusions.
"""
import math
import torch
from torch import nn
from torch.overrides import TorchFunctionMode


def parameter_counts(model):
    params = list(model.parameters())  # PyTorch deduplicates shared weights.
    return sum(p.numel() for p in params), sum(p.numel() for p in params if p.requires_grad)


def mamba_flops(module, shape):
    if module.bimamba_type not in ('none', 'v2') or not module.use_fast_path:
        raise ValueError('Mamba estimate supports fast-path none/v2 only')
    b, length, width = shape
    inner, state, rank = module.d_inner, module.d_state, module.dt_rank
    directions = 2 if module.bimamba_type == 'v2' else 1
    projections = 2 * b * length * (width * 2 * inner + inner * width)
    directional = b * length * (
        2 * inner * module.d_conv +
        2 * inner * (rank + 2 * state) + 2 * rank * inner +
        9 * inner * state + 2 * inner
    )
    return projections + directions * directional


def estimate_forward_flops(model, x):
    counters = {'standard_layers': 0, 'mamba_estimate': 0, 'functional_products': 0}
    handles = []
    mamba_depth = [0]
    mixers = [m for m in model.modules() if type(m).__name__ == 'Mamba' and hasattr(m, 'd_inner')]
    mixer_children = {id(c) for m in mixers for c in m.modules() if c is not m}

    def mixer_pre(module, inputs):
        counters['mamba_estimate'] += mamba_flops(module, inputs[0].shape)
        mamba_depth[0] += 1

    def mixer_post(module, inputs, output):
        mamba_depth[0] -= 1

    def layer_hook(module, inputs, output):
        if isinstance(module, nn.Linear):
            counters['standard_layers'] += 2 * output.numel() * module.in_features
        else:
            counters['standard_layers'] += 2 * output.numel() * (module.in_channels // module.groups) * math.prod(module.kernel_size)

    class Products(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if not mamba_depth[0] and func in (torch.bmm, torch.matmul, torch.Tensor.matmul, torch.Tensor.__matmul__):
                left = args[0] if args else kwargs['input']
                counters['functional_products'] += 2 * result.numel() * left.shape[-1]
            elif not mamba_depth[0] and func is torch.nn.functional.scaled_dot_product_attention:
                q, k, v = args[:3] if len(args) >= 3 else (kwargs['query'], kwargs['key'], kwargs['value'])
                counters['functional_products'] += 2 * math.prod(q.shape[:-2]) * q.shape[-2] * k.shape[-2] * (q.shape[-1] + v.shape[-1])
            return result

    try:
        for module in model.modules():
            if module in mixers:
                handles.append(module.register_forward_pre_hook(mixer_pre))
                handles.append(module.register_forward_hook(mixer_post))
            elif id(module) not in mixer_children and isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d)):
                handles.append(module.register_forward_hook(layer_hook))
        with torch.no_grad(), Products():
            model(x)
    finally:
        for handle in handles:
            handle.remove()
    return {name: value / 1e9 for name, value in counters.items()}
