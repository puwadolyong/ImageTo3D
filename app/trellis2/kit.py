"""What the files from ComfyUI need, without ComfyUI. Layers are made without filling them: the weights come from a file."""
import math
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn


class _Empty:
    def reset_parameters(self):
        return None


class Linear(_Empty, nn.Linear):
    pass


class LayerNorm(_Empty, nn.LayerNorm):
    pass


class Conv2d(_Empty, nn.Conv2d):
    pass


class Conv3d(_Empty, nn.Conv3d):
    pass


def cast_to(x, dtype=None, device=None, **_):
    return x.to(dtype=dtype, device=device)


layers = SimpleNamespace(Linear=Linear, LayerNorm=LayerNorm, Conv2d=Conv2d, Conv3d=Conv3d)
ops = SimpleNamespace(disable_weight_init=layers, cast_to=cast_to, cast_to_input=lambda weight, x, **_: weight.to(x), **vars(layers))
model_management = SimpleNamespace(cast_to=cast_to, get_free_memory=lambda device=None: torch.cuda.mem_get_info(device)[0] + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))


class AttentionTensorContainer:
    """Holds a tensor until the attention takes it, so that its memory is free as early as possible."""

    def __init__(self, tensor):
        self.tensor = tensor

    def take(self):
        tensor, self.tensor = self.tensor, None
        return tensor


def optimized_attention(q, k, v, heads, mask=None, skip_reshape=True, skip_output_reshape=False, **_):
    q, k, v = (x.take() if isinstance(x, AttentionTensorContainer) else x for x in (q, k, v))
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    return out if skip_output_reshape else out.transpose(1, 2).flatten(2)


def optimized_attention_for_device(*_, **__):
    return optimized_attention


class ComfyAttention(nn.Module):
    function = config = None


def apply_rope1(x, turns):
    pairs = x.to(turns.dtype).reshape(*x.shape[:-1], -1, 1, 2)
    if pairs.shape[2] != 1 and turns.shape[2] != 1 and pairs.shape[2] != turns.shape[2]:
        turns = turns[:, :, :pairs.shape[2]]
    return (turns[..., 0] * pairs[..., 0]).addcmul_(turns[..., 1], pairs[..., 1]).reshape(x.shape).type_as(x)


def apply_rope(q, k, turns):
    return apply_rope1(q, turns), apply_rope1(k, turns)


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size, frequency_embedding_size=256, dtype=None, device=None, operations=None):
        super().__init__()
        self.mlp = nn.Sequential(Linear(frequency_embedding_size, hidden_size, dtype=dtype, device=device), nn.SiLU(), Linear(hidden_size, hidden_size, dtype=dtype, device=device))
        self.size = frequency_embedding_size

    def forward(self, t, out_dtype):
        speed = torch.arange(self.size // 2, dtype=torch.float32, device=t.device).mul_(-math.log(10000) / (self.size // 2)).exp_()
        angle = t[:, None].float() * speed[None]
        return self.mlp(torch.cat([angle.cos(), angle.sin()], -1).to(out_dtype))


class LayerScale(nn.Module):
    def __init__(self, dim, dtype, device, operations):
        super().__init__()
        self.lambda1 = nn.Parameter(torch.empty(dim, device=device, dtype=dtype))

    def forward(self, x):
        return x * self.lambda1.to(x)
