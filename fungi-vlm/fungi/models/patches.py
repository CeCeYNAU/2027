"""A Qwen3-VL patch is exactly one kernel, so its Conv3d is a matrix product."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from fungi.io import check


class SinglePatchLinear(nn.Module):
    """Share the original frozen kernel and bias. Nothing in the checkpoint changes."""

    def __init__(self, conv: nn.Conv3d):
        super().__init__()
        check(
            isinstance(conv, nn.Conv3d)
            and conv.groups == 1
            and conv.stride == conv.kernel_size
            and conv.padding == (0, 0, 0)
            and conv.dilation == (1, 1, 1),
            "该视觉投影不能展开为线性层",
        )
        self.weight = conv.weight
        self.bias = conv.bias

    def forward(self, x: torch.Tensor):
        check(x.ndim == 5 and x.shape[1:] == self.weight.shape[1:], "视觉块形状必须与单个卷积核匹配")
        z = F.linear(x.flatten(1), self.weight.flatten(1), self.bias)
        return z[:, :, None, None, None]
