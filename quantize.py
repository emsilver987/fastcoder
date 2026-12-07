"""int8 weights, one scale per output row."""

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F


class LinearInt8(nn.Module):
    def __init__(self, weight, scale, bias):
        super().__init__()
        # weight: int8 (out, in). scale: fp32 (out,).
        self.register_buffer("weight", weight)
        self.register_buffer("scale", scale)
        if bias is None:
            self.bias = None
        else:
            self.bias = nn.Parameter(bias.detach().float().clone())

    @classmethod
    def from_linear(cls, linear):
        weight = linear.weight.detach().float()
        # 127 not 128, so zero stays exact
        scale = weight.abs().amax(dim=1).clamp(min=1e-8) / 127.0
        quantized = torch.round(weight / scale[:, None]).clamp(-127, 127).to(torch.int8)
        return cls(quantized, scale, linear.bias)

    def forward(self, x):
        restored = self.weight.float() * self.scale[:, None]
        return F.linear(x, restored, self.bias)


def quantize_model(model):
    """Copy. nn.Linear becomes LinearInt8, so lm_head stops sharing the embedding."""
    quantized = copy.deepcopy(model)
    quantized.eval()
    for module in quantized.modules():
        for name, child in list(module.named_children()):
            if isinstance(child, nn.Linear):
                setattr(module, name, LinearInt8.from_linear(child))
    return quantized


def linear_weight_bytes(model):
    """Linear weights, plus the int8 scales."""
    total = 0
    for module in model.modules():
        if isinstance(module, nn.Linear):
            total += module.weight.numel() * module.weight.element_size()
        elif isinstance(module, LinearInt8):
            total += module.weight.numel() * module.weight.element_size()
            total += module.scale.numel() * module.scale.element_size()
    return total
