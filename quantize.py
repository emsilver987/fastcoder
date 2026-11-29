"""E2: store every nn.Linear weight as int8, one scale per output channel.

The forward pass multiplies the int8 values back by that scale and then does
the same matrix multiplication as fp32. Token embeddings stay fp32. 

The lm_head is a Linear, so on the quantized copy it stops sharing storage with the embedding.
"""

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
        # Largest magnitude in the row uses the full int8 range. 127, not 128,
        # so zero stays exact.
        scale = weight.abs().amax(dim=1).clamp(min=1e-8) / 127.0
        quantized = torch.round(weight / scale[:, None]).clamp(-127, 127).to(torch.int8)
        return cls(quantized, scale, linear.bias)

    def forward(self, x):
        restored = self.weight.float() * self.scale[:, None]
        return F.linear(x, restored, self.bias)


def quantize_model(model):
    """Return a copy whose nn.Linear modules are LinearInt8. The original should be unchanged."""
    quantized = copy.deepcopy(model)
    quantized.eval()
    for module in quantized.modules():
        for name, child in list(module.named_children()):
            if isinstance(child, nn.Linear):
                setattr(module, name, LinearInt8.from_linear(child))
    return quantized


def linear_weight_bytes(model):
    """Bytes held by linear weights. Scales are included for the int8 layers."""
    total = 0
    for module in model.modules():
        if isinstance(module, nn.Linear):
            total += module.weight.numel() * module.weight.element_size()
        elif isinstance(module, LinearInt8):
            total += module.weight.numel() * module.weight.element_size()
            total += module.scale.numel() * module.scale.element_size()
    return total
