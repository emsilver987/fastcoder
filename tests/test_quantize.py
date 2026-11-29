"""Int8 linears must be about 4x smaller and must still run a forward pass.

Tokens are allowed to change. That is the difference between E2 and E1.
"""

import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from generate import generate_e1, load_checkpoint
from model import GPT, GPTConfig
from quantize import LinearInt8, linear_weight_bytes, quantize_model

ROOT = Path(__file__).resolve().parents[1]


def test_one_row_is_within_half_a_bin():
    linear = nn.Linear(8, 4, bias=False)
    quantized = LinearInt8.from_linear(linear)
    restored = quantized.weight.float() * quantized.scale[:, None]
    error = (restored - linear.weight.detach()).abs()
    half_bin = quantized.scale[:, None] / 2
    assert quantized.weight.dtype == torch.int8
    assert torch.all(error <= half_bin + 1e-5)


def test_model_linears_shrink_and_still_run():
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=64, n_layer=2, n_embd=32, n_head=4, block_size=16)).eval()
    quantized = quantize_model(model)

    assert any(isinstance(module, nn.Linear) for module in model.modules())
    assert not any(isinstance(module, nn.Linear) for module in quantized.modules())
    assert any(isinstance(module, LinearInt8) for module in quantized.modules())
    assert linear_weight_bytes(quantized) * 3 < linear_weight_bytes(model)

    idx = torch.randint(0, 64, (2, 8))
    fp32_logits, _, _ = model(idx)
    int8_logits, _, _ = quantized(idx)
    assert torch.isfinite(int8_logits).all()
    assert int8_logits.shape == fp32_logits.shape
    assert not torch.equal(fp32_logits, int8_logits)

    out = generate_e1(quantized, idx[:1, :4], max_new_tokens=6, temperature=0)
    assert out.shape == (1, 10)


def test_trained_model_still_generates():
    path = ROOT / "checkpoints" / "main_best.pt"
    if not path.exists():
        raise AssertionError(f"missing {path}")
    model = load_checkpoint(path)
    quantized = quantize_model(model)
    assert linear_weight_bytes(quantized) * 3 < linear_weight_bytes(model)
    prompt = torch.randint(0, model.config.vocab_size, (1, 16))
    fp32 = generate_e1(model, prompt, max_new_tokens=8, temperature=0)
    int8 = generate_e1(quantized, prompt, max_new_tokens=8, temperature=0)
    assert fp32.shape == int8.shape == (1, 24)
    # The prompt is copied through unchanged. Only the 8 new tokens can drift.
    same = int((fp32[:, prompt.size(1):] == int8[:, prompt.size(1):]).sum())
    print(f"generated tokens still equal: {same}/8")


if __name__ == "__main__":
    test_one_row_is_within_half_a_bin()
    test_model_linears_shrink_and_still_run()
    test_trained_model_still_generates()
    print("quantize ok")
