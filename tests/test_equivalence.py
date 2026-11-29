"""Greedy E1 must match greedy E0 on the same prompt.

E3 will be checked here the same way, against E1, once it exists.
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from generate import generate_e0, generate_e1, load_checkpoint
from model import GPT, GPTConfig

ROOT = Path(__file__).resolve().parents[1]


def _tiny():
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=64, n_layer=2, n_embd=32, n_head=4, block_size=16))
    model.eval()
    return model


def _assert_same(model, prompt, max_new_tokens):
    naive = generate_e0(model, prompt, max_new_tokens, temperature=0)
    cached = generate_e1(model, prompt, max_new_tokens, temperature=0)
    assert torch.equal(naive, cached), (naive.tolist(), cached.tolist())


def test_e1_matches_e0_inside_window():
    model = _tiny()
    prompt = torch.randint(0, model.config.vocab_size, (3, 4))
    _assert_same(model, prompt, max_new_tokens=6)


def test_e1_matches_e0_past_window():
    # 4 prompt tokens + 20 new ones runs well past block_size 16, so the cache
    # has to be dropped and rebuilt on the same crop E0 uses.
    model = _tiny()
    prompt = torch.randint(0, model.config.vocab_size, (2, 4))
    _assert_same(model, prompt, max_new_tokens=20)


def test_e1_matches_e0_long_prompt():
    model = _tiny()
    prompt = torch.randint(0, model.config.vocab_size, (1, 24))
    _assert_same(model, prompt, max_new_tokens=8)


def test_e1_logits_match_full_forward():
    model = _tiny()
    idx = torch.randint(0, model.config.vocab_size, (2, 5))
    full, _, _ = model(idx)
    cached, _, cache = model(idx, kv_cache=[None] * model.config.n_layer)
    torch.testing.assert_close(full, cached, atol=1e-5, rtol=1e-5)
    nxt = full[:, -1, :].argmax(dim=-1, keepdim=True)
    full_next, _, _ = model(torch.cat((idx, nxt), dim=1))
    step, _, _ = model(nxt, kv_cache=cache)
    torch.testing.assert_close(full_next[:, -1, :], step[:, -1, :], atol=1e-5, rtol=1e-5)


def test_e1_matches_e0_on_trained_model():
    path = ROOT / "checkpoints" / "main_best.pt"
    if not path.exists():
        return
    model = load_checkpoint(path)
    prompt = torch.randint(0, model.config.vocab_size, (1, 32))
    _assert_same(model, prompt, max_new_tokens=8)


if __name__ == "__main__":
    test_e1_matches_e0_inside_window()
    test_e1_matches_e0_past_window()
    test_e1_matches_e0_long_prompt()
    test_e1_logits_match_full_forward()
    test_e1_matches_e0_on_trained_model()
    print("e1 matches e0")
