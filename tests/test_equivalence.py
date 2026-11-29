"""Greedy E1 must match greedy E0 on the same prompt.

Greedy E3 must match greedy E1, and therefore E0. A copied draft must accept
every guess; a different draft may accept fewer, but the tokens stay the same.
"""

import copy
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from generate import generate_e0, generate_e1, generate_e3, load_checkpoint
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


def _pair(block_size, seed=0):
    torch.manual_seed(seed)
    target = GPT(GPTConfig(vocab_size=64, n_layer=2, n_embd=32, n_head=4, block_size=block_size)).eval()
    torch.manual_seed(seed + 1)
    draft = GPT(GPTConfig(vocab_size=64, n_layer=1, n_embd=16, n_head=4, block_size=block_size)).eval()
    return target, draft


def _assert_e3(target, draft, prompt, max_new_tokens, k):
    ref = generate_e1(target, prompt, max_new_tokens, temperature=0)
    naive = generate_e0(target, prompt, max_new_tokens, temperature=0)
    out, stats = generate_e3(target, draft, prompt, max_new_tokens, k=k)
    assert out.shape == ref.shape
    assert torch.equal(out, ref), (k, out.tolist(), ref.tolist())
    assert torch.equal(out, naive)
    assert 0 <= stats["accepted"] <= stats["proposed"]
    return stats


def test_e3_matches_e1_for_several_k():
    target, draft = _pair(block_size=32)
    prompt = torch.randint(0, target.config.vocab_size, (1, 4))
    for k in (1, 3, 5):
        stats = _assert_e3(target, draft, prompt, max_new_tokens=12, k=k)
        assert stats["proposed"] > 0, k


def test_e3_identical_draft_accepts_every_guess():
    torch.manual_seed(0)
    target = GPT(GPTConfig(vocab_size=64, n_layer=2, n_embd=32, n_head=4, block_size=32)).eval()
    draft = copy.deepcopy(target)
    prompt = torch.randint(0, target.config.vocab_size, (1, 4))
    stats = _assert_e3(target, draft, prompt, max_new_tokens=10, k=4)
    assert stats["proposed"] > 0
    assert stats["accepted"] == stats["proposed"]


def test_e3_matches_e1_past_window():
    target, draft = _pair(block_size=16)
    prompt = torch.randint(0, target.config.vocab_size, (1, 4))
    _assert_e3(target, draft, prompt, max_new_tokens=24, k=4)


def test_e3_matches_e1_long_prompt():
    target, draft = _pair(block_size=16)
    prompt = torch.randint(0, target.config.vocab_size, (1, 24))
    _assert_e3(target, draft, prompt, max_new_tokens=8, k=2)


def test_e3_matches_e1_on_trained_model():
    main_path = ROOT / "checkpoints" / "main_best.pt"
    draft_path = ROOT / "checkpoints" / "draft_best.pt"
    if not main_path.exists() or not draft_path.exists():
        raise AssertionError("trained checkpoints are missing")
    target = load_checkpoint(main_path)
    draft = load_checkpoint(draft_path)
    prompt = torch.randint(0, target.config.vocab_size, (1, 32))
    stats = _assert_e3(target, draft, prompt, max_new_tokens=8, k=4)
    print(f"trained draft guesses kept: {stats['accepted']}/{stats['proposed']}")


if __name__ == "__main__":
    test_e1_matches_e0_inside_window()
    test_e1_matches_e0_past_window()
    test_e1_matches_e0_long_prompt()
    test_e1_logits_match_full_forward()
    test_e1_matches_e0_on_trained_model()
    test_e3_matches_e1_for_several_k()
    test_e3_identical_draft_accepts_every_guess()
    test_e3_matches_e1_past_window()
    test_e3_matches_e1_long_prompt()
    test_e3_matches_e1_on_trained_model()
    print("e1 matches e0; e3 matches e1")
