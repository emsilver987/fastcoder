"""Inference engine.

E0 recomputes the prefix on every token. 

E1 stores keys and values and runs
only the new token. 

Greedy E1 matches greedy E0. Past the context window, E0
crops to the last block_size tokens and reads them as positions 0..block-1,

That way the cache is rebuilt on that same crop. Keeping the old keys would change
the rotary positions and the text.
"""

import torch
import torch.nn.functional as F

from model import GPT, GPTConfig


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = GPT(GPTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()
    return model


def sample_token(logits, temperature=1.0, top_k=None):
    """logits is (B, vocab). Returns the next token id, shape (B, 1)."""
    if temperature <= 0:
        return logits.argmax(dim=-1, keepdim=True)
    logits = logits / temperature
    if top_k is not None:
        k = min(top_k, logits.size(-1))
        cutoff = torch.topk(logits, k).values[:, [-1]]
        logits = logits.masked_fill(logits < cutoff, float("-inf"))
    return torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)


@torch.no_grad()
def generate_e0(model, idx, max_new_tokens, temperature=1.0, top_k=None):
    """E0: naive decoding. Recomputes the whole prefix every step."""
    return model.generate(idx, max_new_tokens, temperature=temperature, top_k=top_k)


@torch.no_grad()
def generate_e1(model, idx, max_new_tokens, temperature=1.0, top_k=None):
    """E1: KV cache. One prefill of the prompt, then one new token per step."""
    block = model.config.block_size
    n_layer = model.config.n_layer
    cache = None
    for _ in range(max_new_tokens):
        if cache is None or idx.size(1) > block:
            window = idx if idx.size(1) <= block else idx[:, -block:]
            logits, _, cache = model(window, kv_cache=[None] * n_layer)
        else:
            logits, _, cache = model(idx[:, -1:], kv_cache=cache)
        idx = torch.cat((idx, sample_token(logits[:, -1, :], temperature, top_k)), dim=1)
    return idx
