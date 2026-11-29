"""Inference engine.

E0 recomputes the prefix on every token. 

E1 stores keys and values and runs
only the new token. 

Greedy E1 matches greedy E0. Past the context window, E0
crops to the last block_size tokens and reads them as positions 0..block-1,

That way the cache is rebuilt on that same crop. Keeping the old keys would change
the rotary positions and the text.

E3 asks the draft model for k guesses and checks them with one target forward.
Greedy E3 matches greedy E1. The draft changes how many target steps that takes,
not the tokens.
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


def _prefill(model, idx):
    block = model.config.block_size
    window = idx if idx.size(1) <= block else idx[:, -block:]
    logits, _, cache = model(window, kv_cache=[None] * model.config.n_layer)
    return logits[:, -1, :], cache, window.size(1)


def _forward_one(model, cache, token):
    logits, _, cache = model(token, kv_cache=cache)
    return logits[:, -1, :], cache


def _trim(cache, length):
    return [(k[:, :, :length, :], v[:, :, :length, :]) for k, v in cache]


@torch.no_grad()
def generate_e3(target, draft, idx, max_new_tokens, k=4, temperature=0.0):
    """E3: speculative decoding. The draft guesses k tokens; the target checks them once.

    Greedy (temperature == 0) only, batch size 1. Output matches greedy E1.
    Returns (tokens, stats). stats counts draft guesses that were kept.
    """
    if temperature > 0:
        raise ValueError("generate_e3 is the greedy checker; pass temperature <= 0")
    if k < 1:
        raise ValueError("k must be at least 1")
    if idx.size(0) != 1:
        raise ValueError("E3 generates one sequence at a time")
    if draft.config.vocab_size != target.config.vocab_size:
        raise ValueError("draft and target must share a vocabulary")
    if draft.config.block_size != target.config.block_size:
        raise ValueError("draft and target must share a context window")

    block = target.config.block_size
    t_cache = d_cache = None
    t_next = d_next = None
    cache_len = 0
    produced = 0
    proposed = 0
    accepted = 0

    while produced < max_new_tokens:
        if t_cache is None or idx.size(1) > block:
            t_next, t_cache, cache_len = _prefill(target, idx)
            d_next, d_cache, _ = _prefill(draft, idx)

        # One target forward checks k guesses
        if block - cache_len < k + 1:
            token = sample_token(t_next, temperature=0)
            idx = torch.cat((idx, token), dim=1)
            produced += 1
            if idx.size(1) > block:
                t_cache = d_cache = None
            else:
                t_next, t_cache = _forward_one(target, t_cache, token)
                d_next, d_cache = _forward_one(draft, d_cache, token)
                cache_len += 1
            continue

        draft_tokens = []
        draft_logits = d_next
        for _ in range(k):
            token = sample_token(draft_logits, temperature=0)
            draft_tokens.append(token)
            draft_logits, d_cache = _forward_one(draft, d_cache, token)

        checked, _, t_cache = target(torch.cat(draft_tokens, dim=1), kv_cache=t_cache)
        n_acc = 0
        correction = None
        for i, guessed in enumerate(draft_tokens):
            verify = t_next if i == 0 else checked[:, i - 1, :]
            choice = sample_token(verify, temperature=0)
            if torch.equal(choice, guessed):
                n_acc += 1
            else:
                correction = choice
                break
        bonus = correction if correction is not None else sample_token(checked[:, -1, :], temperature=0)
        burst = draft_tokens[:n_acc] + [bonus]

        take = min(len(burst), max_new_tokens - produced)
        take_draft = min(n_acc, take)
        accepted += take_draft
        proposed += take_draft
        if correction is not None and take > n_acc:
            proposed += 1
        for token in burst[:take]:
            idx = torch.cat((idx, token), dim=1)
        produced += take
        if take < len(burst) or produced >= max_new_tokens:
            break

        if correction is None:
            t_next, t_cache = _forward_one(target, t_cache, bonus)
            d_next, d_cache = _forward_one(draft, d_cache, bonus)
            cache_len += k + 1
        else:
            t_cache = _trim(t_cache, cache_len + n_acc)
            d_cache = _trim(d_cache, cache_len + n_acc)
            t_next, t_cache = _forward_one(target, t_cache, bonus)
            d_next, d_cache = _forward_one(draft, d_cache, bonus)
            cache_len += n_acc + 1

    return idx, {"proposed": proposed, "accepted": accepted}
