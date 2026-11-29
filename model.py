"""Decoder-only Transformer for Python code completion.

pre-norm blocks, causal self-attention, rotary position embeddings, a 4x GELU MLP, and tied
input/output embeddings. GPTConfig.main is the ~5M target model.

GPTConfig.draft is the 1-layer model used later for speculative decoding;
it shares the tokenizer, not the weights.

forward() optionally keeps a KV cache. generate() does not use it: that
naive loop is the baseline a cached decoder has to match token for token.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 8192 # could change?
    n_layer: int = 4
    n_embd: int = 256
    n_head: int = 4
    block_size: int = 256
    dropout: float = 0.0 # should add in eventually    

    @classmethod
    def main(cls, vocab_size: int) -> "GPTConfig":
        """4 layers, width 256, 4 heads, context 256."""
        return cls(vocab_size=vocab_size)

    # 1 layer one
    @classmethod
    def draft(cls, vocab_size: int) -> "GPTConfig":
        """1 layer, width 128. Same vocabulary as the main model."""
        return cls(vocab_size=vocab_size, n_layer=1, n_embd=128, n_head=4)


def rotate_half(x):
    # Frequency table is duplicated across the two halves, so the rotation
    # pairs them: (x1, x2) -> (-x2, x1).
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x, cos, sin):
    # x is (B, n_head, T, head_dim). cos/sin are (T, head_dim).
    cos = cos[None, None, :, :].to(dtype=x.dtype)
    sin = sin[None, None, :, :].to(dtype=x.dtype)
    return x * cos + rotate_half(x) * sin


def _past_length(kv_cache):
    """Tokens already stored in the cache. None means this forward is not cached."""
    if kv_cache is None:
        return 0
    lengths = [0 if layer is None else layer[0].size(2) for layer in kv_cache]
    if any(n != lengths[0] for n in lengths):
        raise ValueError("KV cache layers have different sequence lengths")
    filled = [layer is not None for layer in kv_cache]
    if any(filled) and not all(filled):
        raise ValueError("KV cache must be all empty or all filled")
    return lengths[0]


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim, max_seq_len, base=10000.0):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE needs an even head dimension, got {head_dim}")
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        # Duplicate so each half of the head shares one frequency.
        freqs = torch.outer(positions, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos", emb.cos(), persistent=False)
        self.register_buffer("sin", emb.sin(), persistent=False)

    def forward(self, seq_len, start=0):
        end = start + seq_len
        return self.cos[start:end], self.sin[start:end]


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config.n_embd % config.n_head != 0:
            raise ValueError(f"n_embd ({config.n_embd}) must divide n_head ({config.n_head})")
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.proj = nn.Linear(config.n_embd, config.n_embd)
        self.attn_drop = nn.Dropout(config.dropout)
        self.resid_drop = nn.Dropout(config.dropout)

    def forward(self, x, cos, sin, kv_cache=None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=-1)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        # Rotate only the new tokens. Cached keys were rotated when they were stored.
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        if kv_cache is not None:
            past_k, past_v = kv_cache
            k = torch.cat((past_k, k), dim=2)
            v = torch.cat((past_v, v), dim=2)

        T_kv = k.size(2)
        att = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        q_pos = torch.arange(T, device=x.device) + (T_kv - T)
        k_pos = torch.arange(T_kv, device=x.device)
        causal = k_pos.view(1, T_kv) <= q_pos.view(T, 1)
        att = att.masked_fill(~causal.view(1, 1, T, T_kv), float("-inf"))
        att = self.attn_drop(F.softmax(att, dim=-1))
        y = att @ v # multiply attention weights by values
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y)), (k, v)


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden = 4 * config.n_embd
        self.fc = nn.Linear(config.n_embd, hidden)
        self.proj = nn.Linear(hidden, config.n_embd)
        self.drop = nn.Dropout(config.dropout)

    def forward(self, x):
        return self.drop(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x, cos, sin, kv_cache=None):
        a, cache = self.attn(self.ln1(x), cos, sin, kv_cache)
        # Out-of-place. x += mlp(ln(x)) overwrites x while backward still needs it.
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x, cache


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        head_dim = config.n_embd // config.n_head
        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)
        self.rope = RotaryEmbedding(head_dim, config.block_size)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.n_layer))
        self.ln_f = nn.LayerNorm(config.n_embd)
        # Tied with the token embedding: one matrix both reads tokens and scores them.
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self.apply(self._init_weights)
        # Residual paths get a smaller init as depth grows, so the residual
        # stream at init has variance that does not scale with n_layer.
        residual_std = 0.02 / math.sqrt(2 * config.n_layer)
        for name, param in self.named_parameters():
            if name.endswith("proj.weight"):
                nn.init.normal_(param, mean=0.0, std=residual_std)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None, kv_cache=None):
        """Next-token logits for idx, shape (B, T).
        Returns (logits, loss or None, new_kv_cache or None).
        """
        _B, T = idx.shape
        past = _past_length(kv_cache)
        if kv_cache is not None and len(kv_cache) != self.config.n_layer:
            raise ValueError(f"kv_cache needs {self.config.n_layer} layers, got {len(kv_cache)}")
        if past + T > self.config.block_size:
            raise ValueError(
                f"context length {past + T} exceeds block_size {self.config.block_size}"
            )

        x = self.drop(self.tok_emb(idx))
        cos, sin = self.rope(T, start=past)
        incoming = kv_cache if kv_cache is not None else [None] * self.config.n_layer
        outgoing = []
        for block, layer_cache in zip(self.blocks, incoming):
            x, layer_cache = block(x, cos, sin, layer_cache)
            outgoing.append(layer_cache)
        logits = self.lm_head(self.ln_f(x))

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        new_cache = outgoing if kv_cache is not None else None
        return logits, loss, new_cache

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """Sample tokens, recomputing the whole prefix each step.

        temperature <= 0 is greedy. This intentionally ignores the KV cache
        so it stays a reference for the cached decoder.
        """
        for _ in range(max_new_tokens):
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size :]
            logits, _, _ = self(idx_cond)
            logits = logits[:, -1, :]
            if temperature <= 0:
                next_id = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None:
                    k = min(top_k, logits.size(-1))
                    cutoff = torch.topk(logits, k).values[:, [-1]]
                    logits = logits.masked_fill(logits < cutoff, float("-inf"))
                next_id = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)
        return idx
