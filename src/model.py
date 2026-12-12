"""A compact, modern decoder-only Transformer LLM (< 3B parameters).

Architecture (quality-focused, small-footprint):
  * Pre-norm RMSNorm
  * Rotary positional embeddings (RoPE)
  * Grouped-Query Attention (GQA)
  * SwiGLU MLP
  * Tied input/output embeddings

The implementation is dependency-light (PyTorch only) and supports both
standard training forward passes and autoregressive generation with a KV
cache.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig, estimate_params


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        var = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(var + self.eps)
        return (self.weight * x.to(dtype)).to(dtype)


# ---------------------------------------------------------------------------
# Rotary positional embeddings (RoPE)
# ---------------------------------------------------------------------------

class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, seq_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        t = torch.arange(seq_len, device=device).float()
        freqs = torch.outer(t, self.inv_freq)            # [seq, head_dim/2]
        emb = torch.cat([freqs, freqs], dim=-1)          # [seq, head_dim]
        return emb.cos(), emb.sin()


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary(q: torch.Tensor, k: torch.Tensor,
                 cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    # q,k: [b, h, s, d]; cos,sin: [s, d]
    cos = cos.unsqueeze(0).unsqueeze(0)  # [1,1,s,d]
    sin = sin.unsqueeze(0).unsqueeze(0)
    q = q * cos + _rotate_half(q) * sin
    k = k * cos + _rotate_half(k) * sin
    return q, k


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    b, kv, s, d = x.shape
    x = x[:, :, None, :, :].expand(b, kv, n_rep, s, d).reshape(b, kv * n_rep, s, d)
    return x


# ---------------------------------------------------------------------------
# Attention (GQA) with optional KV cache
# ---------------------------------------------------------------------------

class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        h = cfg.hidden_size
        self.n_heads = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.n_rep = self.n_heads // self.n_kv
        self.q_proj = nn.Linear(h, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(h, self.n_kv * self.head_dim, bias=False)
        self.v_proj = nn.Linear(h, self.n_kv * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, h, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        b, s, _ = x.shape
        q = self.q_proj(x).view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, s, self.n_kv, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, s, self.n_kv, self.head_dim).transpose(1, 2)
        q, k = apply_rotary(q, k, cos, sin)

        if past_kv is not None:
            pk, pv = past_kv
            k = torch.cat([pk, k], dim=2)
            v = torch.cat([pv, v], dim=2)

        k_rep = repeat_kv(k, self.n_rep)
        v_rep = repeat_kv(v, self.n_rep)

        out = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=True)
        out = out.transpose(1, 2).reshape(b, s, self.n_heads * self.head_dim)
        out = self.o_proj(out)

        present = (k, v) if use_cache else None
        return out, present


# ---------------------------------------------------------------------------
# SwiGLU feed-forward
# ---------------------------------------------------------------------------

class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        h, f = cfg.hidden_size, cfg.intermediate_size
        self.gate = nn.Linear(h, f, bias=False)
        self.up = nn.Linear(h, f, bias=False)
        self.down = nn.Linear(f, h, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


# ---------------------------------------------------------------------------
# Transformer block
# ---------------------------------------------------------------------------

class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.norm_eps)
        self.self_attn = Attention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.norm_eps)
        self.mlp = MLP(cfg)

    def forward(self, x, cos, sin, past_kv=None, use_cache=False):
        res = x
        h = self.input_layernorm(x)
        attn, present = self.self_attn(h, cos, sin, past_kv, use_cache)
        x = res + attn
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x, present


# ---------------------------------------------------------------------------
# Top-level model
# ---------------------------------------------------------------------------

class LLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([Block(cfg) for _ in range(cfg.num_hidden_layers)])
        self.norm = RMSNorm(cfg.hidden_size, cfg.norm_eps)
        self.rotary = RotaryEmbedding(cfg.head_dim, cfg.max_position_embeddings, cfg.rope_theta)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight
        self._device = torch.device("cpu")

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    # -- forward ----------------------------------------------------------

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[List[Tuple[torch.Tensor, torch.Tensor]]]]:
        b, s = input_ids.shape
        offset = 0
        if past_key_values is not None:
            offset = past_key_values[0][0].shape[2]
        # compute RoPE for the full span so the [offset:offset+s] slice is valid
        full_len = offset + s
        cos, sin = self.rotary(full_len, input_ids.device)
        cos, sin = cos[offset:offset + s], sin[offset:offset + s]

        x = self.embed_tokens(input_ids) * self.cfg.embed_scale
        presents: Optional[list] = [] if use_cache else None
        for i, layer in enumerate(self.layers):
            past = past_key_values[i] if past_key_values is not None else None
            x, present = layer(x, cos, sin, past, use_cache)
            if use_cache:
                presents.append(present)

        x = self.norm(x)
        if use_cache:
            logits = self.lm_head(x[:, -1:, :])
        else:
            logits = self.lm_head(x)
        return logits, presents

    # -- generation -------------------------------------------------------

    @torch.no_grad()
    def generate(
        self,
        tokenizer,
        prompt: str,
        max_new_tokens: int = 64,
        temperature: float = 0.8,
        top_p: float = 0.95,
        repetition_penalty: float = 1.1,
    ) -> str:
        self.eval()
        ids = tokenizer.encode(prompt)
        input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
        generated = list(ids)
        past = None
        for _ in range(max_new_tokens):
            logits, past = self.forward(input_ids, past, use_cache=True)
            next_logits = logits[0, -1]

            # repetition penalty
            if repetition_penalty != 1.0:
                for tok in set(generated):
                    next_logits[tok] /= repetition_penalty

            if temperature <= 0:
                next_id = int(next_logits.argmax())
            else:
                next_logits = next_logits / max(temperature, 1e-5)
                next_id = _sample(next_logits, top_p)

            generated.append(next_id)
            if next_id == self.cfg.eos_token_id:
                break
            input_ids = torch.tensor([[next_id]], dtype=torch.long, device=self.device)

        return tokenizer.decode(generated)

    # -- (de)serialization ------------------------------------------------

    def save_pretrained(self, path: str, cfg_path: str) -> None:
        import os
        os.makedirs(path, exist_ok=True)
        torch.save(self.state_dict(), os.path.join(path, "model.pt"))
        self.cfg.to_json(cfg_path)

    @classmethod
    def from_pretrained(cls, path: str, cfg: ModelConfig, map_location="cpu") -> "LLM":
        model = cls(cfg)
        sd = torch.load(path, map_location=map_location)
        model.load_state_dict(sd)
        return model


def _sample(logits: torch.Tensor, top_p: float) -> int:
    """Top-p (nucleus) sampling."""
    sorted_logits, sorted_idx = torch.sort(logits, descending=True)
    probs = F.softmax(sorted_logits, dim=-1)
    cumulative = torch.cumsum(probs, dim=-1)
    # keep tokens whose cumulative prob is below top_p
    keep = cumulative < top_p
    keep = torch.cat([keep.new_ones(1), keep[:-1]])  # always keep the top token
    sorted_logits[~keep] = -float("inf")
    probs = F.softmax(sorted_logits, dim=-1)
    idx = int(torch.multinomial(probs, 1))
    return int(sorted_idx[idx])


def build_model(cfg: ModelConfig) -> LLM:
    n = estimate_params(cfg)
    assert n <= 3_000_000_000, f"{n:,} params exceeds the 3B budget."
    return LLM(cfg)
