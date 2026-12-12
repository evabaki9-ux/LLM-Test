"""Model configuration for the sub-3B LLM.

Design goals (quality at small size):
  * Rotary positional embeddings (RoPE) for length extrapolation.
  * Pre-norm RMSNorm (no bias) as used by LLaMA / Gemma.
  * SwiGLU feed-forward (gate/up/down) for stronger expressivity.
  * Grouped-Query Attention (GQA) to shrink the KV cache & params.
  * Tied input/output embeddings to save parameters.

The default `base_2_8b_config()` lands at ~2.86B parameters, comfortably
under the 3B budget while being in the same league as Gemma-2B / Qwen2.5-3B.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass


@dataclass
class ModelConfig:
    vocab_size: int = 32000
    hidden_size: int = 2560
    intermediate_size: int = 6912
    num_hidden_layers: int = 40
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 80
    max_position_embeddings: int = 4096
    norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    tie_word_embeddings: bool = True
    # embed_scale is None -> use sqrt(hidden_size) (LLaMA/Gemma style)
    embed_scale: float | None = None
    bos_token_id: int = 1
    eos_token_id: int = 2
    pad_token_id: int = 0

    def __post_init__(self) -> None:
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.embed_scale is None:
            self.embed_scale = math.sqrt(self.hidden_size)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        return cls(**d)

    def to_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_json(cls, path: str) -> "ModelConfig":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


def estimate_params(cfg: ModelConfig) -> int:
    """Closed-form parameter count (matches the implementation exactly)."""
    h = cfg.hidden_size
    L = cfg.num_hidden_layers
    V = cfg.vocab_size
    kv_dim = cfg.num_key_value_heads * cfg.head_dim

    # attention: Wq (h x h) + Wo (h x h) + Wk/Wv (h x kv_dim each)
    attn = 2 * h * h + 2 * h * kv_dim
    # SwiGLU MLP: gate + up + down  -> 3 * h * intermediate
    mlp = 3 * h * cfg.intermediate_size
    # 2 RMSNorm weights per layer (h each)
    per_layer = attn + mlp + 2 * h
    total = L * per_layer
    # embeddings (tied => counted once, otherwise in+out)
    total += V * h if cfg.tie_word_embeddings else 2 * V * h
    # final norm
    total += h
    return total


# ---------------------------------------------------------------------------
# Presets
# ---------------------------------------------------------------------------

def mini_config(vocab_size: int = 1024) -> ModelConfig:
    """A tiny model for CPU smoke-tests / demos. Trains in seconds."""
    return ModelConfig(
        vocab_size=vocab_size,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=512,
        norm_eps=1e-5,
        rope_theta=10000.0,
        tie_word_embeddings=True,
    )


def base_2_8b_config() -> ModelConfig:
    """The flagship sub-3B model (~2.86B parameters)."""
    return ModelConfig(
        vocab_size=32000,
        hidden_size=2560,
        intermediate_size=6912,
        num_hidden_layers=40,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=80,
        max_position_embeddings=4096,
        norm_eps=1e-5,
        rope_theta=10000.0,
        tie_word_embeddings=True,
    )


def check_budget(cfg: ModelConfig, budget: int = 3_000_000_000) -> int:
    n = estimate_params(cfg)
    assert n <= budget, f"Model has {n:,} params, over the {budget:,} budget."
    return n


if __name__ == "__main__":
    for name, fn in [("mini", mini_config), ("base_2.8b", base_2_8b_config)]:
        c = fn()
        n = check_budget(c)
        print(f"{name:12s}: {n:>15,} params  ({n/1e9:.3f} B)")
