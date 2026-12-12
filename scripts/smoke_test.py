"""Smoke test: verifies the model builds, the param budget is honored,
a forward pass runs, and generation produces output.

Run:  python -m scripts.smoke_test
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from src.config import ModelConfig, estimate_params
from src.model import LLM


def main():
    # 1) param-budget assertions for both presets
    for name, fn in [("mini", lambda: ModelConfig(
        vocab_size=1024, hidden_size=128, intermediate_size=256,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        head_dim=32, tie_word_embeddings=True)),
        ("base_2.8b", lambda: ModelConfig())]:
        cfg = fn()
        n = estimate_params(cfg)
        assert n <= 3_000_000_000, f"{name} over budget: {n}"
        print(f"[{name}] budget OK: {n:,} params ({n/1e9:.3f} B)")

    # 2) build + forward + generate with the mini config
    cfg = ModelConfig(
        vocab_size=512, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, max_position_embeddings=256, tie_word_embeddings=True,
    )
    model = LLM(cfg)
    model.eval()
    print(f"built model: {model.num_params():,} params")

    ids = torch.randint(0, cfg.vocab_size, (2, 32))
    logits, _ = model(ids)
    assert logits.shape == (2, 32, cfg.vocab_size), logits.shape
    print(f"forward OK: logits {tuple(logits.shape)}")

    # fake tokenizer just for generate shape
    class FakeTok:
        def encode(self, s): return [10, 20, 30]
        def decode(self, ids): return " ".join(map(str, ids))
    out = model.generate(FakeTok(), "hi", max_new_tokens=10, temperature=0.0)
    print("generate OK:", out)

    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
