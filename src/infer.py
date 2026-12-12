"""Inference / text-generation script.

Usage:
    python -m src.infer --model runs/mini/model.pt \
        --config runs/mini/config.json --tokenizer runs/mini/tokenizer.json \
        --prompt "Once upon a time" --max-new-tokens 80
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from src.config import ModelConfig
from src.model import LLM
from src.tokenizer import Tokenizer


def parse_args():
    p = argparse.ArgumentParser(description="Generate text with the sub-3B LLM.")
    p.add_argument("--model", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--prompt", default="Once upon a time")
    p.add_argument("--max-new-tokens", type=int, default=80)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--repetition-penalty", type=float, default=1.1)
    p.add_argument("--device", default="cpu")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = ModelConfig.from_json(args.config)
    tokenizer = Tokenizer.load(args.tokenizer)
    model = LLM.from_pretrained(args.model, cfg, map_location=args.device)
    model.to(args.device)

    print(f"Loaded model ({model.num_params():,} params) on {args.device}")
    print("-" * 60)
    out = model.generate(
        tokenizer,
        args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
    )
    print(out)
    print("-" * 60)


if __name__ == "__main__":
    main()
