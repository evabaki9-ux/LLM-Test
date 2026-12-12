"""Training script for the sub-3B LLM.

Usage (tiny CPU demo):
    python -m src.train --config configs/mini.json --data data/demo.txt \
        --out runs/mini --epochs 12 --batch-size 4 --seq-len 128

To train the real ~2.8B model, use configs/base_2.8b.json with a large
corpus (e.g. FineWeb / The Pile) and a GPU. The code is identical.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.config import ModelConfig, estimate_params
from src.data import build_dataset, load_texts, tokenize_corpus
from src.model import LLM, build_model
from src.tokenizer import Tokenizer

SPECIALS = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3}


def parse_args():
    p = argparse.ArgumentParser(description="Train the sub-3B LLM.")
    p.add_argument("--config", required=True, help="path to model config json")
    p.add_argument("--data", required=True, help="path to corpus .txt")
    p.add_argument("--out", default="runs/mini", help="output directory")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--warmup-steps", type=int, default=50)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--stride", type=int, default=None,
                   help="token stride for chunking (default: seq-len, i.e. non-overlapping)")
    p.add_argument("--tokenizer", default=None, help="existing tokenizer.json (else train one)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--save-every", type=int, default=1, help="save every N epochs")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    cfg = ModelConfig.from_json(args.config)

    # --- tokenizer ---
    tok_path = args.tokenizer or os.path.join(args.out, "tokenizer.json")
    if args.tokenizer and os.path.exists(args.tokenizer):
        tokenizer = Tokenizer.load(args.tokenizer)
        print(f"Loaded tokenizer ({tokenizer.vocab_size} tokens) from {args.tokenizer}")
    else:
        tokenizer = Tokenizer(vocab_size=cfg.vocab_size, special_tokens=SPECIALS)
        texts = load_texts(args.data)
        tokenizer.train(texts, verbose=True)
        tokenizer.save(tok_path)
        cfg.vocab_size = tokenizer.vocab_size
        print(f"Saved tokenizer -> {tok_path}")

    # --- dataset ---
    texts = load_texts(args.data)
    tokens = tokenize_corpus(texts, tokenizer)
    stride = args.stride if args.stride else args.seq_len
    pairs = build_dataset(tokens, args.seq_len, stride=stride)
    if not pairs:
        raise RuntimeError("Corpus too small for the chosen seq_len.")
    print(f"Corpus: {len(tokens):,} tokens -> {len(pairs):,} training samples")

    # --- model ---
    cfg.vocab_size = tokenizer.vocab_size
    cfg.to_json(os.path.join(args.out, "config.json"))
    model = build_model(cfg).to(args.device)
    n_params = model.num_params()
    print(f"Model parameters: {n_params:,} ({n_params/1e9:.3f} B)")

    # --- optimizer + scheduler ---
    opt = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    total_steps = args.epochs * math.ceil(len(pairs) / args.batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(total_steps - args.warmup_steps, 1)
    )

    # --- training loop ---
    step = 0
    for epoch in range(1, args.epochs + 1):
        # simple shuffled batches
        order = torch.randperm(len(pairs)).tolist()
        model.train()
        running = 0.0
        n_batches = 0
        t0 = time.time()
        for i in range(0, len(order), args.batch_size):
            idx = order[i : i + args.batch_size]
            x = torch.stack([pairs[j][0] for j in idx]).to(args.device)
            y = torch.stack([pairs[j][1] for j in idx]).to(args.device)

            logits, _ = model(x)
            loss = F.cross_entropy(logits.view(-1, cfg.vocab_size), y.view(-1))

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            # linear warmup
            if step < args.warmup_steps:
                for g in opt.param_groups:
                    g["lr"] = args.lr * (step + 1) / args.warmup_steps
            opt.step()
            if step >= args.warmup_steps:
                sched.step()

            running += loss.item()
            n_batches += 1
            step += 1

        avg = running / max(n_batches, 1)
        dt = time.time() - t0
        print(f"epoch {epoch:>3}/{args.epochs}  loss {avg:.4f}  ({dt:.1f}s)")

        if epoch % args.save_every == 0 or epoch == args.epochs:
            ckpt = os.path.join(args.out, f"model_epoch{epoch}.pt")
            torch.save(model.state_dict(), ckpt)
            print(f"  saved checkpoint -> {ckpt}")

    # final save in canonical name
    torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))
    cfg.to_json(os.path.join(args.out, "config.json"))
    tokenizer.save(os.path.join(args.out, "tokenizer.json"))
    print("Done.")


if __name__ == "__main__":
    main()
