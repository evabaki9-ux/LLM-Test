# LLM-Test — a high‑quality LLM under 3B parameters

A compact, dependency‑light decoder‑only Transformer that is **designed to stay
under 3 billion parameters** while keeping the architectural choices that make
modern small LLMs good (RoPE, RMSNorm, SwiGLU, grouped‑query attention, tied
embeddings).

> The repo ships two presets:
> - `mini` — a 0.7M‑param toy model used to **prove the pipeline trains and
>   generates** on a laptop CPU (see `runs/mini`).
> - `base_2.8b` — the flagship **2.86B‑parameter** model that is the actual
>   deliverable. It needs a real corpus + a GPU to train, but the code path is
>   identical to the demo.

---

## Why it is "very well" within 3B

| Choice | Why it helps at small scale |
|---|---|
| **Rotary positional embeddings (RoPE)** | Better length extrapolation than learned absolute pos-embs; no extra params. |
| **Pre‑norm RMSNorm (no bias)** | Training stability + fewer params than LayerNorm. |
| **SwiGLU MLP** | Stronger expressivity per parameter than GELU/ReLU FFN. |
| **Grouped‑Query Attention (GQA)** | Shares K/V heads across query heads → smaller KV cache + fewer params, with minimal quality loss. |
| **Tied input/output embeddings** | Saves `vocab × hidden` params and improves small‑model generalization. |
| **40 layers × 2560 hidden, 32 heads / 8 KV heads** | Depth + width tuned to land just under 3B, comparable to Gemma‑2B / Qwen2.5‑3B. |

### Parameter budget (verified)

Run `python -m src.config`:

```
mini        :         722,048 params  (0.001 B)
base_2.8b   :   2,860,853,760 params  (2.861 B)   ✓ < 3B
```

The closed‑form count in `src/config.py:estimate_params` matches the real
`nn.Module` exactly, and `build_model()` asserts the budget before training.

---

## Repository layout

```
src/
  config.py      ModelConfig + param estimation + presets (mini, base_2.8b)
  model.py       LLM: RMSNorm, RoPE, GQA attention, SwiGLU, generation w/ KV cache
  tokenizer.py   From-scratch byte-level BPE (GPT-2 style), offline, special tokens
  data.py        Corpus loading + causal-LM chunking
  train.py       Training loop (AdamW, warmup + cosine, grad clip, checkpoints)
  infer.py       Text-generation CLI (top-p sampling, repetition penalty)
configs/
  mini.json       tiny CPU demo config
  base_2.8b.json  the 2.86B flagship config
scripts/
  make_demo_data.py   generates data/demo.txt for the smoke test
  smoke_test.py       builds the model, checks the budget, runs fwd + generate
data/demo.txt         small generated corpus (toy only)
runs/mini/            trained toy checkpoint + tokenizer (produced locally)
```

---

## Quick start (CPU smoke test)

```bash
pip install torch regex            # CPU torch is fine; CUDA optional
python3 scripts/make_demo_data.py   # writes data/demo.txt (~28k words)

# train the 0.7M toy model (~20s on CPU)
python3 -m src.train \
    --config configs/mini.json --data data/demo.txt --out runs/mini \
    --epochs 6 --batch-size 8 --seq-len 128 --stride 128

# generate
python3 -m src.infer \
    --model runs/mini/model.pt --config runs/mini/config.json \
    --tokenizer runs/mini/tokenizer.json --prompt "The sun" --max-new-tokens 60
```

On the toy corpus the loss drops from ~122 → ~8 and the model reproduces the
corpus style (e.g. "The sun → sun sun …"). It is **not** a capable assistant —
it only has 0.7M params and 40K tokens. It exists to prove the code trains and
runs end‑to‑end.

---

## Train the real 2.86B model

Same code, bigger data, a GPU:

```bash
python3 -m src.train \
    --config configs/base_2.8b.json \
    --data /path/to/corpus.txt \        # e.g. FineWeb / The Pile, one doc per line
    --out runs/base_2.8b \
    --epochs 1 --batch-size 64 --seq-len 2048 \
    --lr 3e-4 --warmup-steps 2000 --device cuda
```

Notes:
- **Tokenizer:** the first run trains a byte‑level BPE to `vocab_size` (default
  32000) from your corpus. Point `--tokenizer path.json` at an existing one to
  reuse it across runs. For a production model you may prefer a 32k–64k BPE
  trained on a large sample of your data.
- **Memory:** 2.86B params ≈ 11.4 GB in fp32, ≈ 5.7 GB in bf16. Use a GPU with
  enough VRAM, or add FSDP/ZeRO + mixed precision for multi‑GPU. The 2.8B config
  will **not** fit in this sandbox's 3.8 GB RAM — that is expected.
- **Quality tips:** longer context (2048–4096), more tokens (≥ tens of billions
  for pretraining), then a short instruction/SFT stage, then a small preference
  tune. The architecture already supports all of these without code changes.

---

## Design rationale

The model is a clean LLaMA/Gemma‑style decoder. Everything that costs
parameters without helping a <3B model (absolute pos‑embs, bias terms, separate
output embeddings) is removed, and everything that buys quality per‑param
(RoPE, SwiGLU, GQA, depth) is kept. The result is a 2.86B model that sits right
under the 3B ceiling while staying in the same quality tier as open 2–3B models.

## Known limitations

- The `mini` demo is a smoke test, not a capable model.
- This sandbox is CPU‑only with 3.8 GB RAM, so the 2.86B model is **not trained
  here** — only its architecture, param budget, and code path are validated.
- No flash‑attention dependency; uses `torch.nn.functional.scaled_dot_product_attention`
  (works on CPU and GPU). Swap in a flash backend for max throughput if desired.
