# MiniGPT

A minimal, readable, from-scratch GPT implementation in PyTorch featuring hand-written Multi-Head Causal Self-Attention, Rotary Position Embeddings (RoPE), and a UTF-8 Byte-level BPE tokenizer.

## Highlights

- **Modern GPT Architecture** ([`mini_gpt.py`](mini_gpt.py)):
  - Hand-written Multi-Head Causal Self-Attention using `einops`
  - Rotary Position Embeddings (RoPE) applied to Q/K
  - Pre-LN Transformer blocks (`LayerNorm` -> sublayer -> residual) with `GELU` and `Dropout`
  - Final `LayerNorm`, weight tying between input embeddings and output LM head, and GPT-2 residual projection scaling
- **Byte-level BPE Tokenizer** ([`data.py`](data.py)):
  - Pure-Python UTF-8 byte-level BPE (`train`, `encode`, `decode`, `save`, `load`) with `BOS`/`EOS` tokens and zero `<UNK>` out-of-vocabulary failures
- **Training Pipeline** ([`train.py`](train.py)):
  - Full-sequence next-token cross-entropy loss, gradient clipping, decoupled AdamW weight decay (no decay on 1D norm/bias parameters), linear warmup + cosine learning rate decay
  - Automatic device selection (`cuda` -> `mps` -> `cpu`) and best validation checkpoint saving
- **Autoregressive Generation** ([`generate.py`](generate.py)):
  - Sliding-window decoding supporting Greedy (`--temperature 0`), Temperature sampling, and Top-k filtering

## Project Structure

```text
.
├── mini_gpt.py       # GPTConfig, RoPE, CausalSelfAttention, TransformerBlock, MiniGPT
├── data.py           # Byte-level BPETokenizer and get_batch sampler
├── prepare_data.py   # Train BPE on a UTF-8 text file and save train/val token tensors
├── train.py          # Pretraining loop with validation, cosine LR, and checkpointing
├── generate.py       # Autoregressive text generation CLI
└── test_mini_gpt.py  # CPU unit tests for tokenizer, model, training helpers, and generation
```

## Quickstart

Requires Python 3.13+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

### 1. Prepare a dataset

Provide any UTF-8 plain text file (for example, Tiny Shakespeare or a text corpus of your choice):

```bash
uv run python prepare_data.py \
  --input path/to/corpus.txt \
  --out-dir dataset \
  --vocab-size 1024
```

This writes `merges.json`, `train.pt`, and `val.pt` into `dataset/` (BPE is fit strictly on the training split to prevent data leakage).

### 2. Pretrain MiniGPT

```bash
uv run python train.py \
  --data-dir dataset \
  --checkpoint-dir checkpoints \
  --d-model 128 \
  --n-heads 4 \
  --n-layers 4 \
  --block-size 128 \
  --batch-size 32 \
  --max-steps 1500
```

Training automatically selects `cuda`, `mps`, or `cpu`, logs `train`/`val` loss and learning rate periodically, and saves the lowest validation loss weights to `checkpoints/best.pt`.

### 3. Generate text

```bash
# Temperature + top-k sampling
uv run python generate.py --prompt "Once upon a time" --temperature 0.8 --top-k 40

# Greedy decoding
uv run python generate.py --prompt "Once upon a time" --temperature 0
```

### 4. Run tests

```bash
uv run python -m unittest -v
```

## License

[MIT](LICENSE)
