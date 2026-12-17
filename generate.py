import argparse

import torch
import torch.nn.functional as F
from torch import Tensor

from data import BPETokenizer
from mini_gpt import GPTConfig, MiniGPT, select_device


@torch.no_grad()
def generate(
    model: MiniGPT,
    idx: Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
) -> Tensor:
    if temperature < 0:
        raise ValueError("temperature must be >= 0")
    if top_k is not None and top_k <= 0:
        raise ValueError("top_k must be a positive integer or None")

    model.eval()
    block_size = model.config.block_size
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -block_size:]
        logits = model(idx_cond)
        next_logits = logits[:, -1, :]

        if temperature == 0:
            next_token = next_logits.argmax(dim=-1, keepdim=True)
        else:
            next_logits = next_logits / temperature
            if top_k is not None:
                k = min(top_k, next_logits.size(-1))
                threshold = torch.topk(next_logits, k).values[:, [-1]]
                next_logits = next_logits.masked_fill(
                    next_logits < threshold, float("-inf")
                )
            probs = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

        idx = torch.cat((idx, next_token), dim=1)
    return idx


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text with MiniGPT")
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--merges", default="dataset/merges.json")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--max-new-tokens", type=int, default=150)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument(
        "--top-k",
        type=int,
        default=40,
        help="Sample only from the top-k tokens (0 disables top-k filtering)",
    )
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)

    device = select_device()

    tokenizer = BPETokenizer()
    tokenizer.load(args.merges)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    config = GPTConfig(**ckpt["config"])
    model = MiniGPT(config).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    prompt_ids = tokenizer.encode(args.prompt) if args.prompt else [tokenizer.bos_id]
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    top_k = args.top_k if args.top_k > 0 else None
    out = generate(
        model,
        idx,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=top_k,
    )
    print(tokenizer.decode(out[0].tolist(), errors="replace"))


if __name__ == "__main__":
    main()
