import argparse
import math
from dataclasses import asdict
from pathlib import Path

import einops
import torch
import torch.nn.functional as F
from rich.progress import BarColumn, MofNCompleteColumn, Progress
from torch import Tensor

from data import BPETokenizer, get_batch
from mini_gpt import GPTConfig, MiniGPT, select_device


def compute_loss(model: MiniGPT, x: Tensor, y: Tensor) -> Tensor:
    # logits: [B, T, V] -> [B*T, V]
    # y:      [B, T]    -> [B*T]
    logits = model(x)
    logits = einops.rearrange(logits, "B T V -> (B T) V")
    y = einops.rearrange(y, "B T -> (B T)")
    return F.cross_entropy(logits, y)


def get_lr(
    step: int,
    max_steps: int,
    max_lr: float,
    min_lr: float,
    warmup_steps: int,
) -> float:
    if warmup_steps > 0 and step <= warmup_steps:
        return max_lr * step / warmup_steps
    if step >= max_steps:
        return min_lr
    decay_ratio = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


@torch.no_grad()
def estimate_loss(
    model: MiniGPT,
    train_data: Tensor,
    val_data: Tensor,
    batch_size: int,
    block_size: int,
    device: torch.device,
    eval_iters: int = 20,
) -> dict[str, float]:
    out: dict[str, float] = {}
    model.eval()
    for split, data in (("train", train_data), ("val", val_data)):
        losses = []
        for _ in range(eval_iters):
            x, y = get_batch(data, batch_size, block_size)
            x, y = x.to(device), y.to(device)

            loss = compute_loss(model, x, y)
            losses.append(loss.item())

        out[split] = sum(losses) / len(losses)
    model.train()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrain MiniGPT on tokenized data")
    parser.add_argument("--data-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=1500)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--eval-iters", type=int, default=20)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=3e-5)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = select_device()

    tokenizer = BPETokenizer()
    tokenizer.load(args.data_dir / "merges.json")

    config = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        block_size=args.block_size,
        dropout=args.dropout,
    )

    model = MiniGPT(config).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"device={device}  vocab_size={config.vocab_size}  params={total_params:,}")

    optimizer = model.configure_optimizers(
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    train_data = torch.load(args.data_dir / "train.pt", weights_only=True)
    val_data = torch.load(args.data_dir / "val.pt", weights_only=True)

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_checkpoint = args.checkpoint_dir / "best.pt"
    best_val_loss = float("inf")

    init_losses = estimate_loss(
        model,
        train_data,
        val_data,
        args.batch_size,
        config.block_size,
        device,
        eval_iters=args.eval_iters,
    )
    print(f"step 0000  train {init_losses['train']:.4f}  val {init_losses['val']:.4f}")
    last_val = f"{init_losses['val']:.4f}"

    with Progress(
        "[bold cyan]{task.description}",
        BarColumn(),
        MofNCompleteColumn(),
        "loss [yellow]{task.fields[loss]}",
        "val [green]{task.fields[val]}",
        "lr [magenta]{task.fields[lr]}",
    ) as progress:
        task = progress.add_task(
            "MiniGPT",
            total=args.max_steps,
            loss="-",
            val=last_val,
            lr=f"{args.lr:.2e}",
        )

        for step in range(1, args.max_steps + 1):
            lr = get_lr(step, args.max_steps, args.lr, args.min_lr, args.warmup_steps)
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr

            x, y = get_batch(train_data, args.batch_size, config.block_size)
            x, y = x.to(device), y.to(device)

            loss = compute_loss(model, x, y)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            if step % args.eval_interval == 0 or step == args.max_steps:
                losses = estimate_loss(
                    model,
                    train_data,
                    val_data,
                    args.batch_size,
                    config.block_size,
                    device,
                    eval_iters=args.eval_iters,
                )
                last_val = f"{losses['val']:.4f}"
                saved_tag = ""
                if losses["val"] < best_val_loss:
                    best_val_loss = losses["val"]
                    torch.save(
                        {
                            "model_state_dict": model.state_dict(),
                            "config": asdict(config),
                            "step": step,
                            "val_loss": best_val_loss,
                        },
                        best_checkpoint,
                    )
                    saved_tag = "  *saved"
                progress.console.print(
                    f"step {step:04d}  train {losses['train']:.4f}  "
                    f"val {losses['val']:.4f}  lr {lr:.2e}{saved_tag}"
                )

            progress.update(
                task,
                advance=1,
                loss=f"{loss.item():.4f}",
                val=last_val,
                lr=f"{lr:.2e}",
            )

    print(f"Done. best val_loss = {best_val_loss:.4f}, saved to {best_checkpoint}")


if __name__ == "__main__":
    main()
