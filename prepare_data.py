import argparse
from pathlib import Path

import torch
from rich.progress import track

from data import BPETokenizer


def encode_by_line(
    tokenizer: BPETokenizer,
    text: str,
    description: str = "Encoding text",
) -> list[int]:
    ids = []
    lines = text.splitlines(keepends=True)
    for line in track(lines, description=description):
        ids.extend(tokenizer.encode(line))
    return ids


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train byte-level BPE and prepare train/val token tensors"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("dataset/corpus.txt"),
        help="Path to input UTF-8 plain text corpus",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("dataset"),
        help="Output directory for merges.json, train.pt, and val.pt",
    )
    parser.add_argument("--vocab-size", type=int, default=1024)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument(
        "--bpe-chars",
        type=int,
        default=80000,
        help="Max characters from the train split used to fit BPE (0 uses all)",
    )
    args = parser.parse_args()

    if not args.input.is_file():
        raise FileNotFoundError(
            f"Corpus file not found: {args.input}. Pass --input path/to/corpus.txt"
        )
    if not 0.0 < args.val_ratio < 1.0:
        raise ValueError("val-ratio must be in (0.0, 1.0)")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    text = args.input.read_text(encoding="utf-8")

    split = int(len(text) * (1.0 - args.val_ratio))
    train_text = text[:split]
    val_text = text[split:]

    bpe_corpus = train_text if args.bpe_chars <= 0 else train_text[: args.bpe_chars]

    tokenizer = BPETokenizer()
    tokenizer.train(bpe_corpus, args.vocab_size, show_progress=True)
    merges_path = args.out_dir / "merges.json"
    tokenizer.save(merges_path)

    train_ids = encode_by_line(
        tokenizer, train_text, description="Encoding train split"
    )
    val_ids = encode_by_line(tokenizer, val_text, description="Encoding val split")

    train_data = torch.tensor(train_ids, dtype=torch.long)
    val_data = torch.tensor(val_ids, dtype=torch.long)

    train_path = args.out_dir / "train.pt"
    val_path = args.out_dir / "val.pt"
    torch.save(train_data, train_path)
    torch.save(val_data, val_path)

    compression_ratio = len(train_text.encode("utf-8")) / len(train_data)
    print(f"vocab_size (with BOS/EOS): {tokenizer.vocab_size}")
    print(f"train tokens: {len(train_data):,}  shape={list(train_data.shape)}")
    print(f"val tokens:   {len(val_data):,}  shape={list(val_data.shape)}")
    print(f"compression:  {compression_ratio:.2f} bytes/token")

    reloaded = BPETokenizer()
    reloaded.load(merges_path)
    sample = "Hello, world! 你好，世界！\n"
    assert reloaded.decode(reloaded.encode(sample)) == sample
    print(f"Saved {merges_path}, {train_path}, and {val_path}")


if __name__ == "__main__":
    main()
