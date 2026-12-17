import math
from dataclasses import dataclass

import einops
import torch
from einops import einsum, rearrange
from torch import Tensor, nn


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _check_positive_int(name: str, value: int) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _head_dim(d_model: int, n_heads: int) -> int:
    _check_positive_int("d_model", d_model)
    _check_positive_int("n_heads", n_heads)
    if d_model % n_heads != 0:
        raise ValueError("d_model must be divisible by n_heads")
    head_dim = d_model // n_heads
    if head_dim % 2 != 0:
        raise ValueError("d_model // n_heads must be even for RoPE")
    return head_dim


def _check_dropout(value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("dropout must be a float in [0.0, 1.0)")
    if not 0.0 <= value < 1.0:
        raise ValueError("dropout must be in [0.0, 1.0)")


@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    block_size: int = 128
    dropout: float = 0.1

    def __post_init__(self) -> None:
        _check_positive_int("vocab_size", self.vocab_size)
        _check_positive_int("n_layers", self.n_layers)
        _check_positive_int("block_size", self.block_size)
        _head_dim(self.d_model, self.n_heads)
        _check_dropout(self.dropout)


def apply_rope(z: Tensor, theta: Tensor) -> Tensor:
    # z: [b h t d]
    pairs = einops.rearrange(z, "b h t (p coord) -> b h t p coord", coord=2)
    a = pairs[..., 0]
    b = pairs[..., 1]

    cos_theta = theta.cos()
    sin_theta = theta.sin()

    a_rot = a * cos_theta - b * sin_theta
    b_rot = a * sin_theta + b * cos_theta

    pairs = torch.stack((a_rot, b_rot), dim=-1)
    return einops.rearrange(pairs, "b h t p coord -> b h t (p coord)")


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 1, dropout: float = 0.0) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = _head_dim(d_model, n_heads)

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        # [B, T, d_model] -> [B, H, T, head_dim]
        q = rearrange(self.q_proj(x), "b t (h d) -> b h t d", h=self.n_heads)
        k = rearrange(self.k_proj(x), "b t (h d) -> b h t d", h=self.n_heads)
        v = rearrange(self.v_proj(x), "b t (h d) -> b h t d", h=self.n_heads)

        seq_len = x.shape[1]
        positions = torch.arange(seq_len, device=x.device, dtype=torch.float32)
        pair_idx = torch.arange(
            self.head_dim // 2, device=x.device, dtype=torch.float32
        )

        freq = 10000.0 ** (-2.0 * pair_idx / self.head_dim)
        theta = (positions[:, None] * freq[None, :]).to(q.dtype)

        q = apply_rope(q, theta)
        k = apply_rope(k, theta)
        scores = einsum(q, k, "b h q_pos d, b h k_pos d -> b h q_pos k_pos")
        scores = scores / math.sqrt(self.head_dim)

        future_mask = torch.ones(
            (seq_len, seq_len), dtype=torch.bool, device=scores.device
        ).triu(diagonal=1)
        masked_scores = scores.masked_fill(future_mask, float("-inf"))
        weights = self.attn_dropout(masked_scores.softmax(dim=-1))

        out = einsum(weights, v, "b h q_pos k_pos, b h k_pos d -> b h q_pos d")
        out = rearrange(out, "b h t d -> b t (h d)")
        return self.resid_dropout(self.out_proj(out))


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attention = CausalSelfAttention(d_model, n_heads, dropout=dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model, bias=False),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model, bias=False),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attention(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class MiniGPT(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.emb_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            TransformerBlock(config.d_model, config.n_heads, dropout=config.dropout)
            for _ in range(config.n_layers)
        )
        self.ln_f = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Tie input token embeddings with the output language modeling head
        self.lm_head.weight = self.token_embedding.weight

        self.apply(self._init_weights)
        resid_std = 0.02 / math.sqrt(2 * config.n_layers)
        for block in self.blocks:
            nn.init.normal_(block.attention.out_proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(block.ffn[2].weight, mean=0.0, std=resid_std)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def configure_optimizers(
        self,
        lr: float,
        weight_decay: float = 0.1,
        betas: tuple[float, float] = (0.9, 0.95),
    ) -> torch.optim.AdamW:
        decay_params = []
        nodecay_params = []
        for param in self.parameters():
            if not param.requires_grad:
                continue
            if param.ndim >= 2:
                decay_params.append(param)
            else:
                nodecay_params.append(param)

        optim_groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(optim_groups, lr=lr, betas=betas)

    def forward(self, x: Tensor) -> Tensor:
        x = self.emb_dropout(self.token_embedding(x))
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        return self.lm_head(x)


if __name__ == "__main__":
    from data import BPETokenizer

    tokenizer = BPETokenizer()
    tokenizer.train("abababab", vocab_size=258)
    config = GPTConfig(vocab_size=tokenizer.vocab_size)
    model = MiniGPT(config).eval()

    ids = tokenizer.encode("ababab", add_bos=True, add_eos=True)
    tokens = torch.tensor([ids], dtype=torch.long)
    with torch.no_grad():
        logits = model(tokens)

    print(f"input [B, T] = {list(tokens.shape)}, ids = {ids}")
    print(f"output [B, T, V] = {list(logits.shape)}")
