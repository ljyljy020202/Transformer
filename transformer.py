import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        # Shape: (1, max_len, d_model)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, d_model)
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len]


class ScaledDotProductAttention(nn.Module):
    """Core scaled dot-product attention."""

    def __init__(self, dropout: float = 0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # q, k, v: (batch, heads, seq_len, d_k)
        d_k = q.size(-1)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)

        if mask is not None:
            # mask should broadcast to (batch, heads, seq_q, seq_k)
            scores = scores.masked_fill(mask == 0, float("-inf"))

        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        output = torch.matmul(attn, v)
        return output, attn


class MultiHeadAttention(nn.Module):
    """Multi-head attention implemented from primitives."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

        self.attention = ScaledDotProductAttention(dropout=dropout)
        self.dropout = nn.Dropout(dropout)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, d_model) -> (batch, heads, seq_len, d_k)
        bsz, seq_len, _ = x.shape
        x = x.view(bsz, seq_len, self.num_heads, self.d_k)
        return x.transpose(1, 2)

    def _combine_heads(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, heads, seq_len, d_k) -> (batch, seq_len, d_model)
        bsz, _, seq_len, _ = x.shape
        x = x.transpose(1, 2).contiguous()
        return x.view(bsz, seq_len, self.d_model)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q_proj = self._split_heads(self.w_q(q))
        k_proj = self._split_heads(self.w_k(k))
        v_proj = self._split_heads(self.w_v(v))

        attn_out, attn_weights = self.attention(q_proj, k_proj, v_proj, mask=mask)
        out = self._combine_heads(attn_out)
        out = self.w_o(out)
        return self.dropout(out), attn_weights


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, src_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Self-attention block + residual + norm
        attn_out, attn_weights = self.self_attn(x, x, x, mask=src_mask)
        x = self.norm1(x + self.dropout1(attn_out))

        # Feed-forward block + residual + norm
        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout2(ffn_out))

        return x, attn_weights


class TransformerEncoder(nn.Module):
    """Encoder-only Transformer for sequence classification."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        d_model: int = 128,
        num_heads: int = 8,
        num_layers: int = 2,
        d_ff: int = 256,
        max_len: int = 128,
        dropout: float = 0.1,
        pad_id: int = 0,
    ):
        super().__init__()
        self.pad_id = pad_id
        self.d_model = d_model

        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_encoding = PositionalEncoding(d_model, max_len=max_len)
        self.in_dropout = nn.Dropout(dropout)

        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)]
        )

        self.classifier = nn.Linear(d_model, num_classes)

    def make_padding_mask(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len)
        # valid token = 1, pad = 0
        token_mask = (x != self.pad_id).unsqueeze(1).unsqueeze(2)
        # shape -> (batch, 1, 1, seq_len), broadcast over heads/query length
        return token_mask

    def forward(self, src_tokens: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        # src_tokens: (batch, seq_len)
        src_mask = self.make_padding_mask(src_tokens)

        x = self.embedding(src_tokens) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)
        x = self.in_dropout(x)

        all_attn = []
        for layer in self.layers:
            x, attn = layer(x, src_mask=src_mask)
            all_attn.append(attn)

        # Masked mean pooling over valid tokens
        valid = (src_tokens != self.pad_id).unsqueeze(-1)
        x_masked = x * valid
        pooled = x_masked.sum(dim=1) / valid.sum(dim=1).clamp(min=1)

        logits = self.classifier(pooled)
        return logits, all_attn


# Optional decoder-side causal mask helper for study completeness.
def generate_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    # shape: (1, 1, seq_len, seq_len)
    lower_tri = torch.tril(torch.ones(seq_len, seq_len, device=device))
    return lower_tri.unsqueeze(0).unsqueeze(0)


@dataclass
class TrainConfig:
    vocab_size: int = 50
    num_classes: int = 2
    seq_len: int = 16
    batch_size: int = 32
    steps: int = 120
    lr: float = 2e-3


def make_toy_batch(
    batch_size: int, seq_len: int, vocab_size: int, pad_id: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Toy task: classify whether the mean value of valid tokens is above a threshold.
    This is easier to optimize quickly and still uses padding masks correctly.
    """
    tokens = torch.randint(1, vocab_size, (batch_size, seq_len))

    # Create variable lengths and right-side pad
    lengths = torch.randint(low=4, high=seq_len + 1, size=(batch_size,))
    for i, length in enumerate(lengths):
        if length < seq_len:
            tokens[i, length:] = pad_id

    # Label uses only non-pad tokens
    labels = []
    threshold = vocab_size / 2
    for i in range(batch_size):
        valid_tokens = tokens[i][tokens[i] != pad_id].float()
        labels.append(int(valid_tokens.mean().item() > threshold))
    labels = torch.tensor(labels)

    return tokens, labels


def smoke_test_shapes() -> None:
    model = TransformerEncoder(vocab_size=100, num_classes=3, d_model=64, num_heads=8)
    x = torch.randint(0, 100, (4, 12))
    logits, attn = model(x)

    assert logits.shape == (4, 3), f"Unexpected logits shape: {logits.shape}"
    assert len(attn) == 2, f"Expected 2 layers of attention, got {len(attn)}"
    # (batch, heads, q_len, k_len)
    assert attn[0].shape[:2] == (4, 8), f"Unexpected attention shape: {attn[0].shape}"

    print("[OK] smoke_test_shapes passed")


def train_toy_task(device: str = "cpu") -> None:
    cfg = TrainConfig()

    model = TransformerEncoder(
        vocab_size=cfg.vocab_size,
        num_classes=cfg.num_classes,
        d_model=128,
        num_heads=8,
        num_layers=2,
        d_ff=256,
        max_len=cfg.seq_len,
        dropout=0.1,
        pad_id=0,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for step in range(1, cfg.steps + 1):
        x, y = make_toy_batch(
            batch_size=cfg.batch_size,
            seq_len=cfg.seq_len,
            vocab_size=cfg.vocab_size,
            pad_id=0,
        )
        x, y = x.to(device), y.to(device)

        logits, _ = model(x)
        loss = criterion(logits, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % 20 == 0:
            pred = logits.argmax(dim=-1)
            acc = (pred == y).float().mean().item()
            print(f"step={step:03d} loss={loss.item():.4f} acc={acc:.3f}")

    print("[OK] train_toy_task finished")


def demo_causal_mask() -> None:
    mask = generate_causal_mask(seq_len=5, device=torch.device("cpu"))
    print("Causal mask (1=can attend, 0=blocked):")
    print(mask.int().squeeze(0).squeeze(0))


if __name__ == "__main__":
    torch.manual_seed(42)

    smoke_test_shapes()
    demo_causal_mask()
    train_toy_task(device="cpu")
