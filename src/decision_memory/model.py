from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .tokenizer import WordTokenizer


@dataclass(frozen=True)
class EncoderConfig:
    vocab_size: int
    max_length: int = 40
    d_model: int = 48
    n_heads: int = 4
    n_layers: int = 2
    dim_feedforward: int = 96
    dropout: float = 0.1
    output_dim: int = 32


class TinyTextTransformer(nn.Module):
    """Small transformer trained from scratch for a controlled CPU study."""

    def __init__(self, config: EncoderConfig, pad_id: int = 0):
        super().__init__()
        self.config = config
        self.pad_id = pad_id
        self.tokens = nn.Embedding(config.vocab_size, config.d_model, padding_idx=pad_id)
        self.positions = nn.Embedding(config.max_length, config.d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.n_heads,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=config.n_layers)
        self.norm = nn.LayerNorm(config.d_model)
        self.projection = nn.Linear(config.d_model, config.output_dim)
        self.logit_scale = nn.Parameter(torch.tensor(2.3))

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(token_ids.shape[1], device=token_ids.device).unsqueeze(0)
        hidden = self.tokens(token_ids) + self.positions(positions)
        hidden = self.encoder(hidden, src_key_padding_mask=token_ids.eq(self.pad_id))
        embedding = self.projection(self.norm(hidden[:, 0]))
        return F.normalize(embedding, dim=-1)

    def pair_logits(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        left_emb = self(left)
        right_emb = self(right)
        scale = self.logit_scale.exp().clamp(max=100.0)
        return scale * (left_emb * right_emb).sum(dim=-1)


def save_encoder(path: Path, model: TinyTextTransformer, tokenizer: WordTokenizer, metadata: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_config": asdict(model.config),
            "model_state": model.state_dict(),
            "tokenizer": tokenizer.state_dict(),
            "metadata": metadata,
        },
        path,
    )


def load_encoder(path: Path, device: str = "cpu") -> tuple[TinyTextTransformer, WordTokenizer, dict[str, object]]:
    payload = torch.load(path, map_location=device, weights_only=False)
    tokenizer = WordTokenizer.from_state_dict(payload["tokenizer"])
    config = EncoderConfig(**payload["model_config"])
    model = TinyTextTransformer(config, pad_id=tokenizer.pad_id)
    model.load_state_dict(payload["model_state"])
    model.to(device).eval()
    return model, tokenizer, dict(payload["metadata"])


@torch.inference_mode()
def embed_texts(
    model: TinyTextTransformer,
    tokenizer: WordTokenizer,
    texts: list[str],
    batch_size: int = 256,
) -> torch.Tensor:
    chunks: list[torch.Tensor] = []
    for start in range(0, len(texts), batch_size):
        token_ids = tokenizer.batch_encode(texts[start : start + batch_size])
        chunks.append(model(token_ids).cpu())
    return torch.cat(chunks, dim=0)
