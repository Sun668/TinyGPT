
import torch
import torch.nn as nn

from typing import Optional

from embedding import InputEmbedding
from positional_encoding import PositionalEncoding
from encoder_layer import EncoderLayer


class Encoder(nn.Module):

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_heads: int,
        d_ff: int,
        n_layers: int = 6,
        max_len: int = 5000,
        dropout: float = 0.1
    ):
        super().__init__()

        if n_layers <= 0:
            raise ValueError("Encoder 层数必须大于 0")

        self.d_model = d_model
        self.n_layers = n_layers

        self.embedding = InputEmbedding(
            vocab_size,
            d_model
        )

        self.position = PositionalEncoding(
            d_model,
            max_len
        )

        self.dropout = nn.Dropout(dropout)

        self.layers = nn.ModuleList([
            EncoderLayer(
                d_model=d_model,
                n_heads=n_heads,
                d_ff=d_ff,
                dropout=dropout
            )
            for _ in range(n_layers)
        ])

    def forward(
        self,
        token_ids: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:

        if token_ids.ndim != 2:
            raise ValueError("Token IDs 必须是二维 Tensor")

        x = self.embedding(token_ids)

        x = self.position(x)

        x = self.dropout(x)

        for layer in self.layers:

            x = layer(
                x,
                src_mask=src_mask
            )

        return x
